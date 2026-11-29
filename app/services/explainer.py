"""Phase 6: Post-hoc explainability and uncertainty reporting for allocations.

Generates HR-ready ``CandidateExplanation`` objects for assigned and unassigned
candidates via an optional OpenAI-compatible structured-output LLM provider,
with bounded concurrency and deterministic fallback on missing config or errors.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import logging
import math
from typing import Any, Protocol

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.schemas.allocation import (
    AllocationExplainResponse,
    CandidateExplanation,
    ExplanationItemInput,
    UnassignedReason,
)
from app.schemas.position import PositionForAllocation
from app.services.constraints import evaluate_eligibility
from app.services.text_matching import (
    build_candidate_corpus_segments,
    compile_phrase_pattern,
    contains_phrase,
    dedupe_normalized_items,
    normalize_text,
)

logger = logging.getLogger(__name__)

_STRONG_FACET_THRESHOLD = 0.65
DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD: float = 0.40
_UNSUPPORTED_STRICT_SCHEMA_KEYS = {
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
}
_UNASSIGNED_REASON_MESSAGES: dict[UnassignedReason, str] = {
    "capacity_full": (
        "Unassigned due to seat capacity: eligible positions reached max_seats "
        "(capacity_full)."
    ),
    "below_threshold": (
        "Unassigned because eligible match scores were below min_match_threshold "
        "(below_threshold)."
    ),
    "all_ineligible": (
        "Unassigned because candidate failed hard eligibility constraints for "
        "all positions (all_ineligible)."
    ),
}

_SYSTEM_PROMPT = (
    "You explain candidate-to-position allocation decisions for HR reviewers. "
    "Return only the requested JSON object. Ground every statement strictly in "
    "the provided JSON context: do not invent skills, experience, scores, or "
    "personal identifying information (names, emails, phone numbers, IDs, or "
    "addresses). If assigned_position is present, evaluate against it, and if "
    "is_locked is true, explicitly note in supporting_evidence that placement "
    "was set by an HR locked override while still reporting any eligibility "
    "disqualifications or skill gaps. If assigned_position is null, evaluate "
    "against the top alternative if available (or note that no target position "
    "was provided) and accurately reflect unassigned_reason: for "
    "'capacity_full', clarify that eligible positions reached max_seats seat "
    "capacity rather than portraying a qualified candidate as unqualified; for "
    "'below_threshold', note match scores were below min_match_threshold; for "
    "'all_ineligible', note hard eligibility constraints failed across all "
    "positions. Put positive evidence in supporting_evidence, gaps, "
    "disqualifications, or unassigned reasons in missing_requirements, and "
    "review or low_cv_completeness caveats in uncertainty (or null if none apply)."
)


def _resolve_cv_completeness_threshold(
    low_cv_completeness_threshold: float | None = None,
) -> float:
    raw = (
        getattr(
            settings,
            "REVIEW_MIN_CV_COMPLETENESS",
            DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD,
        )
        if low_cv_completeness_threshold is None
        else low_cv_completeness_threshold
    )
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            "low_cv_completeness_threshold must be a finite float in [0.0, 1.0] "
            f"(got {raw!r})."
        )
    resolved = float(raw)
    if not math.isfinite(resolved) or not (0.0 <= resolved <= 1.0):
        raise ValueError(
            "low_cv_completeness_threshold must be a finite float in [0.0, 1.0] "
            f"(got {raw!r})."
        )
    return 0.0 if resolved == 0.0 else resolved


class ExplanationProvider(Protocol):
    async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
        """Return a structured CandidateExplanation for one allocation item."""


class ExplanationProviderError(RuntimeError):
    pass


class _LLMExplanationPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supporting_evidence: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    uncertainty: str | None = None


class OpenAICompatibleExplanationProvider:
    """Adapter for OpenAI-compatible Chat Completions APIs with strict JSON Schema.

    ``base_url`` is the API root (for example ``https://host.example/v1``),
    not the ``/chat/completions`` path.
    """

    RETRYABLE_STATUS_CODES = {408, 409, 425, 429}

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.transport = transport

    async def explain(
        self,
        item: ExplanationItemInput,
        *,
        low_cv_completeness_threshold: float | None = None,
    ) -> CandidateExplanation:
        validated_item = (
            item
            if isinstance(item, ExplanationItemInput)
            else ExplanationItemInput.model_validate(item)
        )
        schema = _strict_explanation_json_schema()
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_user_prompt(
                        validated_item,
                        low_cv_completeness_threshold=low_cv_completeness_threshold,
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "candidate_explanation",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        last_error: Exception | None = None

        # Reuse a single AsyncClient across retry attempts for connection pooling.
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_seconds),
            transport=self.transport,
        ) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(url, headers=headers, json=payload)

                    if response.status_code >= 400:
                        response.raise_for_status()

                    response_payload = response.json()
                    content = _extract_message_content(response_payload)
                    parsed = _LLMExplanationPayload.model_validate_json(
                        _strip_json_fence(content)
                    )
                    return CandidateExplanation(
                        candidate_id=validated_item.candidate.candidate_id,
                        position_id=(
                            validated_item.assigned_position.position_id
                            if validated_item.assigned_position is not None
                            else None
                        ),
                        supporting_evidence=_dedupe_clean_strings(
                            parsed.supporting_evidence
                        ),
                        missing_requirements=_dedupe_clean_strings(
                            parsed.missing_requirements
                        ),
                        uncertainty=_clean_optional_text(parsed.uncertainty),
                    )
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    status_code = exc.response.status_code
                    retryable = (
                        status_code in self.RETRYABLE_STATUS_CODES
                        or status_code >= 500
                    )
                    if not retryable or attempt >= self.max_retries:
                        break
                except (
                    httpx.TimeoutException,
                    httpx.TransportError,
                    ValueError,
                    KeyError,
                    TypeError,
                ) as exc:
                    last_error = exc
                    if attempt >= self.max_retries:
                        break

                await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))

        raise ExplanationProviderError(
            f"Explanation provider failed after {self.max_retries + 1} attempt(s)."
        ) from last_error


def _strip_unsupported_strict_keys(node: Any) -> None:
    if isinstance(node, dict):
        for unsupported_key in _UNSUPPORTED_STRICT_SCHEMA_KEYS:
            node.pop(unsupported_key, None)
        for value in node.values():
            _strip_unsupported_strict_keys(value)
    elif isinstance(node, list):
        for element in node:
            _strip_unsupported_strict_keys(element)


def _strict_explanation_json_schema() -> dict[str, Any]:
    """Return a JSON Schema compatible with strict structured-output APIs.

    Strict Structured Outputs requires every property in ``required``,
    ``additionalProperties`` set to ``false``, and unsupported validation keys
    such as ``default`` stripped while preserving ``anyOf`` for ``str | None``.
    """
    schema = _LLMExplanationPayload.model_json_schema()
    properties = schema.get("properties", {})
    schema["required"] = list(properties)
    schema["additionalProperties"] = False
    _strip_unsupported_strict_keys(schema)
    return schema


def _extract_message_content(payload: dict[str, Any]) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("LLM response did not contain a chat message.") from exc

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if text_parts:
            return "\n".join(text_parts)
    raise ValueError("LLM response content was not a JSON string.")


def _strip_json_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.lower().startswith("```json") and stripped.endswith("```"):
        return stripped[7:-3].strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        return stripped[3:-3].strip()
    return stripped


def _build_user_prompt(
    item: ExplanationItemInput,
    *,
    low_cv_completeness_threshold: float | None = None,
) -> str:
    validated_item = (
        item
        if isinstance(item, ExplanationItemInput)
        else ExplanationItemInput.model_validate(item)
    )
    resolved_cv_threshold = _resolve_cv_completeness_threshold(
        low_cv_completeness_threshold
    )
    candidate_payload = {
        "candidate_id": validated_item.candidate.candidate_id,
        "metadata": validated_item.candidate.metadata.model_dump(
            exclude={"candidate_id"}, exclude_none=True
        ),
        "parsed_cv": validated_item.candidate.parsed_cv.model_dump(),
    }
    context: dict[str, Any] = {
        "candidate": candidate_payload,
        "assigned_position": (
            validated_item.assigned_position.model_dump(
                exclude={"vectors"}, exclude_none=True
            )
            if validated_item.assigned_position is not None
            else None
        ),
        "alternatives": [
            alt.model_dump(exclude={"vectors"}, exclude_none=True)
            for alt in validated_item.alternatives
        ],
        "score": validated_item.score,
        "score_breakdown": (
            validated_item.score_breakdown.model_dump()
            if validated_item.score_breakdown is not None
            else None
        ),
        "is_locked": validated_item.is_locked,
        "unassigned_reason": validated_item.unassigned_reason,
        "needs_review": validated_item.needs_review,
        "review_reasons": validated_item.review_reasons,
    }
    completeness = validated_item.candidate.parsed_cv.cv_completeness_score
    if completeness < resolved_cv_threshold:
        context["low_cv_completeness"] = (
            f"Low CV completeness score ({completeness:.2f} < "
            f"{resolved_cv_threshold:.2f}); extracted profile may be incomplete."
        )
    target_position = _resolve_target_position(validated_item)
    if target_position is not None:
        eligibility = evaluate_eligibility([validated_item.candidate], [target_position])
        reasons = eligibility.reasons_for_pair(0, 0)
        if reasons:
            context["target_eligibility_disqualifications"] = reasons
    return (
        "Generate an HR-ready candidate allocation explanation from this JSON context.\n\n"
        f"CONTEXT:\n{json.dumps(context, ensure_ascii=False)}"
    )


def _read_optional_str_setting(
    explanation_attr: str,
    extraction_attr: str,
) -> str | None:
    value = getattr(settings, explanation_attr, None)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    elif value is not None:
        return str(value)

    fallback = getattr(settings, extraction_attr, None)
    if isinstance(fallback, str):
        stripped = fallback.strip()
        return stripped or None
    return fallback


def _read_numeric_setting(
    explanation_attr: str,
    extraction_attr: str,
) -> float | int:
    value = getattr(settings, explanation_attr, None)
    if value is not None:
        return value
    return getattr(settings, extraction_attr)


def get_configured_explanation_provider() -> ExplanationProvider | None:
    """Build the optional explanation provider from environment-backed settings."""
    exp_base_url = getattr(settings, "EXPLANATION_LLM_BASE_URL", None)
    has_explicit_exp_base_url = bool(
        exp_base_url.strip()
        if isinstance(exp_base_url, str)
        else exp_base_url is not None
    )
    base_url = _read_optional_str_setting(
        "EXPLANATION_LLM_BASE_URL", "EXTRACTION_LLM_BASE_URL"
    )
    if not base_url:
        return None

    model = _read_optional_str_setting(
        "EXPLANATION_LLM_MODEL", "EXTRACTION_LLM_MODEL"
    )
    if not model:
        logger.warning(
            "Explanation LLM base URL is set but model is missing; using deterministic fallback"
        )
        return None

    exp_api_key = getattr(settings, "EXPLANATION_LLM_API_KEY", None)
    ext_api_key = getattr(settings, "EXTRACTION_LLM_API_KEY", None)
    # Only allow blank EXPLANATION_LLM_API_KEY="" to suppress EXTRACTION_LLM_API_KEY
    # when EXPLANATION_LLM_BASE_URL itself is explicitly configured.
    if has_explicit_exp_base_url:
        api_key = exp_api_key if exp_api_key is not None else ext_api_key
    else:
        exp_api_key_clean = (
            exp_api_key.strip() if isinstance(exp_api_key, str) else exp_api_key
        )
        api_key = exp_api_key if exp_api_key_clean else ext_api_key
    timeout_seconds = float(
        _read_numeric_setting(
            "EXPLANATION_LLM_TIMEOUT_SECONDS", "EXTRACTION_LLM_TIMEOUT_SECONDS"
        )
    )
    max_retries = int(
        _read_numeric_setting(
            "EXPLANATION_LLM_MAX_RETRIES", "EXTRACTION_LLM_MAX_RETRIES"
        )
    )
    retry_backoff_seconds = float(
        _read_numeric_setting(
            "EXPLANATION_LLM_RETRY_BACKOFF_SECONDS",
            "EXTRACTION_LLM_RETRY_BACKOFF_SECONDS",
        )
    )
    return OpenAICompatibleExplanationProvider(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _dedupe_clean_strings(items: Sequence[str]) -> list[str]:
    cleaned_items: list[str] = []
    seen: set[str] = set()
    for raw in items:
        cleaned = (raw or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        cleaned_items.append(cleaned)
    return cleaned_items


def _resolve_target_position(
    item: ExplanationItemInput,
) -> PositionForAllocation | None:
    if item.assigned_position is not None:
        return item.assigned_position
    if item.alternatives:
        return item.alternatives[0]
    return None


def _partition_skill_matches(
    skill_items: tuple[tuple[str, str], ...],
    corpus_segments: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    matched: list[str] = []
    unmatched: list[str] = []
    for display, norm in skill_items:
        pattern = compile_phrase_pattern(norm)
        if any(contains_phrase(segment, pattern, norm) for segment in corpus_segments):
            matched.append(display)
        else:
            unmatched.append(display)
    return matched, unmatched


def _build_deterministic_uncertainty(
    item: ExplanationItemInput,
    *,
    low_cv_completeness_threshold: float | None = None,
) -> str | None:
    resolved_cv_threshold = _resolve_cv_completeness_threshold(
        low_cv_completeness_threshold
    )
    cleaned_reasons = _dedupe_clean_strings(item.review_reasons)
    if cleaned_reasons:
        return "; ".join(cleaned_reasons)

    completeness = item.candidate.parsed_cv.cv_completeness_score
    if item.needs_review:
        if completeness < resolved_cv_threshold:
            return (
                "Flagged for HR review; low CV completeness score "
                f"({completeness:.2f} < {resolved_cv_threshold:.2f})."
            )
        return "Flagged for HR review before finalizing placement."

    if completeness < resolved_cv_threshold:
        return (
            f"Low CV completeness score ({completeness:.2f} < "
            f"{resolved_cv_threshold:.2f}); extracted profile may be incomplete."
        )
    return None


def build_deterministic_explanation(
    item: ExplanationItemInput,
    *,
    low_cv_completeness_threshold: float | None = None,
) -> CandidateExplanation:
    """Build a deterministic, zero-network CandidateExplanation for an allocation item."""
    resolved_cv_threshold = _resolve_cv_completeness_threshold(
        low_cv_completeness_threshold
    )
    validated_item = (
        item
        if isinstance(item, ExplanationItemInput)
        else ExplanationItemInput.model_validate(item)
    )
    candidate = validated_item.candidate
    is_alternative = validated_item.assigned_position is None and bool(
        validated_item.alternatives
    )
    target_position = _resolve_target_position(validated_item)

    supporting_evidence: list[str] = []
    missing_requirements: list[str] = []
    failed_rules: set[str] = set()

    if validated_item.assigned_position is not None and validated_item.is_locked:
        supporting_evidence.append("Placement set by HR locked override.")

    if (
        validated_item.assigned_position is None
        and validated_item.unassigned_reason is not None
    ):
        missing_requirements.append(
            _UNASSIGNED_REASON_MESSAGES.get(
                validated_item.unassigned_reason,
                f"Unassigned ({validated_item.unassigned_reason}).",
            )
        )

    if target_position is not None:
        eligibility = evaluate_eligibility([candidate], [target_position])
        disqualifications = eligibility.disqualifications.get((0, 0), [])
        failed_rules = {reason.rule for reason in disqualifications}
        for reason in disqualifications:
            if is_alternative:
                missing_requirements.append(
                    f"Eligibility gap for top alternative {target_position.position_id}: "
                    f"{reason.message}"
                )
            else:
                missing_requirements.append(reason.message)

        corpus_segments = build_candidate_corpus_segments(candidate)
        req_items = dedupe_normalized_items(target_position.required_skills)
        pref_items = dedupe_normalized_items(target_position.preferred_skills)
        matched_req, unmatched_req = _partition_skill_matches(req_items, corpus_segments)
        matched_pref, unmatched_pref = _partition_skill_matches(
            pref_items, corpus_segments
        )

        target_suffix = (
            f" for top alternative {target_position.position_id}"
            if is_alternative
            else ""
        )
        if matched_req:
            supporting_evidence.append(
                f"Matched required skills{target_suffix} "
                f"({len(matched_req)}/{len(req_items)}): {', '.join(matched_req)}."
            )
        if matched_pref:
            supporting_evidence.append(
                f"Matched preferred skills{target_suffix} "
                f"({len(matched_pref)}/{len(pref_items)}): {', '.join(matched_pref)}."
            )
        if unmatched_req:
            missing_requirements.append(
                f"Missing required skills{target_suffix}: {', '.join(unmatched_req)}."
            )
        if unmatched_pref:
            missing_requirements.append(
                f"Missing preferred skills{target_suffix}: {', '.join(unmatched_pref)}."
            )
    else:
        missing_requirements.append(
            "No assigned position or alternative positions were provided to evaluate requirements."
        )

    if validated_item.score is not None:
        if validated_item.score >= _STRONG_FACET_THRESHOLD:
            supporting_evidence.append(
                f"Strong overall match score ({validated_item.score:.2f})."
            )
        elif validated_item.score >= 0.45:
            supporting_evidence.append(
                f"Overall match score ({validated_item.score:.2f})."
            )

    if validated_item.score_breakdown is not None:
        bd = validated_item.score_breakdown
        for attr, label in (
            ("skills_semantic", "skills"),
            ("academic_semantic", "academic"),
            ("practical_semantic", "practical"),
        ):
            facet_score = getattr(bd, attr)
            if facet_score >= _STRONG_FACET_THRESHOLD:
                supporting_evidence.append(
                    f"Strong {label} semantic alignment ({facet_score:.2f})."
                )

    meta = candidate.metadata
    cv = candidate.parsed_cv

    if "required_majors" not in failed_rules:
        major_display = " ".join(meta.major.split())
        field_display = " ".join(meta.field.split())
        program_display = " ".join(meta.program.split())
        if (
            major_display
            and field_display
            and normalize_text(major_display) != normalize_text(field_display)
        ):
            supporting_evidence.append(
                f"Academic background: {major_display} ({field_display})."
            )
        elif major_display:
            supporting_evidence.append(f"Academic major: {major_display}.")
        elif field_display:
            supporting_evidence.append(f"Academic field: {field_display}.")
        elif program_display:
            supporting_evidence.append(f"Academic program: {program_display}.")

    if meta.gpa is not None and "min_gpa" not in failed_rules:
        supporting_evidence.append(f"GPA: {meta.gpa}.")

    cert_displays = [
        display for display, _ in dedupe_normalized_items(cv.certifications)
    ]
    if cert_displays:
        supporting_evidence.append(f"Certifications: {', '.join(cert_displays)}.")

    lang_displays = [display for display, _ in dedupe_normalized_items(cv.languages)]
    if lang_displays:
        supporting_evidence.append(f"Languages: {', '.join(lang_displays)}.")

    if target_position is None:
        declared_skills = [
            display
            for display, _ in dedupe_normalized_items(
                [*meta.technical_skills, *cv.skills]
            )
        ]
        if declared_skills:
            supporting_evidence.append(
                f"Declared skills: {', '.join(declared_skills[:12])}."
            )

    return CandidateExplanation(
        candidate_id=candidate.candidate_id,
        position_id=(
            validated_item.assigned_position.position_id
            if validated_item.assigned_position is not None
            else None
        ),
        supporting_evidence=supporting_evidence,
        missing_requirements=missing_requirements,
        uncertainty=_build_deterministic_uncertainty(
            validated_item,
            low_cv_completeness_threshold=resolved_cv_threshold,
        ),
    )


def _resolve_overall_timeout(provider: ExplanationProvider) -> float:
    raw_timeout = getattr(provider, "timeout_seconds", None)
    if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool):
        timeout_seconds = float(raw_timeout)
    else:
        timeout_seconds = float(
            _read_numeric_setting(
                "EXPLANATION_LLM_TIMEOUT_SECONDS", "EXTRACTION_LLM_TIMEOUT_SECONDS"
            )
        )

    raw_retries = getattr(provider, "max_retries", None)
    if isinstance(raw_retries, int) and not isinstance(raw_retries, bool):
        max_retries = raw_retries
    else:
        max_retries = int(
            _read_numeric_setting(
                "EXPLANATION_LLM_MAX_RETRIES", "EXTRACTION_LLM_MAX_RETRIES"
            )
        )

    raw_backoff = getattr(provider, "retry_backoff_seconds", None)
    if isinstance(raw_backoff, (int, float)) and not isinstance(raw_backoff, bool):
        retry_backoff = float(raw_backoff)
    else:
        retry_backoff = float(
            _read_numeric_setting(
                "EXPLANATION_LLM_RETRY_BACKOFF_SECONDS",
                "EXTRACTION_LLM_RETRY_BACKOFF_SECONDS",
            )
        )

    retry_count = max(0, max_retries)
    retry_wait = max(0.0, retry_backoff) * ((2**retry_count) - 1)
    return max(0.001, max(0.0, timeout_seconds) * (retry_count + 1) + retry_wait)


def _enforce_explanation_integrity(
    item: ExplanationItemInput,
    explanation: CandidateExplanation,
    *,
    low_cv_completeness_threshold: float | None = None,
) -> CandidateExplanation:
    resolved_cv_threshold = _resolve_cv_completeness_threshold(
        low_cv_completeness_threshold
    )
    expected_candidate_id = item.candidate.candidate_id
    expected_position_id = (
        item.assigned_position.position_id
        if item.assigned_position is not None
        else None
    )
    uncertainty = _clean_optional_text(explanation.uncertainty)
    if uncertainty is None:
        uncertainty = _build_deterministic_uncertainty(
            item,
            low_cv_completeness_threshold=resolved_cv_threshold,
        )

    return CandidateExplanation(
        candidate_id=expected_candidate_id,
        position_id=expected_position_id,
        supporting_evidence=_dedupe_clean_strings(explanation.supporting_evidence),
        missing_requirements=_dedupe_clean_strings(explanation.missing_requirements),
        uncertainty=uncertainty,
    )


async def explain_allocations(
    items: Sequence[ExplanationItemInput],
    *,
    provider: ExplanationProvider | None = None,
    max_concurrency: int = 5,
    low_cv_completeness_threshold: float | None = None,
) -> AllocationExplainResponse:
    """Generate post-hoc explanations for allocation items with O(N) bounded calls."""
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence) or not items:
        raise ValueError("items must be a non-empty sequence of ExplanationItemInput.")
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ValueError(
            f"max_concurrency must be an integer >= 1 (got {max_concurrency!r})."
        )
    resolved_cv_threshold = _resolve_cv_completeness_threshold(
        low_cv_completeness_threshold
    )

    validated_items = [
        item
        if isinstance(item, ExplanationItemInput)
        else ExplanationItemInput.model_validate(item)
        for item in items
    ]

    selected_provider = (
        provider if provider is not None else get_configured_explanation_provider()
    )
    if selected_provider is None:
        return AllocationExplainResponse(
            explanations=[
                build_deterministic_explanation(
                    item,
                    low_cv_completeness_threshold=resolved_cv_threshold,
                )
                for item in validated_items
            ]
        )

    overall_timeout = _resolve_overall_timeout(selected_provider)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _explain_single(item: ExplanationItemInput) -> CandidateExplanation:
        async with semaphore:
            try:
                coro = (
                    selected_provider.explain(
                        item,
                        low_cv_completeness_threshold=resolved_cv_threshold,
                    )
                    if isinstance(selected_provider, OpenAICompatibleExplanationProvider)
                    else selected_provider.explain(item)
                )
                raw = await asyncio.wait_for(
                    coro,
                    timeout=overall_timeout,
                )
                validated = CandidateExplanation.model_validate(raw)
                return _enforce_explanation_integrity(
                    item,
                    validated,
                    low_cv_completeness_threshold=resolved_cv_threshold,
                )
            except Exception as exc:
                logger.warning(
                    "Explanation generation failed for candidate %s; using deterministic fallback (%s)",
                    item.candidate.candidate_id,
                    type(exc).__name__,
                )
                return build_deterministic_explanation(
                    item,
                    low_cv_completeness_threshold=resolved_cv_threshold,
                )

    explanations = await asyncio.gather(
        *(_explain_single(item) for item in validated_items)
    )
    return AllocationExplainResponse(explanations=list(explanations))
