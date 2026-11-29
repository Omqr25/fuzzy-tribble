from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app.core.config import settings
import app.services.explainer as explainer_module
from app.schemas.allocation import (
    AllocationExplainResponse,
    CandidateExplanation,
    ExplanationItemInput,
    ScoreBreakdown,
)
from app.schemas.candidate import CandidateForAllocation, CandidateMetadata, ParsedCV
from app.schemas.position import (
    FacetedVectors,
    PositionConstraints,
    PositionForAllocation,
)
from app.services.explainer import (
    DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD,
    ExplanationProviderError,
    OpenAICompatibleExplanationProvider,
    _SYSTEM_PROMPT,
    _build_user_prompt,
    build_deterministic_explanation,
    explain_allocations,
    get_configured_explanation_provider,
)


def _vec() -> FacetedVectors:
    return FacetedVectors(skills=[1.0, 0.0], academic=[0.0, 1.0], practical=[1.0, 0.0])


def _candidate(
    candidate_id: str = "c1",
    *,
    cv: dict | None = None,
    **meta_overrides,
) -> CandidateForAllocation:
    metadata = CandidateMetadata(candidate_id=candidate_id, **meta_overrides)
    parsed_cv = ParsedCV(**(cv or {}))
    return CandidateForAllocation(
        candidate_id=candidate_id,
        metadata=metadata,
        parsed_cv=parsed_cv,
        vectors=_vec(),
    )


def _position(
    position_id: str = "p1",
    *,
    title: str = "Backend Engineering Intern",
    required_skills: list[str] | None = None,
    preferred_skills: list[str] | None = None,
    constraints: dict | None = None,
) -> PositionForAllocation:
    return PositionForAllocation(
        position_id=position_id,
        title=title,
        required_skills=required_skills or [],
        preferred_skills=preferred_skills or [],
        max_seats=2,
        constraints=PositionConstraints(**(constraints or {})),
        vectors=_vec(),
    )


class TestBuildDeterministicExplanation:
    def test_assigned_candidate_matches_misses_facets_and_profile(self):
        candidate = _candidate(
            "cand-1",
            city="Damascus",
            gpa=88.5,
            major="Computer Science",
            technical_skills=["Python", "FastAPI"],
            cv={
                "skills": ["PostgreSQL"],
                "certifications": ["AWS Cloud Practitioner"],
                "languages": ["Arabic", "English"],
                "cv_completeness_score": 0.9,
            },
        )
        position = _position(
            "pos-1",
            required_skills=["Python", "FastAPI", "Docker"],
            preferred_skills=["PostgreSQL", "Kubernetes"],
            constraints={"allowed_cities": ["Damascus"], "min_gpa": 80.0},
        )
        item = ExplanationItemInput(
            candidate=candidate,
            assigned_position=position,
            score=0.81,
            score_breakdown=ScoreBreakdown(
                skills_semantic=0.84,
                academic_semantic=0.65,
                practical_semantic=0.64,
                required_skills_lexical=0.67,
                preferred_skills_lexical=0.5,
            ),
        )

        result = build_deterministic_explanation(item)

        assert result.candidate_id == "cand-1"
        assert result.position_id == "pos-1"
        evidence_text = "\n".join(result.supporting_evidence)
        missing_text = "\n".join(result.missing_requirements)
        assert "Matched required skills (2/3): Python, FastAPI." in evidence_text
        assert "Matched preferred skills (1/2): PostgreSQL." in evidence_text
        assert "0.81" in evidence_text
        assert "skills semantic alignment (0.84)" in evidence_text
        assert "academic semantic alignment (0.65)" in evidence_text
        assert "practical semantic" not in evidence_text
        assert "Computer Science" in evidence_text
        assert "88.5" in evidence_text
        assert "AWS Cloud Practitioner" in evidence_text
        assert "Arabic, English" in evidence_text
        assert "Missing required skills: Docker." in missing_text
        assert "Missing preferred skills: Kubernetes." in missing_text
        assert result.uncertainty is None

    def test_assigned_candidate_with_hard_eligibility_disqualifications(self):
        candidate = _candidate(
            "cand-locked",
            city="Aleppo",
            gpa=68.0,
            year_of_study=2,
            full_time_commitment=False,
            major="Physics",
            cv={"skills": ["Python"], "cv_completeness_score": 0.75},
        )
        position = _position(
            "pos-hard",
            required_skills=["Python"],
            constraints={
                "allowed_cities": ["Damascus"],
                "min_gpa": 75.0,
                "min_year_of_study": 3,
                "requires_full_time_commitment": True,
                "required_majors": ["Computer Science"],
                "must_have_keywords": ["Docker"],
            },
        )
        item = ExplanationItemInput(
            candidate=candidate,
            assigned_position=position,
            needs_review=True,
            review_reasons=["Locked assignment violates hard eligibility rules."],
        )

        result = build_deterministic_explanation(item)

        assert result.candidate_id == "cand-locked"
        assert result.position_id == "pos-hard"
        missing_text = "\n".join(result.missing_requirements)
        evidence_text = "\n".join(result.supporting_evidence)
        assert "allowed cities: Damascus" in missing_text
        assert "below minimum required 75.0" in missing_text
        assert "below minimum required 3" in missing_text
        assert "full-time commitment" in missing_text
        assert "does not match required majors: Computer Science" in missing_text
        assert "Missing required keywords: Docker" in missing_text
        # Disqualified GPA and major should not appear as positive supporting evidence.
        assert "68.0" not in evidence_text
        assert "Physics" not in evidence_text
        assert "Matched required skills (1/1): Python." in evidence_text
        assert result.uncertainty == "Locked assignment violates hard eligibility rules."

    def test_unassigned_candidate_uses_top_alternative_with_none_position_id(self):
        candidate = _candidate(
            "cand-unassigned",
            city="Damascus",
            major="Information Engineering",
            cv={"skills": ["Python"], "cv_completeness_score": 0.8},
        )
        alt1 = _position(
            "alt-1",
            title="Data Intern",
            required_skills=["Python", "SQL"],
            preferred_skills=["Pandas"],
            constraints={"allowed_cities": ["Homs"]},
        )
        alt2 = _position("alt-2", required_skills=["Go"])

        result = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=candidate,
                assigned_position=None,
                alternatives=[alt1, alt2],
            )
        )

        assert result.candidate_id == "cand-unassigned"
        assert result.position_id is None
        evidence_text = "\n".join(result.supporting_evidence)
        missing_text = "\n".join(result.missing_requirements)
        assert "top alternative alt-1" in evidence_text
        assert "Python" in evidence_text
        assert "alt-1" in missing_text
        assert "allowed cities: Homs" in missing_text
        assert "Missing required skills for top alternative alt-1: SQL." in missing_text
        assert "Missing preferred skills for top alternative alt-1: Pandas." in missing_text
        assert "Go" not in missing_text

    def test_unassigned_candidate_without_alternatives_notes_missing_target(self):
        candidate = _candidate(
            "cand-no-pos",
            major="Software Engineering",
            technical_skills=["Python", "FastAPI"],
            cv={"languages": ["Arabic"], "cv_completeness_score": 0.85},
        )

        result = build_deterministic_explanation(
            ExplanationItemInput(candidate=candidate, assigned_position=None, alternatives=[])
        )

        assert result.candidate_id == "cand-no-pos"
        assert result.position_id is None
        assert len(result.missing_requirements) == 1
        assert "no assigned position or alternative" in result.missing_requirements[0].lower()
        evidence_text = "\n".join(result.supporting_evidence)
        assert "Software Engineering" in evidence_text
        assert "Declared skills: Python, FastAPI." in evidence_text
        assert "Languages: Arabic." in evidence_text

    def test_arabic_normalization_and_tech_symbol_boundaries(self):
        candidate = _candidate(
            "cand-ar",
            city="اللاذقيه",
            major="هندسه معلوماتيه",
            technical_skills=["JavaScript", "C++", "Objective-C", "R&D", "React-Native"],
            cv={
                "skills": ["بايثون", "ASP.NET"],
                "languages": ["العربيه"],
                "cv_completeness_score": 0.8,
            },
        )
        position = _position(
            "pos-ar",
            required_skills=["بايثون", "C++", "Java", "C", ".NET"],
            preferred_skills=["العربية", "R", "React"],
            constraints={
                "allowed_cities": ["اللاذقية"],
                "required_majors": ["هندسة معلوماتية"],
            },
        )

        result = build_deterministic_explanation(
            ExplanationItemInput(candidate=candidate, assigned_position=position)
        )

        evidence_text = "\n".join(result.supporting_evidence)
        missing_text = "\n".join(result.missing_requirements)
        assert "Matched required skills (2/5): بايثون, C++." in evidence_text
        assert "Matched preferred skills (1/3): العربية." in evidence_text
        assert "Missing required skills: Java, C, .NET." in missing_text
        assert "Missing preferred skills: R, React." in missing_text
        # Arabic city and major variants must pass hard eligibility without disqualifications.
        assert "allowed cities" not in missing_text.lower()
        assert "required majors" not in missing_text.lower()

    def test_uncertainty_precedence_and_completeness_threshold(self):
        base_pos = _position("p1")

        # 1. review_reasons combined when non-empty (ignoring blanks and duplicates).
        r1 = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c1", cv={"cv_completeness_score": 0.2}),
                assigned_position=base_pos,
                needs_review=True,
                review_reasons=["  Near threshold  ", "", "Near threshold", "Close tie gap"],
            )
        )
        assert r1.uncertainty == "Near threshold; Close tie gap"

        # 2. needs_review=True with empty review_reasons emits HR review note.
        r2 = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c2", cv={"cv_completeness_score": 0.9}),
                assigned_position=base_pos,
                needs_review=True,
                review_reasons=["   "],
            )
        )
        assert r2.uncertainty is not None
        assert "hr review" in r2.uncertainty.lower()

        # 3. cv_completeness_score < 0.40 without review flags emits completeness note.
        r3 = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c3", cv={"cv_completeness_score": 0.39}),
                assigned_position=base_pos,
                needs_review=False,
            )
        )
        assert r3.uncertainty is not None
        assert "0.39" in r3.uncertainty

        # 4. cv_completeness_score == 0.40 without review flags -> None.
        r4 = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c4", cv={"cv_completeness_score": 0.40}),
                assigned_position=base_pos,
                needs_review=False,
            )
        )
        assert r4.uncertainty is None

    def test_review_min_cv_completeness_setting_and_explicit_threshold_override(
        self, monkeypatch
    ):
        assert DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD == 0.40
        base_pos = _position("p1")
        item_mid = ExplanationItemInput(
            candidate=_candidate("c-mid", cv={"cv_completeness_score": 0.55}),
            assigned_position=base_pos,
            needs_review=False,
        )
        item_edge = ExplanationItemInput(
            candidate=_candidate("c-edge", cv={"cv_completeness_score": 0.70}),
            assigned_position=base_pos,
            needs_review=False,
        )

        # Config override applies when caller leaves threshold unset.
        monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.70)
        from_settings = build_deterministic_explanation(item_mid)
        assert from_settings.uncertainty is not None
        assert "0.55 < 0.70" in from_settings.uncertainty
        assert build_deterministic_explanation(item_edge).uncertainty is None

        # Explicit caller override takes precedence over settings.REVIEW_MIN_CV_COMPLETENESS.
        overridden_lower = build_deterministic_explanation(
            item_mid, low_cv_completeness_threshold=0.50
        )
        assert overridden_lower.uncertainty is None

        overridden_higher = build_deterministic_explanation(
            item_mid, low_cv_completeness_threshold=0.60
        )
        assert overridden_higher.uncertainty is not None
        assert "0.55 < 0.60" in overridden_higher.uncertainty

        for invalid in (
            True,
            False,
            np.bool_(True),
            -0.01,
            1.01,
            float("nan"),
            float("inf"),
            float("-inf"),
            "0.5",
        ):
            with pytest.raises(ValueError):
                build_deterministic_explanation(
                    item_mid, low_cv_completeness_threshold=invalid  # type: ignore[arg-type]
                )

        monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 1.5)
        with pytest.raises(ValueError):
            build_deterministic_explanation(item_mid)

    def test_locked_override_and_unassigned_reasons_deterministic(self):
        pos = _position("p1", required_skills=["Python"], preferred_skills=["SQL"])

        locked_assigned = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate(
                    "c-locked",
                    technical_skills=["Python"],
                    cv={"cv_completeness_score": 0.85},
                ),
                assigned_position=pos,
                is_locked=True,
            )
        )
        assert (
            "Placement set by HR locked override."
            in locked_assigned.supporting_evidence
        )

        unlocked_assigned = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate(
                    "c-unlocked",
                    technical_skills=["Python"],
                    cv={"cv_completeness_score": 0.85},
                ),
                assigned_position=pos,
                is_locked=False,
            )
        )
        assert (
            "Placement set by HR locked override."
            not in unlocked_assigned.supporting_evidence
        )

        # is_locked=True without assigned_position should not claim locked placement.
        locked_unassigned = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c-unassigned-locked", cv={"cv_completeness_score": 0.85}),
                assigned_position=None,
                alternatives=[pos],
                is_locked=True,
                unassigned_reason="capacity_full",
            )
        )
        assert (
            "Placement set by HR locked override."
            not in locked_unassigned.supporting_evidence
        )

        # Unassigned reasons produce clear missing_requirements entries while preserving
        # positive evidence for qualified capacity_full candidates.
        cap_full = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate(
                    "c-cap",
                    technical_skills=["Python", "SQL"],
                    cv={"cv_completeness_score": 0.85},
                ),
                assigned_position=None,
                alternatives=[pos],
                unassigned_reason="capacity_full",
            )
        )
        assert cap_full.position_id is None
        assert (
            "Unassigned due to seat capacity: eligible positions reached max_seats (capacity_full)."
            in cap_full.missing_requirements
        )
        assert any("Matched required skills" in s for s in cap_full.supporting_evidence)

        below_thresh = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c-thresh", cv={"cv_completeness_score": 0.85}),
                assigned_position=None,
                alternatives=[pos],
                unassigned_reason="below_threshold",
            )
        )
        assert (
            "Unassigned because eligible match scores were below min_match_threshold (below_threshold)."
            in below_thresh.missing_requirements
        )

        all_inelig = build_deterministic_explanation(
            ExplanationItemInput(
                candidate=_candidate("c-inelig", cv={"cv_completeness_score": 0.85}),
                assigned_position=None,
                alternatives=[],
                unassigned_reason="all_ineligible",
            )
        )
        assert (
            "Unassigned because candidate failed hard eligibility constraints for all positions (all_ineligible)."
            in all_inelig.missing_requirements
        )


class TestConfiguredProviderSettings:
    def test_returns_none_when_base_url_or_model_missing(self, monkeypatch):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)
        assert get_configured_explanation_provider() is None

        monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", "https://ext.example/v1")
        assert get_configured_explanation_provider() is None

        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXPLANATION_LLM_BASE_URL="https://exp.example/v1",
                EXPLANATION_LLM_MODEL=None,
                EXTRACTION_LLM_BASE_URL=None,
                EXTRACTION_LLM_MODEL=None,
            ),
        )
        assert get_configured_explanation_provider() is None

        # Mixed fallback: explanation base_url + extraction model.
        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXPLANATION_LLM_BASE_URL="https://exp.example/v1",
                EXPLANATION_LLM_MODEL=None,
                EXPLANATION_LLM_API_KEY=None,
                EXPLANATION_LLM_TIMEOUT_SECONDS=None,
                EXPLANATION_LLM_MAX_RETRIES=None,
                EXPLANATION_LLM_RETRY_BACKOFF_SECONDS=None,
                EXTRACTION_LLM_BASE_URL=None,
                EXTRACTION_LLM_MODEL="ext-model",
                EXTRACTION_LLM_API_KEY=None,
                EXTRACTION_LLM_TIMEOUT_SECONDS=9.0,
                EXTRACTION_LLM_MAX_RETRIES=1,
                EXTRACTION_LLM_RETRY_BACKOFF_SECONDS=0.1,
            ),
        )
        mixed = get_configured_explanation_provider()
        assert isinstance(mixed, OpenAICompatibleExplanationProvider)
        assert mixed.base_url == "https://exp.example/v1"
        assert mixed.model == "ext-model"
        assert mixed.api_key is None
        assert mixed.timeout_seconds == 9.0
        assert mixed.max_retries == 1
        assert mixed.retry_backoff_seconds == 0.1

    def test_falls_back_to_extraction_settings_and_prefers_explanation_overrides(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", "https://ext.example/v1")
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", "ext-model")
        monkeypatch.setattr(settings, "EXTRACTION_LLM_API_KEY", "ext-key")
        monkeypatch.setattr(settings, "EXTRACTION_LLM_TIMEOUT_SECONDS", 12.0)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MAX_RETRIES", 3)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_RETRY_BACKOFF_SECONDS", 0.25)

        fallback_provider = get_configured_explanation_provider()
        assert isinstance(fallback_provider, OpenAICompatibleExplanationProvider)
        assert fallback_provider.base_url == "https://ext.example/v1"
        assert fallback_provider.model == "ext-model"
        assert fallback_provider.api_key == "ext-key"
        assert fallback_provider.timeout_seconds == 12.0
        assert fallback_provider.max_retries == 3
        assert fallback_provider.retry_backoff_seconds == 0.25

        # Zero values and empty API key override must NOT be clobbered by fallback.
        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXTRACTION_LLM_BASE_URL="https://ext.example/v1",
                EXTRACTION_LLM_MODEL="ext-model",
                EXTRACTION_LLM_API_KEY="ext-key",
                EXTRACTION_LLM_TIMEOUT_SECONDS=12.0,
                EXTRACTION_LLM_MAX_RETRIES=3,
                EXTRACTION_LLM_RETRY_BACKOFF_SECONDS=0.25,
                EXPLANATION_LLM_BASE_URL="https://exp.example/v1/",
                EXPLANATION_LLM_MODEL="exp-model",
                EXPLANATION_LLM_API_KEY="",
                EXPLANATION_LLM_TIMEOUT_SECONDS=4.5,
                EXPLANATION_LLM_MAX_RETRIES=0,
                EXPLANATION_LLM_RETRY_BACKOFF_SECONDS=0.0,
            ),
        )

        override_provider = get_configured_explanation_provider()
        assert isinstance(override_provider, OpenAICompatibleExplanationProvider)
        assert override_provider.base_url == "https://exp.example/v1"
        assert override_provider.model == "exp-model"
        assert override_provider.api_key == ""
        assert override_provider.timeout_seconds == 4.5
        assert override_provider.max_retries == 0
        assert override_provider.retry_backoff_seconds == 0.0

    def test_blank_explanation_api_key_inherits_extraction_key_when_base_url_inherited(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXTRACTION_LLM_BASE_URL="https://ext.example/v1",
                EXTRACTION_LLM_MODEL="ext-model",
                EXTRACTION_LLM_API_KEY="ext-key",
                EXTRACTION_LLM_TIMEOUT_SECONDS=12.0,
                EXTRACTION_LLM_MAX_RETRIES=2,
                EXTRACTION_LLM_RETRY_BACKOFF_SECONDS=0.5,
                EXPLANATION_LLM_BASE_URL="",
                EXPLANATION_LLM_MODEL="",
                EXPLANATION_LLM_API_KEY="",
                EXPLANATION_LLM_TIMEOUT_SECONDS=None,
                EXPLANATION_LLM_MAX_RETRIES=None,
                EXPLANATION_LLM_RETRY_BACKOFF_SECONDS=None,
            ),
        )
        inherited = get_configured_explanation_provider()
        assert isinstance(inherited, OpenAICompatibleExplanationProvider)
        assert inherited.base_url == "https://ext.example/v1"
        assert inherited.model == "ext-model"
        assert inherited.api_key == "ext-key"

        # Whitespace-only base URL and API key also inherit extraction API key.
        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXTRACTION_LLM_BASE_URL="https://ext.example/v1",
                EXTRACTION_LLM_MODEL="ext-model",
                EXTRACTION_LLM_API_KEY="ext-key",
                EXTRACTION_LLM_TIMEOUT_SECONDS=12.0,
                EXTRACTION_LLM_MAX_RETRIES=2,
                EXTRACTION_LLM_RETRY_BACKOFF_SECONDS=0.5,
                EXPLANATION_LLM_BASE_URL="   ",
                EXPLANATION_LLM_MODEL="   ",
                EXPLANATION_LLM_API_KEY="   ",
                EXPLANATION_LLM_TIMEOUT_SECONDS=None,
                EXPLANATION_LLM_MAX_RETRIES=None,
                EXPLANATION_LLM_RETRY_BACKOFF_SECONDS=None,
            ),
        )
        inherited_ws = get_configured_explanation_provider()
        assert isinstance(inherited_ws, OpenAICompatibleExplanationProvider)
        assert inherited_ws.api_key == "ext-key"

        # Non-blank EXPLANATION_LLM_API_KEY still overrides when inheriting base URL.
        monkeypatch.setattr(
            explainer_module,
            "settings",
            SimpleNamespace(
                EXTRACTION_LLM_BASE_URL="https://ext.example/v1",
                EXTRACTION_LLM_MODEL="ext-model",
                EXTRACTION_LLM_API_KEY="ext-key",
                EXTRACTION_LLM_TIMEOUT_SECONDS=12.0,
                EXTRACTION_LLM_MAX_RETRIES=2,
                EXTRACTION_LLM_RETRY_BACKOFF_SECONDS=0.5,
                EXPLANATION_LLM_BASE_URL="",
                EXPLANATION_LLM_MODEL="",
                EXPLANATION_LLM_API_KEY="exp-only-key",
                EXPLANATION_LLM_TIMEOUT_SECONDS=None,
                EXPLANATION_LLM_MAX_RETRIES=None,
                EXPLANATION_LLM_RETRY_BACKOFF_SECONDS=None,
            ),
        )
        explicit_key = get_configured_explanation_provider()
        assert isinstance(explicit_key, OpenAICompatibleExplanationProvider)
        assert explicit_key.base_url == "https://ext.example/v1"
        assert explicit_key.api_key == "exp-only-key"

    def test_env_example_allows_extraction_api_key_inheritance(self, monkeypatch):
        from app.core.config import Settings

        example_settings = Settings(
            _env_file=".env.example",
            EXTRACTION_LLM_BASE_URL="https://ext.example/v1",
            EXTRACTION_LLM_MODEL="ext-model",
            EXTRACTION_LLM_API_KEY="ext-key",
        )
        monkeypatch.setattr(explainer_module, "settings", example_settings)
        provider = get_configured_explanation_provider()
        assert isinstance(provider, OpenAICompatibleExplanationProvider)
        assert provider.base_url == "https://ext.example/v1"
        assert provider.model == "ext-model"
        assert provider.api_key == "ext-key"


class TestExplainAllocationsBatch:
    @pytest.mark.anyio
    async def test_validation_rejects_empty_items_and_bad_concurrency(self):
        item = ExplanationItemInput(candidate=_candidate("c1"))
        with pytest.raises(ValueError):
            await explain_allocations([])
        with pytest.raises(ValueError):
            await explain_allocations([item], max_concurrency=0)
        with pytest.raises(ValueError):
            await explain_allocations([item], max_concurrency=-2)
        with pytest.raises(ValueError):
            await explain_allocations([item], max_concurrency=True)

    @pytest.mark.anyio
    async def test_uses_deterministic_fallback_when_no_provider_configured(self, monkeypatch):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)

        items = [
            ExplanationItemInput(
                candidate=_candidate("c1", technical_skills=["Python"]),
                assigned_position=_position("p1", required_skills=["Python"]),
            ),
            ExplanationItemInput(
                candidate=_candidate("c2", cv={"cv_completeness_score": 0.25}),
            ),
        ]
        response = await explain_allocations(items)
        assert isinstance(response, AllocationExplainResponse)
        assert [e.candidate_id for e in response.explanations] == ["c1", "c2"]
        assert response.explanations[0].position_id == "p1"
        assert response.explanations[1].position_id is None
        assert response.explanations[1].uncertainty is not None

    @pytest.mark.anyio
    async def test_strict_o_n_calls_bounded_concurrency_and_order_preservation(self):
        state = {"calls": 0, "in_flight": 0, "max_in_flight": 0}

        class TrackingProvider:
            async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
                state["calls"] += 1
                state["in_flight"] += 1
                state["max_in_flight"] = max(
                    state["max_in_flight"], state["in_flight"]
                )
                try:
                    # Earlier items sleep longer so out-of-order completion would scramble order.
                    idx = int(item.candidate.candidate_id.split("-")[1])
                    await asyncio.sleep(0.025 if idx < 3 else 0.005)
                    return CandidateExplanation(
                        candidate_id=item.candidate.candidate_id,
                        position_id=(
                            item.assigned_position.position_id
                            if item.assigned_position
                            else None
                        ),
                        supporting_evidence=[f"Evidence for {item.candidate.candidate_id}"],
                        missing_requirements=[],
                        uncertainty=None,
                    )
                finally:
                    state["in_flight"] -= 1

        items = [
            ExplanationItemInput(
                candidate=_candidate(f"c-{i}"),
                assigned_position=_position(f"p-{i}"),
                alternatives=[_position("alt-x"), _position("alt-y")],
            )
            for i in range(8)
        ]

        response = await explain_allocations(
            items, provider=TrackingProvider(), max_concurrency=2
        )

        assert state["calls"] == len(items)
        assert 1 < state["max_in_flight"] <= 2
        assert [e.candidate_id for e in response.explanations] == [
            f"c-{i}" for i in range(8)
        ]
        assert [e.position_id for e in response.explanations] == [
            f"p-{i}" for i in range(8)
        ]

    @pytest.mark.anyio
    async def test_per_item_fallback_on_error_and_timeout_and_integrity_enforcement(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_TIMEOUT_SECONDS", 0.02)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MAX_RETRIES", 0)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_RETRY_BACKOFF_SECONDS", 0.0)

        class MixedProvider:
            async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
                cid = item.candidate.candidate_id
                if cid == "c-err":
                    raise ExplanationProviderError("boom")
                if cid == "c-slow":
                    await asyncio.sleep(0.2)
                    return CandidateExplanation(candidate_id=cid)
                if cid == "c-tamper-review":
                    # Attempt to tamper IDs and drop uncertainty when needs_review=True.
                    return CandidateExplanation(
                        candidate_id="wrong-id",
                        position_id="wrong-pos",
                        supporting_evidence=["  Strong Python match  ", "   "],
                        missing_requirements=[],
                        uncertainty="   ",
                    )
                if cid == "c-review-no-reasons":
                    return CandidateExplanation(
                        candidate_id=cid,
                        position_id="p-review-2",
                        supporting_evidence=["Good fit"],
                        missing_requirements=[],
                        uncertainty=None,
                    )
                if cid == "c-invalid-shape":
                    return {"supporting_evidence": "not-a-list"}  # type: ignore[return-value]
                return CandidateExplanation(
                    candidate_id="wrong-unassigned",
                    position_id="should-be-none",
                    supporting_evidence=["Good alternative fit"],
                    missing_requirements=[],
                    uncertainty=None,
                )

        items = [
            ExplanationItemInput(
                candidate=_candidate("c-err", technical_skills=["Python"]),
                assigned_position=_position("p-err", required_skills=["Python", "Docker"]),
            ),
            ExplanationItemInput(
                candidate=_candidate("c-slow", cv={"cv_completeness_score": 0.2}),
                assigned_position=_position("p-slow", required_skills=["Go"]),
            ),
            ExplanationItemInput(
                candidate=_candidate("c-tamper-review"),
                assigned_position=_position("p-review"),
                needs_review=True,
                review_reasons=["Near decision threshold"],
            ),
            ExplanationItemInput(
                candidate=_candidate("c-review-no-reasons"),
                assigned_position=_position("p-review-2"),
                needs_review=True,
                review_reasons=[],
            ),
            ExplanationItemInput(
                candidate=_candidate("c-invalid-shape", technical_skills=["SQL"]),
                assigned_position=_position("p-invalid", required_skills=["SQL"]),
            ),
            ExplanationItemInput(
                candidate=_candidate("c-unassigned"),
                assigned_position=None,
                alternatives=[_position("alt-1")],
            ),
        ]

        response = await explain_allocations(
            items, provider=MixedProvider(), max_concurrency=4
        )
        expls = response.explanations

        # Item 0: fell back deterministically after provider error.
        assert expls[0].candidate_id == "c-err"
        assert expls[0].position_id == "p-err"
        assert any("Python" in s for s in expls[0].supporting_evidence)
        assert any("Docker" in s for s in expls[0].missing_requirements)

        # Item 1: fell back deterministically after timeout.
        assert expls[1].candidate_id == "c-slow"
        assert expls[1].position_id == "p-slow"
        assert any("Go" in s for s in expls[1].missing_requirements)
        assert expls[1].uncertainty is not None
        assert "0.20" in expls[1].uncertainty

        # Item 2: provider succeeded, IDs repaired, and review uncertainty restored.
        assert expls[2].candidate_id == "c-tamper-review"
        assert expls[2].position_id == "p-review"
        assert expls[2].supporting_evidence == ["Strong Python match"]
        assert expls[2].uncertainty == "Near decision threshold"

        # Item 3: needs_review=True with empty review_reasons still emits uncertainty.
        assert expls[3].candidate_id == "c-review-no-reasons"
        assert expls[3].position_id == "p-review-2"
        assert expls[3].uncertainty is not None
        assert "hr review" in expls[3].uncertainty.lower()

        # Item 4: invalid provider return shape triggers deterministic fallback.
        assert expls[4].candidate_id == "c-invalid-shape"
        assert expls[4].position_id == "p-invalid"
        assert any("SQL" in s for s in expls[4].supporting_evidence)

        # Item 5: unassigned item position_id forced back to None.
        assert expls[5].candidate_id == "c-unassigned"
        assert expls[5].position_id is None
        assert expls[5].supporting_evidence == ["Good alternative fit"]

    @pytest.mark.anyio
    async def test_queued_items_do_not_time_out_waiting_for_semaphore(self, monkeypatch):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_TIMEOUT_SECONDS", 0.04)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MAX_RETRIES", 0)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_RETRY_BACKOFF_SECONDS", 0.0)

        class SteadyProvider:
            async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
                await asyncio.sleep(0.015)
                return CandidateExplanation(
                    candidate_id=item.candidate.candidate_id,
                    position_id=item.assigned_position.position_id,
                    supporting_evidence=["ok"],
                )

        items = [
            ExplanationItemInput(
                candidate=_candidate(f"c-{i}"),
                assigned_position=_position(f"p-{i}"),
            )
            for i in range(5)
        ]
        # Total sequential runtime ~0.075s > 0.04s per-call timeout, yet none time out.
        response = await explain_allocations(
            items, provider=SteadyProvider(), max_concurrency=1
        )
        assert [e.supporting_evidence for e in response.explanations] == [["ok"]] * 5

    @pytest.mark.anyio
    async def test_explain_allocations_respects_cv_completeness_setting_and_override(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
        monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)
        monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.70)

        item_mid = ExplanationItemInput(
            candidate=_candidate("c-mid", cv={"cv_completeness_score": 0.55}),
            assigned_position=_position("p1"),
            needs_review=False,
        )
        item_ok = ExplanationItemInput(
            candidate=_candidate("c-ok", cv={"cv_completeness_score": 0.75}),
            assigned_position=_position("p2"),
            needs_review=False,
        )

        # Deterministic batch obeys settings.REVIEW_MIN_CV_COMPLETENESS == 0.70.
        det_res = await explain_allocations([item_mid, item_ok])
        assert det_res.explanations[0].uncertainty is not None
        assert "0.55 < 0.70" in det_res.explanations[0].uncertainty
        assert det_res.explanations[1].uncertainty is None

        # Explicit override lowers threshold to 0.50 -> no low-completeness uncertainty.
        det_override = await explain_allocations(
            [item_mid, item_ok], low_cv_completeness_threshold=0.50
        )
        assert det_override.explanations[0].uncertainty is None
        assert det_override.explanations[1].uncertainty is None

        # OpenAI provider receives threshold hint in prompt and enforces integrity.
        seen_contexts: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            user_content = json.loads(request.content)["messages"][1]["content"]
            seen_contexts.append(json.loads(user_content.split("CONTEXT:\n", 1)[1]))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supporting_evidence": ["Python fit"],
                                        "missing_requirements": [],
                                        "uncertainty": None,
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        openai_provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            max_retries=0,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        llm_res = await explain_allocations(
            [item_mid, item_ok],
            provider=openai_provider,
            low_cv_completeness_threshold=0.70,
        )
        assert llm_res.explanations[0].uncertainty is not None
        assert "0.55 < 0.70" in llm_res.explanations[0].uncertainty
        assert llm_res.explanations[1].uncertainty is None
        by_cid = {ctx["candidate"]["candidate_id"]: ctx for ctx in seen_contexts}
        assert "low_cv_completeness" in by_cid["c-mid"]
        assert "0.70" in by_cid["c-mid"]["low_cv_completeness"]
        assert "low_cv_completeness" not in by_cid["c-ok"]

        for invalid in (True, np.bool_(False), -0.1, 1.1, float("nan")):
            with pytest.raises(ValueError):
                await explain_allocations(
                    [item_mid], low_cv_completeness_threshold=invalid  # type: ignore[arg-type]
                )

    @pytest.mark.anyio
    async def test_preserves_deterministic_uncertainty_when_needs_review_false(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.40)

        class NullUncertaintyProvider:
            async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
                cid = item.candidate.candidate_id
                return CandidateExplanation(
                    candidate_id=cid,
                    position_id=(
                        item.assigned_position.position_id
                        if item.assigned_position
                        else None
                    ),
                    supporting_evidence=[f"Evidence for {cid}"],
                    missing_requirements=[],
                    uncertainty="   " if cid == "c-reasons" else None,
                )

        items = [
            # (a) Unassigned candidate with low cv_completeness_score and needs_review=False.
            ExplanationItemInput(
                candidate=_candidate("c-unassigned-low", cv={"cv_completeness_score": 0.25}),
                assigned_position=None,
                alternatives=[_position("alt-1")],
                needs_review=False,
                review_reasons=[],
                unassigned_reason="capacity_full",
            ),
            # (b) Item with non-empty review_reasons and needs_review=False.
            ExplanationItemInput(
                candidate=_candidate("c-reasons", cv={"cv_completeness_score": 0.90}),
                assigned_position=_position("p-reasons"),
                needs_review=False,
                review_reasons=["Near tie between p-reasons and alt-2"],
            ),
            # (c) Complete CV and no review flags -> stays None.
            ExplanationItemInput(
                candidate=_candidate("c-clean", cv={"cv_completeness_score": 0.80}),
                assigned_position=_position("p-clean"),
                needs_review=False,
                review_reasons=[],
            ),
        ]

        response = await explain_allocations(items, provider=NullUncertaintyProvider())
        expls = response.explanations

        assert expls[0].candidate_id == "c-unassigned-low"
        assert expls[0].position_id is None
        assert expls[0].uncertainty is not None
        assert "0.25 < 0.40" in expls[0].uncertainty

        assert expls[1].candidate_id == "c-reasons"
        assert expls[1].uncertainty == "Near tie between p-reasons and alt-2"

        assert expls[2].candidate_id == "c-clean"
        assert expls[2].uncertainty is None


class TestOpenAICompatibleExplanationProvider:
    @pytest.mark.anyio
    async def test_strict_schema_retry_429_500_single_client_reuse_and_arabic(
        self, monkeypatch
    ):
        calls = {"count": 0, "clients_created": 0}
        llm_json = json.dumps(
            {
                "supporting_evidence": ["Matched required skill: بايثون"],
                "missing_requirements": ["Missing preferred skill: Docker"],
                "uncertainty": None,
            },
            ensure_ascii=False,
        )

        real_async_client = httpx.AsyncClient

        class CountingAsyncClient(real_async_client):
            def __init__(self, *args, **kwargs):
                calls["clients_created"] += 1
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", CountingAsyncClient)

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            assert str(request.url) == "https://llm.example/v1/chat/completions"
            assert request.headers["Authorization"] == "Bearer secret-key"
            body = json.loads(request.content)
            assert body["model"] == "exp-test-model"
            assert body["temperature"] == 0

            # Prompt context should preserve Arabic and strip raw vectors.
            user_content = body["messages"][1]["content"]
            assert "بايثون" in user_content
            assert "vectors" not in user_content

            strict_meta = body["response_format"]["json_schema"]
            assert strict_meta["strict"] is True
            strict_schema = strict_meta["schema"]
            assert strict_schema["additionalProperties"] is False
            assert set(strict_schema["required"]) == {
                "supporting_evidence",
                "missing_requirements",
                "uncertainty",
            }
            for prop in strict_schema["properties"].values():
                for unsupported in (
                    "default",
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                ):
                    assert unsupported not in prop
            assert strict_schema["properties"]["uncertainty"]["anyOf"] == [
                {"type": "string"},
                {"type": "null"},
            ]

            if calls["count"] == 1:
                return httpx.Response(429, json={"error": "rate limited"})
            if calls["count"] == 2:
                return httpx.Response(503, json={"error": "upstream unavailable"})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"```json\n{llm_json}\n```"}}]},
            )

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1/",
            model="exp-test-model",
            api_key="secret-key",
            max_retries=2,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        item = ExplanationItemInput(
            candidate=_candidate("cand-ar", technical_skills=["بايثون"]),
            assigned_position=_position("pos-ar", required_skills=["بايثون"]),
        )

        result = await provider.explain(item)
        assert result.candidate_id == "cand-ar"
        assert result.position_id == "pos-ar"
        assert result.supporting_evidence == ["Matched required skill: بايثون"]
        assert result.missing_requirements == ["Missing preferred skill: Docker"]
        assert result.uncertainty is None
        assert calls["count"] == 3
        assert calls["clients_created"] == 1

    @pytest.mark.anyio
    async def test_raises_provider_error_after_exhausting_retries(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            return httpx.Response(500, json={"error": "server error"})

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            max_retries=2,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        item = ExplanationItemInput(candidate=_candidate("c1"))

        with pytest.raises(ExplanationProviderError):
            await provider.explain(item)
        assert attempts["count"] == 3

    @pytest.mark.anyio
    async def test_non_retryable_4xx_fails_immediately_without_retries(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            return httpx.Response(400, json={"error": "bad request"})

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            max_retries=3,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        item = ExplanationItemInput(candidate=_candidate("c1"))

        with pytest.raises(ExplanationProviderError):
            await provider.explain(item)
        assert attempts["count"] == 1

    @pytest.mark.anyio
    async def test_retries_on_invalid_json_then_succeeds(self):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "{not-valid-json"}}]},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supporting_evidence": ["Matches Python"],
                                        "missing_requirements": [],
                                        "uncertainty": "Needs review",
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            max_retries=1,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        result = await provider.explain(
            ExplanationItemInput(
                candidate=_candidate("c1"),
                assigned_position=None,
                alternatives=[_position("alt-1")],
            )
        )
        assert attempts["count"] == 2
        assert result.position_id is None
        assert result.supporting_evidence == ["Matches Python"]
        assert result.uncertainty == "Needs review"

    @pytest.mark.anyio
    async def test_retries_on_timeout_and_transport_error_and_omits_auth_without_key(
        self,
    ):
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            assert "Authorization" not in request.headers
            user_content = json.loads(request.content)["messages"][1]["content"]
            assert "target_eligibility_disqualifications" in user_content
            if attempts["count"] == 1:
                raise httpx.ReadTimeout("timed out", request=request)
            if attempts["count"] == 2:
                raise httpx.ConnectError("connection reset", request=request)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supporting_evidence": ["Python experience"],
                                        "missing_requirements": ["City mismatch"],
                                        "uncertainty": None,
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            api_key=None,
            max_retries=2,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        item = ExplanationItemInput(
            candidate=_candidate("c1", city="Aleppo", technical_skills=["Python"]),
            assigned_position=None,
            alternatives=[_position("alt-1", constraints={"allowed_cities": ["Damascus"]})],
        )
        result = await provider.explain(item)
        assert attempts["count"] == 3
        assert result.position_id is None
        assert result.supporting_evidence == ["Python experience"]
        assert result.missing_requirements == ["City mismatch"]

    @pytest.mark.anyio
    async def test_batch_with_openai_provider_falls_back_per_item_on_http_failure(
        self,
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            user_content = json.loads(request.content)["messages"][1]["content"]
            if '"candidate_id": "c-fail"' in user_content:
                return httpx.Response(500, json={"error": "upstream failure"})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supporting_evidence": ["LLM evidence"],
                                        "missing_requirements": [],
                                        "uncertainty": None,
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        provider = OpenAICompatibleExplanationProvider(
            base_url="https://llm.example/v1",
            model="exp-test-model",
            timeout_seconds=1.0,
            max_retries=1,
            retry_backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        items = [
            ExplanationItemInput(
                candidate=_candidate("c-ok"),
                assigned_position=_position("p-ok"),
            ),
            ExplanationItemInput(
                candidate=_candidate("c-fail", technical_skills=["Python"]),
                assigned_position=_position("p-fail", required_skills=["Python", "Go"]),
            ),
        ]
        response = await explain_allocations(items, provider=provider, max_concurrency=2)
        assert response.explanations[0].supporting_evidence == ["LLM evidence"]
        assert response.explanations[1].candidate_id == "c-fail"
        assert response.explanations[1].position_id == "p-fail"
        assert any("Python" in s for s in response.explanations[1].supporting_evidence)
        assert any("Go" in s for s in response.explanations[1].missing_requirements)

    def test_user_prompt_context_and_system_prompt_fields(self, monkeypatch):
        monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.40)

        assert "is_locked" in _SYSTEM_PROMPT
        assert "unassigned_reason" in _SYSTEM_PROMPT
        assert "capacity_full" in _SYSTEM_PROMPT
        assert "below_threshold" in _SYSTEM_PROMPT
        assert "all_ineligible" in _SYSTEM_PROMPT
        assert "low_cv_completeness" in _SYSTEM_PROMPT

        pos = _position("p1", required_skills=["Python"])
        locked_prompt = _build_user_prompt(
            ExplanationItemInput(
                candidate=_candidate(
                    "c-locked",
                    technical_skills=["Python"],
                    cv={"cv_completeness_score": 0.85},
                ),
                assigned_position=pos,
                is_locked=True,
            )
        )
        locked_ctx = json.loads(locked_prompt.split("CONTEXT:\n", 1)[1])
        assert locked_ctx["is_locked"] is True
        assert locked_ctx["unassigned_reason"] is None
        assert "low_cv_completeness" not in locked_ctx

        for reason in ("capacity_full", "below_threshold", "all_ineligible"):
            unassigned_prompt = _build_user_prompt(
                ExplanationItemInput(
                    candidate=_candidate(
                        f"c-{reason}",
                        cv={"cv_completeness_score": 0.30},
                    ),
                    assigned_position=None,
                    alternatives=[pos] if reason != "all_ineligible" else [],
                    is_locked=False,
                    unassigned_reason=reason,
                )
            )
            ctx = json.loads(unassigned_prompt.split("CONTEXT:\n", 1)[1])
            assert ctx["is_locked"] is False
            assert ctx["unassigned_reason"] == reason
            assert "low_cv_completeness" in ctx
            assert "0.30 < 0.40" in ctx["low_cv_completeness"]

        # Threshold override controls low_cv_completeness in _build_user_prompt too.
        custom_prompt = _build_user_prompt(
            ExplanationItemInput(
                candidate=_candidate("c-custom", cv={"cv_completeness_score": 0.55}),
                assigned_position=None,
                unassigned_reason="capacity_full",
            ),
            low_cv_completeness_threshold=0.70,
        )
        custom_ctx = json.loads(custom_prompt.split("CONTEXT:\n", 1)[1])
        assert custom_ctx["unassigned_reason"] == "capacity_full"
        assert "0.55 < 0.70" in custom_ctx["low_cv_completeness"]
