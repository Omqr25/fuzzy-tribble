"""Phase 7 Golden Evaluation Runner & Top-1 / Top-3 Placement Accuracy Suite.

Provides a reusable offline and model-backed evaluation harness over the 24-CV /
6-position Golden Evaluation Set (`tests/fixtures/golden_dataset.json`) so the
team can benchmark Top-1, Top-3, MRR, expected unassigned accuracy, and CP-SAT
placement accuracy when tuning ``ScoringWeights`` or swapping embedding models.

CLI usage:
    python -m tests.unit.test_golden_eval
    python -m tests.unit.test_golden_eval --weights lexical --threshold 0.45
    python -m tests.unit.test_golden_eval --model BAAI/bge-m3
    python -m tests.unit.test_golden_eval --model intfloat/multilingual-e5-base --weights 0.35,0.15,0.20,0.20,0.10
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from typing import Any, NamedTuple

import numpy as np
import pytest

from app.schemas.allocation import (
    AllocationSolveRequest,
    ScoringWeights,
)
from app.schemas.candidate import (
    CandidateForAllocation,
    CandidateMetadata,
    ParsedCV,
)
from app.schemas.position import (
    FacetedVectors,
    PositionConstraints,
    PositionEmbedRequest,
    PositionForAllocation,
)
import app.services.solver as solver_module
from app.services.constraints import evaluate_eligibility
from app.services.embedder import (
    EmbeddingModel,
    build_candidate_vectors,
    build_position_vectors,
    compose_candidate_academic_text,
    compose_candidate_practical_text,
    compose_candidate_skills_text,
    compose_position_academic_text,
    compose_position_practical_text,
    compose_position_skills_text,
)
from app.services.extractor import extract_with_heading_fallback
from app.services.parser import count_non_pii_text_characters, parse_cv, scrub_pii
from app.services.scorer import score_pairs
from app.services.solver import solve_allocations
from tests.conftest import (
    CONCEPT_GROUPS,
    FakeSentenceTransformer,
    offline_concept_encode,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
GOLDEN_DATASET_PATH = FIXTURES_DIR / "golden_dataset.json"
_MIN_EXTRACTED_TEXT_CHARS = 80

WEIGHT_PRESETS: dict[str, ScoringWeights] = {
    "default": ScoringWeights(),
    "lexical": ScoringWeights(
        skills_semantic=0.10,
        academic_semantic=0.05,
        practical_semantic=0.05,
        required_skills_lexical=0.60,
        preferred_skills_lexical=0.20,
    ),
    "semantic": ScoringWeights(
        skills_semantic=0.50,
        academic_semantic=0.20,
        practical_semantic=0.20,
        required_skills_lexical=0.05,
        preferred_skills_lexical=0.05,
    ),
}


@dataclass(frozen=True, slots=True)
class CandidateEvalRecord:
    """Per-candidate evaluation record comparing predicted ranking and CP-SAT placement."""

    candidate_id: str
    expected_top1: list[str]
    expected_top3: list[str]
    expected_unassigned_reason: str | None
    ranked_eligible_ids: list[str]
    assigned_position_id: str | None
    top1_hit: bool
    top3_hit: bool
    unassigned_match: bool | None


@dataclass(frozen=True, slots=True)
class GoldenEvalReport:
    """Aggregated golden dataset accuracy metrics and per-candidate diagnostics."""

    total_rankable: int
    top1_hits: int
    top3_hits: int
    top1_accuracy: float
    top3_accuracy: float
    mrr: float
    expected_unassigned_total: int
    expected_unassigned_hits: int
    assigned_rankable: int
    placement_hits: int
    placement_accuracy: float
    assignment_coverage: float
    records: list[CandidateEvalRecord]


class GoldenEntities(NamedTuple):
    """Loaded golden positions, candidates, and ground-truth dataset entries."""

    positions: list[PositionForAllocation]
    candidates: list[CandidateForAllocation]
    candidate_entries: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class _ParsedGoldenFixture:
    positions_raw: tuple[dict[str, Any], ...]
    position_requests: tuple[PositionEmbedRequest, ...]
    candidate_entries: tuple[dict[str, Any], ...]
    candidate_metadata: tuple[CandidateMetadata, ...]
    candidate_parsed_cvs: tuple[ParsedCV, ...]


@lru_cache(maxsize=1)
def _load_parsed_golden_fixture() -> _ParsedGoldenFixture:
    """Parse and extract all 24 golden CVs once per session."""
    if not GOLDEN_DATASET_PATH.is_file():
        raise FileNotFoundError(f"Missing golden dataset: {GOLDEN_DATASET_PATH}")
    dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))

    pos_raw = tuple(dataset["positions"])
    pos_requests = tuple(
        PositionEmbedRequest(
            position_id=pos["position_id"],
            title=pos["title"],
            department=pos.get("department"),
            description=pos.get("description", ""),
            responsibilities=pos["responsibilities"],
            required_skills=pos["required_skills"],
            preferred_skills=pos["preferred_skills"],
            target_majors=pos["target_majors"],
            academic_level=pos["academic_level"],
            experience_level=pos["experience_level"],
        )
        for pos in pos_raw
    )

    cand_entries = tuple(dataset["candidates"])
    cand_meta: list[CandidateMetadata] = []
    cand_cvs: list[ParsedCV] = []
    for entry in cand_entries:
        meta = CandidateMetadata.model_validate(entry["metadata"])
        cv_path = FIXTURES_DIR / entry["cv_file"]
        parsed_doc = parse_cv(cv_path.read_bytes(), cv_path.name)
        scrubbed = scrub_pii(parsed_doc.markdown)
        if count_non_pii_text_characters(scrubbed) < _MIN_EXTRACTED_TEXT_CHARS:
            parsed_cv = ParsedCV()
        else:
            parsed_cv = extract_with_heading_fallback(scrubbed)
        cand_meta.append(meta)
        cand_cvs.append(parsed_cv)

    return _ParsedGoldenFixture(
        positions_raw=pos_raw,
        position_requests=pos_requests,
        candidate_entries=cand_entries,
        candidate_metadata=tuple(cand_meta),
        candidate_parsed_cvs=tuple(cand_cvs),
    )


def load_golden_entities(
    embed_fn: Callable[[str], list[float]] | None = None,
    *,
    embed_model: EmbeddingModel | None = None,
) -> GoldenEntities:
    """Build ``PositionForAllocation`` and ``CandidateForAllocation`` lists with cached CVs.

    PDFs and DOCXs are parsed and extracted at most once per Python session via
    ``_load_parsed_golden_fixture``; only vector generation runs per caller.
    """
    if embed_fn is not None and embed_model is not None:
        raise ValueError("Pass either embed_fn or embed_model, not both.")

    fixture = _load_parsed_golden_fixture()
    encoder = offline_concept_encode if embed_fn is None else embed_fn

    positions: list[PositionForAllocation] = []
    for pos, req in zip(
        fixture.positions_raw, fixture.position_requests, strict=True
    ):
        if embed_model is not None:
            vectors = build_position_vectors(req, embed_model)
        else:
            vectors = FacetedVectors(
                skills=encoder(compose_position_skills_text(req)),
                academic=encoder(compose_position_academic_text(req)),
                practical=encoder(compose_position_practical_text(req)),
            )
        positions.append(
            PositionForAllocation(
                position_id=pos["position_id"],
                title=pos["title"],
                required_skills=pos["required_skills"],
                preferred_skills=pos["preferred_skills"],
                responsibilities=pos["responsibilities"],
                min_seats=pos["min_seats"],
                max_seats=pos["max_seats"],
                constraints=PositionConstraints(**pos["constraints"]),
                vectors=vectors,
            )
        )

    candidates: list[CandidateForAllocation] = []
    for meta, parsed_cv in zip(
        fixture.candidate_metadata, fixture.candidate_parsed_cvs, strict=True
    ):
        if embed_model is not None:
            vectors = build_candidate_vectors(meta, parsed_cv, embed_model)
        else:
            vectors = FacetedVectors(
                skills=encoder(compose_candidate_skills_text(meta, parsed_cv)),
                academic=encoder(compose_candidate_academic_text(meta, parsed_cv)),
                practical=encoder(compose_candidate_practical_text(meta, parsed_cv)),
            )
        candidates.append(
            CandidateForAllocation(
                candidate_id=meta.candidate_id,
                metadata=meta,
                parsed_cv=parsed_cv,
                vectors=vectors,
            )
        )

    return GoldenEntities(
        positions=positions,
        candidates=candidates,
        candidate_entries=list(fixture.candidate_entries),
    )


def _validate_threshold(min_match_threshold: float) -> float:
    if (
        isinstance(min_match_threshold, bool)
        or not isinstance(min_match_threshold, (int, float))
        or not math.isfinite(float(min_match_threshold))
        or not (0.0 <= float(min_match_threshold) <= 1.0)
    ):
        raise ValueError(
            f"min_match_threshold must be in [0.0, 1.0] (got {min_match_threshold!r})."
        )
    return float(min_match_threshold)


def run_golden_evaluation(
    *,
    weights: ScoringWeights | None = None,
    min_match_threshold: float = 0.45,
    embed_model: EmbeddingModel | None = None,
) -> GoldenEvalReport:
    """Evaluate eligibility, hybrid scoring, and CP-SAT placement on the golden dataset."""
    threshold = _validate_threshold(min_match_threshold)
    resolved_weights = ScoringWeights() if weights is None else weights
    if not isinstance(resolved_weights, ScoringWeights):
        raise ValueError("weights must be a ScoringWeights instance or None.")

    entities = load_golden_entities(embed_model=embed_model)
    positions = entities.positions
    candidates = entities.candidates

    eligibility = evaluate_eligibility(candidates, positions)
    scoring = score_pairs(candidates, positions, weights=resolved_weights)
    request = AllocationSolveRequest(
        candidates=candidates,
        positions=positions,
        weights=resolved_weights,
        min_match_threshold=threshold,
        top_k_per_candidate=12,
    )
    response = solve_allocations(
        request,
        model_version=(
            embed_model.model_version
            if embed_model is not None
            else "offline-concept-encoder"
        ),
    )
    if response.solver_status not in ("OPTIMAL", "FEASIBLE"):
        raise RuntimeError(
            f"Golden allocation solve failed with status {response.solver_status}."
        )

    assigned_by_id = {
        assignment.candidate_id: assignment.position_id
        for assignment in response.assignments
    }
    unassigned_reason_by_id = {
        unassigned.candidate_id: unassigned.reason
        for unassigned in response.unassigned_candidates
    }

    records: list[CandidateEvalRecord] = []
    total_rankable = 0
    top1_hits = 0
    top3_hits = 0
    reciprocal_ranks: list[float] = []
    expected_unassigned_total = 0
    expected_unassigned_hits = 0
    assigned_rankable = 0
    placement_hits = 0

    for cand_idx, entry in enumerate(entities.candidate_entries):
        cand_id = candidates[cand_idx].candidate_id
        expected_top1 = list(entry["expected_top1_position_ids"])
        expected_top3 = list(entry["expected_top3_position_ids"])
        expected_unassigned = entry["expected_unassigned_reason"]

        eligible_indices = [
            pos_idx
            for pos_idx in range(len(positions))
            if bool(eligibility.eligibility_matrix[cand_idx, pos_idx])
        ]
        ranked_pairs = sorted(
            (
                (
                    positions[pos_idx].position_id,
                    float(scoring.total_scores[cand_idx, pos_idx]),
                    pos_idx,
                )
                for pos_idx in eligible_indices
            ),
            key=lambda item: (-item[1], item[2]),
        )
        ranked_eligible_ids = [pid for pid, _, _ in ranked_pairs]
        assigned_position_id = assigned_by_id.get(cand_id)

        is_rankable = len(expected_top1) > 0
        expected_top1_set = set(expected_top1)
        top1_hit = bool(
            is_rankable
            and ranked_pairs
            and ranked_pairs[0][1] >= threshold
            and ranked_pairs[0][0] in expected_top1_set
        )
        top3_eligible_above = [
            pid for pid, sc, _ in ranked_pairs[:3] if sc >= threshold
        ]
        top3_hit = bool(
            is_rankable and (set(top3_eligible_above) & expected_top1_set)
        )

        if expected_unassigned is not None:
            unassigned_match: bool | None = (
                assigned_position_id is None
                and unassigned_reason_by_id.get(cand_id) == expected_unassigned
            )
            expected_unassigned_total += 1
            if unassigned_match:
                expected_unassigned_hits += 1
        else:
            unassigned_match = None

        if is_rankable:
            total_rankable += 1
            if top1_hit:
                top1_hits += 1
            if top3_hit:
                top3_hits += 1

            rr = 0.0
            for rank, (pid, sc, _) in enumerate(ranked_pairs, start=1):
                if sc >= threshold and pid in expected_top1_set:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

            if assigned_position_id is not None:
                assigned_rankable += 1
                if assigned_position_id in expected_top1_set:
                    placement_hits += 1

        records.append(
            CandidateEvalRecord(
                candidate_id=cand_id,
                expected_top1=expected_top1,
                expected_top3=expected_top3,
                expected_unassigned_reason=expected_unassigned,
                ranked_eligible_ids=ranked_eligible_ids,
                assigned_position_id=assigned_position_id,
                top1_hit=top1_hit,
                top3_hit=top3_hit,
                unassigned_match=unassigned_match,
            )
        )

    top1_accuracy = top1_hits / total_rankable if total_rankable > 0 else 0.0
    top3_accuracy = top3_hits / total_rankable if total_rankable > 0 else 0.0
    mrr = sum(reciprocal_ranks) / total_rankable if total_rankable > 0 else 0.0
    placement_accuracy = (
        placement_hits / assigned_rankable if assigned_rankable > 0 else 0.0
    )
    assignment_coverage = (
        assigned_rankable / total_rankable if total_rankable > 0 else 0.0
    )

    return GoldenEvalReport(
        total_rankable=total_rankable,
        top1_hits=top1_hits,
        top3_hits=top3_hits,
        top1_accuracy=top1_accuracy,
        top3_accuracy=top3_accuracy,
        mrr=mrr,
        expected_unassigned_total=expected_unassigned_total,
        expected_unassigned_hits=expected_unassigned_hits,
        assigned_rankable=assigned_rankable,
        placement_hits=placement_hits,
        placement_accuracy=placement_accuracy,
        assignment_coverage=assignment_coverage,
        records=records,
    )


# ── CLI Reporting & Entrypoint ─────────────────────────────────────────────


def _parse_weights_arg(raw: str | None) -> tuple[str, ScoringWeights]:
    """Parse a preset name, comma-separated 5-tuple, key=val pairs, or JSON."""
    if raw is None:
        return "default", WEIGHT_PRESETS["default"]

    cleaned = raw.strip()
    preset_key = cleaned.lower().replace("_", "-")
    preset_aliases = {
        "default": "default",
        "lexical": "lexical",
        "lexical-heavy": "lexical",
        "semantic": "semantic",
        "semantic-heavy": "semantic",
    }
    if preset_key in preset_aliases:
        canonical = preset_aliases[preset_key]
        return canonical, WEIGHT_PRESETS[canonical]

    if cleaned.startswith("{"):
        return "custom-json", ScoringWeights.model_validate_json(cleaned)

    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if len(parts) == 5 and all("=" not in part for part in parts):
        values = [float(part) for part in parts]
        return "custom", ScoringWeights(
            skills_semantic=values[0],
            academic_semantic=values[1],
            practical_semantic=values[2],
            required_skills_lexical=values[3],
            preferred_skills_lexical=values[4],
        )

    if "=" in cleaned:
        kv_map: dict[str, float] = {}
        for part in parts:
            if "=" not in part:
                raise ValueError(f"Invalid weight key=value entry: {part!r}")
            key, val = part.split("=", 1)
            kv_map[key.strip()] = float(val.strip())
        return "custom", ScoringWeights.model_validate(kv_map)

    raise ValueError(
        "Invalid --weights value. Expected preset (default, lexical, semantic), "
        "5 comma-separated floats, key=value pairs, or JSON."
    )


def _resolve_cli_embed_model(model_name: str | None) -> tuple[str, EmbeddingModel | None]:
    if model_name is None or model_name.strip().lower() == "offline":
        return "offline-concept-encoder", None
    cleaned = model_name.strip()
    if cleaned.lower() == "fake":
        return "fake-sentence-transformer", EmbeddingModel(
            "fake-sentence-transformer",
            _model=FakeSentenceTransformer(dimension=8),
        )
    return cleaned, EmbeddingModel(cleaned)


def format_golden_eval_report(
    report: GoldenEvalReport,
    *,
    model_label: str,
    weights_label: str,
    weights: ScoringWeights,
    threshold: float,
) -> str:
    """Format a human-readable summary and per-candidate breakdown table."""
    unassigned_acc = (
        report.expected_unassigned_hits / report.expected_unassigned_total
        if report.expected_unassigned_total > 0
        else 0.0
    )
    lines = [
        "=== Syriatel Golden Evaluation Report ===",
        f"Model     : {model_label}",
        (
            f"Weights   : {weights_label} "
            f"(skills_sem={weights.skills_semantic:.2f}, "
            f"acad_sem={weights.academic_semantic:.2f}, "
            f"prac_sem={weights.practical_semantic:.2f}, "
            f"req_lex={weights.required_skills_lexical:.2f}, "
            f"pref_lex={weights.preferred_skills_lexical:.2f})"
        ),
        f"Threshold : {threshold:.2f}",
        "",
        "Summary Metrics",
        "-" * 56,
        (
            f"Top-1 Accuracy           : {report.top1_hits}/{report.total_rankable} "
            f"({report.top1_accuracy:.1%})"
        ),
        (
            f"Top-3 Accuracy           : {report.top3_hits}/{report.total_rankable} "
            f"({report.top3_accuracy:.1%})"
        ),
        f"MRR                      : {report.mrr:.4f}",
        (
            f"Placement Accuracy (SAT) : {report.placement_hits}/{report.assigned_rankable} "
            f"({report.placement_accuracy:.1%})"
        ),
        (
            f"Assignment Coverage (SAT): {report.assigned_rankable}/{report.total_rankable} "
            f"({report.assignment_coverage:.1%})"
        ),
        (
            f"Expected Unassigned Match: {report.expected_unassigned_hits}/"
            f"{report.expected_unassigned_total} ({unassigned_acc:.1%})"
        ),
        "",
        "Per-Candidate Breakdown",
    ]
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for rec in report.records:
        exp1_str = ",".join(rec.expected_top1) if rec.expected_top1 else "-"
        ranked_str = (
            ",".join(rec.ranked_eligible_ids[:3])
            if rec.ranked_eligible_ids
            else "-"
        )
        assigned_str = rec.assigned_position_id or "-"
        t1_str = "PASS" if rec.top1_hit else ("-" if not rec.expected_top1 else "FAIL")
        t3_str = "PASS" if rec.top3_hit else ("-" if not rec.expected_top1 else "FAIL")
        if rec.unassigned_match is None:
            un_str = "-"
        elif rec.unassigned_match:
            un_str = f"PASS ({rec.expected_unassigned_reason})"
        else:
            un_str = f"FAIL ({rec.expected_unassigned_reason})"
        rows.append(
            (rec.candidate_id, exp1_str, ranked_str, assigned_str, t1_str, t3_str, un_str)
        )

    headers = (
        "Candidate",
        "Expected Top-1",
        "Ranked Eligible (Top-3)",
        "Assigned",
        "T1",
        "T3",
        "Unassigned",
    )
    widths = [
        max(len(headers[idx]), *(len(row[idx]) for row in rows))
        for idx in range(len(headers))
    ]
    header_line = "  ".join(
        headers[idx].ljust(widths[idx]) if idx < 6 else headers[idx]
        for idx in range(len(headers))
    )
    lines.append(header_line)
    lines.append("-" * max(len(header_line), sum(widths) + 2 * (len(widths) - 1)))
    for row in rows:
        lines.append(
            "  ".join(
                row[idx].ljust(widths[idx]) if idx < 6 else row[idx]
                for idx in range(len(row))
            )
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Golden Evaluation Set Top-1 / Top-3 / MRR / CP-SAT Placement benchmark."
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "SentenceTransformer model name (e.g. BAAI/bge-m3, intfloat/multilingual-e5-base), "
            "'offline' (default deterministic concept encoder), or 'fake'."
        ),
    )
    parser.add_argument(
        "--weights",
        default="default",
        help=(
            "ScoringWeights preset (default, lexical, semantic), 5 comma-separated floats "
            "(skills_sem,acad_sem,prac_sem,req_lex,pref_lex), key=value pairs, or JSON."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Minimum match threshold in [0.0, 1.0] (default: 0.45).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        threshold = _validate_threshold(args.threshold)
        weights_label, weights = _parse_weights_arg(args.weights)
    except ValueError as exc:
        parser.error(str(exc))

    model_label, embed_model = _resolve_cli_embed_model(args.model)
    report = run_golden_evaluation(
        weights=weights,
        min_match_threshold=threshold,
        embed_model=embed_model,
    )
    print(
        format_golden_eval_report(
            report,
            model_label=model_label,
            weights_label=weights_label,
            weights=weights,
            threshold=threshold,
        )
    )
    return 0


# ── Pytest Suite ───────────────────────────────────────────────────────────


def _assert_valid_report(report: GoldenEvalReport) -> None:
    assert len(report.records) == 24
    assert report.total_rankable == 19
    assert report.expected_unassigned_total == 5
    assert 0 <= report.top1_hits <= report.total_rankable
    assert 0 <= report.top3_hits <= report.total_rankable
    assert 0 <= report.assigned_rankable <= report.total_rankable
    assert 0 <= report.placement_hits <= report.assigned_rankable
    assert 0 <= report.expected_unassigned_hits <= report.expected_unassigned_total
    assert 0.0 <= report.top1_accuracy <= 1.0
    assert 0.0 <= report.top3_accuracy <= 1.0
    assert 0.0 <= report.mrr <= 1.0
    assert 0.0 <= report.placement_accuracy <= 1.0
    assert 0.0 <= report.assignment_coverage <= 1.0
    expected_placement = (
        report.placement_hits / report.assigned_rankable
        if report.assigned_rankable > 0
        else 0.0
    )
    expected_coverage = (
        report.assigned_rankable / report.total_rankable
        if report.total_rankable > 0
        else 0.0
    )
    assert report.placement_accuracy == pytest.approx(expected_placement)
    assert report.assignment_coverage == pytest.approx(expected_coverage)


class TestGoldenEvaluationSuite:
    def test_offline_baseline_golden_evaluation(self) -> None:
        report = run_golden_evaluation()
        _assert_valid_report(report)

        assert report.top1_accuracy >= 0.90
        assert report.top3_accuracy == 1.0
        assert report.mrr >= 0.90
        assert report.expected_unassigned_hits == report.expected_unassigned_total
        assert report.placement_accuracy >= 0.90
        assert report.assignment_coverage >= 0.85

        records_by_id = {rec.candidate_id: rec for rec in report.records}
        assert records_by_id["cand_23"].unassigned_match is True
        assert records_by_id["cand_18"].unassigned_match is True
        assert records_by_id["cand_24"].unassigned_match is True

    def test_load_golden_entities_caches_parsed_cvs_per_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _load_parsed_golden_fixture.cache_clear()
        parse_calls = 0
        original_parse_cv = parse_cv

        def counting_parse_cv(content: bytes, filename: str):
            nonlocal parse_calls
            parse_calls += 1
            return original_parse_cv(content, filename)

        monkeypatch.setattr(sys.modules[__name__], "parse_cv", counting_parse_cv)

        first = load_golden_entities(offline_concept_encode)
        second = load_golden_entities(lambda _text: [1.0, 0.0])

        assert parse_calls == 24
        assert len(first.positions) == 6
        assert len(first.candidates) == 24
        assert len(second.candidates) == 24
        assert len(first.candidates[0].vectors.skills) == len(CONCEPT_GROUPS)
        assert first.candidates[0].vectors.skills != second.candidates[0].vectors.skills

    @pytest.mark.parametrize("preset_name", ["default", "lexical", "semantic"])
    def test_scoring_weight_tuning_returns_valid_metrics(
        self, preset_name: str
    ) -> None:
        weights = WEIGHT_PRESETS[preset_name]
        report = run_golden_evaluation(weights=weights)
        _assert_valid_report(report)

        assert report.top1_accuracy >= 0.90
        assert report.top3_accuracy == 1.0
        assert report.mrr >= 0.90
        assert report.expected_unassigned_hits == report.expected_unassigned_total
        assert report.placement_accuracy >= 0.90
        assert report.assignment_coverage >= 0.85

    @pytest.mark.parametrize(
        ("model_name", "expect_e5_prefix"),
        [
            ("fake-bge-m3", False),
            ("intfloat/multilingual-e5-base", True),
        ],
    )
    def test_real_embedding_model_wrapper_end_to_end(
        self,
        model_name: str,
        expect_e5_prefix: bool,
    ) -> None:
        fake_backend = FakeSentenceTransformer(dimension=8)
        embed_model = EmbeddingModel(model_name, _model=fake_backend)

        report = run_golden_evaluation(embed_model=embed_model)
        _assert_valid_report(report)

        # 6 positions + 23 non-empty candidates (cand_24 has empty facets -> zero vectors).
        assert len(fake_backend.calls) == 29
        assert all(call["normalize_embeddings"] is True for call in fake_backend.calls)
        position_sentences = fake_backend.calls[0]["sentences"]
        assert isinstance(position_sentences, list)
        if expect_e5_prefix:
            assert all(s.startswith("query: ") for s in position_sentences)
            assert any(
                s.startswith("passage: ")
                for call in fake_backend.calls[6:]
                for s in call["sentences"]
            )
        else:
            assert not any(s.startswith("query: ") for s in position_sentences)

        assert report.top1_accuracy >= 0.90
        assert report.top3_accuracy == 1.0
        assert report.mrr >= 0.90
        assert report.placement_accuracy >= 0.90
        assert report.assignment_coverage >= 0.85

    def test_threshold_gating_and_invalid_inputs(self) -> None:
        strict_report = run_golden_evaluation(min_match_threshold=0.999)
        _assert_valid_report(strict_report)
        assert strict_report.top1_accuracy < 0.25
        assert strict_report.top3_accuracy < 0.25
        assert strict_report.assignment_coverage < 0.25

        with pytest.raises(ValueError, match="min_match_threshold"):
            run_golden_evaluation(min_match_threshold=1.5)

        with pytest.raises(ValueError, match="either embed_fn or embed_model"):
            load_golden_entities(
                offline_concept_encode,
                embed_model=EmbeddingModel(
                    "fake", _model=FakeSentenceTransformer(dimension=4)
                ),
            )

    def test_zero_vector_embeddings_fail_threshold_gating(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_entities = load_golden_entities()
        zero_vec = [0.0] * len(CONCEPT_GROUPS)
        zero_candidates = [
            cand.model_copy(
                update={
                    "vectors": FacetedVectors(
                        skills=list(zero_vec),
                        academic=list(zero_vec),
                        practical=list(zero_vec),
                    )
                }
            )
            for cand in base_entities.candidates
        ]
        zero_entities = GoldenEntities(
            positions=base_entities.positions,
            candidates=zero_candidates,
            candidate_entries=base_entities.candidate_entries,
        )
        monkeypatch.setattr(
            sys.modules[__name__],
            "load_golden_entities",
            lambda embed_fn=None, *, embed_model=None: zero_entities,
        )

        report = run_golden_evaluation()
        _assert_valid_report(report)
        assert report.top1_accuracy == 0.0
        assert report.top3_accuracy == 0.0
        assert report.mrr == 0.0
        assert report.assigned_rankable == 0
        assert report.placement_hits == 0
        assert report.placement_accuracy == 0.0
        assert report.assignment_coverage == 0.0

    def test_reversed_scores_fail_top3_and_lower_placement_accuracy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original_score_pairs = score_pairs

        def reversed_score_pairs(candidates, positions, weights=None):
            result = original_score_pairs(candidates, positions, weights=weights)
            reversed_total = np.clip(1.0 - result.total_scores, 0.0, 1.0)
            return replace(result, total_scores=reversed_total)

        monkeypatch.setattr(sys.modules[__name__], "score_pairs", reversed_score_pairs)
        monkeypatch.setattr(solver_module, "score_pairs", reversed_score_pairs)

        report = run_golden_evaluation()
        _assert_valid_report(report)

        records_by_id = {rec.candidate_id: rec for rec in report.records}
        cand_11 = records_by_id["cand_11"]
        assert cand_11.ranked_eligible_ids[3] == "pos_devops"
        assert cand_11.top3_hit is False
        assert report.top3_accuracy < 1.0
        assert report.mrr < 1.0
        assert report.assigned_rankable > 0
        assert report.placement_accuracy < 1.0

    def test_assigning_telecom_or_cybersecurity_to_frontend_lowers_placement_accuracy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original_score_pairs = score_pairs

        def misrank_to_frontend(candidates, positions, weights=None):
            result = original_score_pairs(candidates, positions, weights=weights)
            scores = result.total_scores.copy()
            cand_idx = {cid: idx for idx, cid in enumerate(result.candidate_ids)}
            pos_idx = {pid: idx for idx, pid in enumerate(result.position_ids)}
            frontend_j = pos_idx["pos_frontend"]
            scores[cand_idx["cand_07"], pos_idx["pos_telecom"]] = 0.10
            scores[cand_idx["cand_07"], frontend_j] = 0.999
            scores[cand_idx["cand_12"], pos_idx["pos_cybersecurity"]] = 0.10
            scores[cand_idx["cand_12"], frontend_j] = 0.999
            return replace(result, total_scores=scores)

        monkeypatch.setattr(sys.modules[__name__], "score_pairs", misrank_to_frontend)
        monkeypatch.setattr(solver_module, "score_pairs", misrank_to_frontend)

        report = run_golden_evaluation()
        _assert_valid_report(report)

        records_by_id = {rec.candidate_id: rec for rec in report.records}
        assert records_by_id["cand_07"].assigned_position_id == "pos_frontend"
        assert records_by_id["cand_12"].assigned_position_id == "pos_frontend"
        assert records_by_id["cand_07"].top3_hit is False
        assert records_by_id["cand_12"].top3_hit is False
        assert report.placement_hits <= report.assigned_rankable - 2
        assert report.placement_accuracy < 1.0

    def test_cli_entrypoint_and_weight_parsing(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exit_code = main(["--weights", "lexical", "--threshold", "0.45"])
        assert exit_code == 0

        captured = capsys.readouterr()
        assert "Syriatel Golden Evaluation Report" in captured.out
        assert "Top-1 Accuracy" in captured.out
        assert "Top-3 Accuracy" in captured.out
        assert "MRR" in captured.out
        assert "Placement Accuracy (SAT)" in captured.out
        assert "Assignment Coverage (SAT)" in captured.out
        assert "cand_01" in captured.out
        assert "cand_24" in captured.out

        label, parsed_weights = _parse_weights_arg("0.40,0.10,0.20,0.20,0.10")
        assert label == "custom"
        assert parsed_weights.skills_semantic == pytest.approx(0.40)

        with pytest.raises(ValueError, match="Invalid --weights"):
            _parse_weights_arg("not-a-preset")


if __name__ == "__main__":
    raise SystemExit(main())
