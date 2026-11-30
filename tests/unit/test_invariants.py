"""Phase 7 Golden Evaluation Set & Solver/Pipeline Invariant Tests.

Validates:
1. All 24 Golden Evaluation Set CVs and ``tests/fixtures/golden_dataset.json``
   across parsing, PII scrubbing, fallback extraction, schema compliance,
   Arabic/Syrian normalization, hard eligibility, hybrid scoring, and CP-SAT
   allocation.
2. All solver and pipeline invariants across 40 deterministic seeded randomized
   cohorts plus targeted boundary/stress cohorts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import numpy as np
import pytest

from app.schemas.allocation import (
    AllocationSolveRequest,
    AllocationSolveResponse,
    LockedOverride,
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
from app.services.constraints import EligibilityResult, evaluate_eligibility
from app.services.embedder import (
    compose_candidate_academic_text,
    compose_candidate_practical_text,
    compose_candidate_skills_text,
    compose_position_academic_text,
    compose_position_practical_text,
    compose_position_skills_text,
)
from app.services.extractor import extract_structured_cv, extract_with_heading_fallback
from app.services.parser import (
    count_non_pii_text_characters,
    parse_cv,
    scrub_pii,
)
from app.services.scorer import (
    PrunedGraph,
    ScoringResult,
    prune_sparse_graph,
    score_pairs,
)
from app.services.solver import solve_allocations
from app.services.text_matching import (
    compile_phrase_pattern,
    contains_phrase,
    normalize_text,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
GOLDEN_DATASET_PATH = FIXTURES_DIR / "golden_dataset.json"

# Canonical concept buckets used by the offline deterministic domain embedder so
# Golden Evaluation Set tests verify semantic + lexical ranking without network.
_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("python", "fastapi", "postgresql", "redis", "pytest", "microservices", "rest apis", "backend", "django", "asp.net", "node.js", "socket.io", "واجهات برمجية", "الواجهات البرمجية", "خلفية", "الخلفية"),
    ("sql", "pandas", "power bi", "tableau", "data analysis", "etl", "statistics", "excel", "data science", "business informatics", "تحليل البيانات", "الاحصاء", "الاحصاء التطبيقي", "ذكاء الاعمال"),
    ("lte", "5g", "rf planning", "telecommunications", "telecommunications engineering", "communications engineering", "electrical engineering", "cisco", "huawei", "transmission", "matlab", "networking", "هندسة الاتصالات", "هندسة اتصالات", "اتصالات", "الشبكات الخليوية", "التراسل"),
    ("kubernetes", "docker", "terraform", "linux", "ci/cd", "ansible", "gitlab ci", "prometheus", "bash", "computer engineering", "البنية التحتية", "السحابية"),
    ("siem", "wireshark", "nmap", "incident response", "splunk", "iso 27001", "firewall", "penetration testing", "cybersecurity", "information security", "network engineering", "امن المعلومات", "امن الشبكات", "امن سيبراني"),
    ("react", "typescript", "flutter", "dart", "next.js", "tailwind css", "playwright", "selenium", "multimedia engineering", "mobile", "frontend", "تطبيقات الموبايل", "الموبايل"),
    ("computer science", "software engineering", "information technology", "informatics engineering", "هندسة معلوماتية", "هندسه معلوماتيه", "هندسة برمجيات", "bsc", "bachelor", "بكالوريوس"),
    ("print layout", "typography", "fine arts", "event coordination", "book binding", "التصميم الطباعي", "الفنون الجميلة", "مطبعة", "الفعاليات الثقافية"),
)
_CONCEPT_PATTERNS: tuple[tuple[tuple[str, object], ...], ...] = tuple(
    tuple((term, compile_phrase_pattern(normalize_text(term))) for term in group)
    for group in _CONCEPT_GROUPS
)


def _domain_concept_vector(text: str) -> list[float]:
    """Build a deterministic L2-normalized vector over domain concept buckets."""
    norm_text = normalize_text(text)
    if not norm_text:
        return [0.0] * len(_CONCEPT_PATTERNS)

    vec = np.zeros(len(_CONCEPT_PATTERNS), dtype=np.float64)
    for idx, term_patterns in enumerate(_CONCEPT_PATTERNS):
        hits = sum(
            1
            for term, pattern in term_patterns
            if contains_phrase(norm_text, pattern, normalize_text(term))
        )
        vec[idx] = float(hits)

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return [0.0] * len(_CONCEPT_PATTERNS)
    return (vec / norm).tolist()


def _load_golden_dataset() -> dict:
    assert GOLDEN_DATASET_PATH.is_file(), f"Missing {GOLDEN_DATASET_PATH}"
    return json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))


# ── Shared Invariant Assertion Engine ──────────────────────────────────────


def _assert_all_pipeline_and_solver_invariants(
    request: AllocationSolveRequest,
    response: AllocationSolveResponse,
    eligibility: EligibilityResult,
    scoring: ScoringResult,
    graph: PrunedGraph,
) -> None:
    """Assert every Phase 5/6/7 invariant on a solved cohort."""
    n_candidates = len(request.candidates)
    n_positions = len(request.positions)
    cand_idx_by_id = {c.candidate_id: idx for idx, c in enumerate(request.candidates)}
    pos_idx_by_id = {p.position_id: idx for idx, p in enumerate(request.positions)}
    pos_by_id = {p.position_id: p for p in request.positions}

    # 1. Insufficient qualified candidates or valid locks must never trigger INFEASIBLE.
    assert response.solver_status in {"OPTIMAL", "FEASIBLE"}

    # 2. Determinism check: identical inputs produce byte-for-byte identical outputs.
    repeat_response = solve_allocations(request)
    assert response == repeat_response

    # 3. Unlocked sparse graph edges never leak hard constraint or threshold violations.
    expected_locked = {lo.candidate_id: lo.position_id for lo in request.locked_overrides}
    for edge in graph.edges:
        is_expected_lock = expected_locked.get(edge.candidate_id) == edge.position_id
        assert edge.is_locked is is_expected_lock
        if not edge.is_locked:
            assert bool(eligibility.eligibility_matrix[edge.candidate_idx, edge.position_idx]) is True
            assert edge.score >= request.min_match_threshold

    for cand_idx, cand_edges in graph.edges_by_candidate.items():
        has_lock = any(e.is_locked for e in cand_edges)
        max_allowed = min(request.top_k_per_candidate, n_positions) + (1 if has_lock else 0)
        assert len(cand_edges) <= max_allowed
        assert [e.position_idx for e in cand_edges] == [
            e.position_idx
            for e in sorted(cand_edges, key=lambda item: (-item.score, item.position_idx))
        ]

    # 4. No candidate double-assignment + exact partition into assigned & unassigned.
    assigned_ids = [a.candidate_id for a in response.assignments]
    unassigned_ids = [u.candidate_id for u in response.unassigned_candidates]
    assert len(assigned_ids) == len(set(assigned_ids))
    assert len(unassigned_ids) == len(set(unassigned_ids))
    assert set(assigned_ids).isdisjoint(set(unassigned_ids))
    assert set(assigned_ids) | set(unassigned_ids) == set(cand_idx_by_id.keys())
    assert len(assigned_ids) + len(unassigned_ids) == n_candidates

    # 5. Assignment-level invariants: eligibility, threshold, score parity, locks, alternatives.
    assigned_counts = {p.position_id: 0 for p in request.positions}
    assigned_by_cand = {}
    for assignment in response.assignments:
        cand_idx = cand_idx_by_id[assignment.candidate_id]
        pos_idx = pos_idx_by_id[assignment.position_id]
        assigned_counts[assignment.position_id] += 1
        assigned_by_cand[assignment.candidate_id] = assignment

        is_lock = expected_locked.get(assignment.candidate_id) == assignment.position_id
        assert assignment.is_locked is is_lock

        is_eligible = bool(eligibility.eligibility_matrix[cand_idx, pos_idx])
        if not assignment.is_locked:
            assert is_eligible is True
            assert assignment.score >= request.min_match_threshold
        elif not is_eligible or assignment.score < request.min_match_threshold:
            assert assignment.needs_review is True
            assert len(assignment.review_reasons) >= 1

        assert math.isclose(
            assignment.score,
            float(scoring.total_scores[cand_idx, pos_idx]),
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        assert assignment.needs_review is bool(assignment.review_reasons)

        assert len(assignment.alternatives) <= 2
        alt_scores = [alt.score for alt in assignment.alternatives]
        assert alt_scores == sorted(alt_scores, reverse=True)
        for alt in assignment.alternatives:
            assert alt.position_id != assignment.position_id
            alt_pos_idx = pos_idx_by_id[alt.position_id]
            assert bool(eligibility.eligibility_matrix[cand_idx, alt_pos_idx]) is True

    # 6. Valid locked overrides are always honored with is_locked=True.
    for cid, pid in expected_locked.items():
        assert cid in assigned_by_cand
        assert assigned_by_cand[cid].position_id == pid
        assert assigned_by_cand[cid].is_locked is True

    # 7. Seat bounds: no position exceeds max_seats, and unfilled deficit is exact.
    for pos in request.positions:
        assert assigned_counts[pos.position_id] <= pos.max_seats

    unfilled_by_id = {u.position_id: u for u in response.unfilled_positions}
    assert len(unfilled_by_id) == len(response.unfilled_positions)
    for pos in request.positions:
        count = assigned_counts[pos.position_id]
        expected_deficit = max(0, pos.min_seats - count)
        if expected_deficit > 0:
            assert pos.position_id in unfilled_by_id
            u_pos = unfilled_by_id[pos.position_id]
            assert u_pos.min_seats == pos.min_seats
            assert u_pos.max_seats == pos.max_seats
            assert u_pos.assigned_count == count
            assert u_pos.deficit == expected_deficit
        else:
            assert pos.position_id not in unfilled_by_id

    # 8. Unassigned reason, disqualification summary, alternatives, and optimality check.
    for un in response.unassigned_candidates:
        cand_idx = cand_idx_by_id[un.candidate_id]
        assert un.candidate_id not in expected_locked
        has_elig = bool(np.any(eligibility.eligibility_matrix[cand_idx]))
        has_above = bool(
            np.any(
                eligibility.eligibility_matrix[cand_idx]
                & (scoring.total_scores[cand_idx] >= request.min_match_threshold)
            )
        )
        if not has_elig:
            assert un.reason == "all_ineligible"
            assert set(un.disqualification_summary.keys()) == set(pos_idx_by_id.keys())
            assert un.alternatives == []
        elif not has_above:
            assert un.reason == "below_threshold"
        else:
            assert un.reason == "capacity_full"

        assert len(un.alternatives) <= 2
        alt_scores = [alt.score for alt in un.alternatives]
        assert alt_scores == sorted(alt_scores, reverse=True)
        for alt in un.alternatives:
            assert bool(eligibility.eligibility_matrix[cand_idx, pos_idx_by_id[alt.position_id]]) is True

        # Optimality invariant: an unassigned candidate cannot have a positive-weight
        # surviving edge to a position that still has open capacity under max_seats.
        if response.solver_status == "OPTIMAL":
            for edge in graph.edges_by_candidate[cand_idx]:
                if edge.scaled_weight > 0:
                    assert assigned_counts[edge.position_id] == pos_by_id[edge.position_id].max_seats


# ── Part 1: Golden Evaluation Set Validation ───────────────────────────────


class TestGoldenEvaluationSet:
    def test_golden_dataset_structure_and_diversity(self) -> None:
        dataset = _load_golden_dataset()
        positions = dataset["positions"]
        candidates = dataset["candidates"]

        assert len(positions) == 6
        assert len(candidates) == 24

        # Validate PositionEmbedRequest & PositionConstraints schemas
        pos_ids = []
        for pos in positions:
            embed_req = PositionEmbedRequest(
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
            constraints = PositionConstraints(**pos["constraints"])
            assert pos["min_seats"] >= 0
            assert pos["max_seats"] >= 1
            assert pos["min_seats"] <= pos["max_seats"]
            assert embed_req.position_id == pos["position_id"]
            assert isinstance(constraints, PositionConstraints)
            pos_ids.append(pos["position_id"])
        assert len(set(pos_ids)) == 6

        # Validate candidate files & diversity requirements
        extensions = {".docx": 0, ".pdf": 0}
        statuses = set()
        unassigned_reasons = set()
        cand_ids = []
        for entry in candidates:
            meta = CandidateMetadata.model_validate(entry["metadata"])
            cand_ids.append(meta.candidate_id)
            cv_path = FIXTURES_DIR / entry["cv_file"]
            assert cv_path.is_file(), f"Missing fixture CV: {cv_path}"
            suffix = cv_path.suffix.lower()
            assert suffix in extensions
            extensions[suffix] += 1
            assert len(entry["pii_secrets"]) >= 1
            statuses.add(entry["expected_extraction_status"])
            unassigned_reasons.add(entry["expected_unassigned_reason"])

        assert len(set(cand_ids)) == 24
        assert extensions[".docx"] >= 10
        assert extensions[".pdf"] >= 10
        assert statuses == {"completed", "needs_ocr"}
        assert {"all_ineligible", "below_threshold", None}.issubset(unassigned_reasons)

    @pytest.mark.anyio
    async def test_all_24_cvs_parse_scrub_and_extract_cleanly(self) -> None:
        dataset = _load_golden_dataset()
        low_completeness_count = 0
        needs_ocr_count = 0

        for entry in dataset["candidates"]:
            cv_path = FIXTURES_DIR / entry["cv_file"]
            parsed_doc = parse_cv(cv_path.read_bytes(), cv_path.name)
            scrubbed = scrub_pii(parsed_doc.markdown)
            non_pii_chars = count_non_pii_text_characters(scrubbed)

            # Every PII secret must be completely scrubbed from markdown
            for secret in entry["pii_secrets"]:
                assert secret not in scrubbed
                assert secret.lower() not in scrubbed.lower()
            assert "[REDACTED_EMAIL]" in scrubbed
            assert "[REDACTED_PHONE]" in scrubbed
            assert "[REDACTED_ID]" in scrubbed

            # Preserved tech tokens must survive PII scrubbing intact
            for token in entry.get("preserved_tech_tokens", []):
                assert token in parsed_doc.markdown
                assert token in scrubbed

            if entry["expected_extraction_status"] == "needs_ocr":
                needs_ocr_count += 1
                assert non_pii_chars < 80
                continue

            assert non_pii_chars >= 80
            extracted = await extract_structured_cv(scrubbed, provider=None)
            assert extracted.extraction_method == "fallback_heuristic"
            parsed_cv = extracted.parsed_cv

            # Ensure no PII leaked into any extracted ParsedCV field
            extracted_blob = " ".join(
                [
                    *parsed_cv.skills,
                    parsed_cv.experience_summary,
                    parsed_cv.education_summary,
                    parsed_cv.projects_summary,
                    *parsed_cv.certifications,
                    *parsed_cv.languages,
                ]
            ).lower()
            for secret in entry["pii_secrets"]:
                assert secret.lower() not in extracted_blob

            extracted_skills_lower = {s.casefold() for s in parsed_cv.skills}
            for expected_skill in entry["expected_skills"]:
                assert expected_skill.casefold() in extracted_skills_lower, (
                    f"{entry['cv_file']}: expected skill {expected_skill!r} not in {parsed_cv.skills}"
                )

            if parsed_cv.cv_completeness_score < 0.40:
                low_completeness_count += 1

        assert needs_ocr_count >= 1
        assert low_completeness_count >= 1

    def test_golden_dataset_eligibility_scoring_and_allocation_invariants(self) -> None:
        dataset = _load_golden_dataset()

        positions: list[PositionForAllocation] = []
        for pos in dataset["positions"]:
            embed_req = PositionEmbedRequest(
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
                    vectors=FacetedVectors(
                        skills=_domain_concept_vector(compose_position_skills_text(embed_req)),
                        academic=_domain_concept_vector(compose_position_academic_text(embed_req)),
                        practical=_domain_concept_vector(compose_position_practical_text(embed_req)),
                    ),
                )
            )

        candidates: list[CandidateForAllocation] = []
        for entry in dataset["candidates"]:
            meta = CandidateMetadata.model_validate(entry["metadata"])
            cv_path = FIXTURES_DIR / entry["cv_file"]
            parsed_doc = parse_cv(cv_path.read_bytes(), cv_path.name)
            scrubbed = scrub_pii(parsed_doc.markdown)
            if entry["expected_extraction_status"] == "needs_ocr":
                parsed_cv = ParsedCV()
            else:
                parsed_cv = extract_with_heading_fallback(scrubbed)

            candidates.append(
                CandidateForAllocation(
                    candidate_id=meta.candidate_id,
                    metadata=meta,
                    parsed_cv=parsed_cv,
                    vectors=FacetedVectors(
                        skills=_domain_concept_vector(compose_candidate_skills_text(meta, parsed_cv)),
                        academic=_domain_concept_vector(compose_candidate_academic_text(meta, parsed_cv)),
                        practical=_domain_concept_vector(compose_candidate_practical_text(meta, parsed_cv)),
                    ),
                )
            )

        eligibility = evaluate_eligibility(candidates, positions)
        scoring = score_pairs(candidates, positions)
        graph = prune_sparse_graph(
            scoring,
            eligibility.eligibility_matrix,
            min_match_threshold=0.45,
            top_k_per_candidate=12,
        )
        request = AllocationSolveRequest(
            candidates=candidates,
            positions=positions,
            min_match_threshold=0.45,
            top_k_per_candidate=12,
        )
        response = solve_allocations(request)

        # Verify exact eligibility + expected ranking + unassigned reasons on all 24 fixtures
        unassigned_by_id = {u.candidate_id: u for u in response.unassigned_candidates}
        for c_idx, entry in enumerate(dataset["candidates"]):
            cid = entry["metadata"]["candidate_id"]
            actual_eligible = [
                positions[p_idx].position_id
                for p_idx in range(len(positions))
                if bool(eligibility.eligibility_matrix[c_idx, p_idx])
            ]
            assert actual_eligible == entry["expected_eligible_position_ids"], (
                f"{cid}: expected eligible {entry['expected_eligible_position_ids']}, got {actual_eligible}"
            )

            ranked_eligible = sorted(
                (
                    (float(scoring.total_scores[c_idx, p_idx]), positions[p_idx].position_id)
                    for p_idx in range(len(positions))
                    if bool(eligibility.eligibility_matrix[c_idx, p_idx])
                ),
                key=lambda item: (-item[0], item[1]),
            )
            if entry["expected_top1_position_ids"]:
                assert ranked_eligible
                assert ranked_eligible[0][1] in entry["expected_top1_position_ids"]
                assert ranked_eligible[0][0] >= 0.45
                top3_ids = {pid for _, pid in ranked_eligible[:3]}
                assert top3_ids & set(entry["expected_top3_position_ids"])
            elif entry["expected_unassigned_reason"] == "below_threshold":
                assert ranked_eligible
                assert all(score < 0.45 for score, _ in ranked_eligible)
                assert unassigned_by_id[cid].reason == "below_threshold"
            elif entry["expected_unassigned_reason"] == "all_ineligible":
                assert not ranked_eligible
                assert unassigned_by_id[cid].reason == "all_ineligible"

        # Verify every solver invariant holds on the 24-candidate golden cohort
        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )


# ── Part 2: Seeded Randomized Cohorts & Boundary Stress Invariants ─────────


_CITY_POOL = [
    "Damascus",
    "دمشق",
    "Aleppo",
    "حلب",
    "Latakia",
    "اللاذقية",
    "اللاذقيه",
    "Hama",
    "حماة",
    "حماه",
    "Homs",
    "Tartus",
    None,
]
_MAJOR_POOL = [
    "Computer Science",
    "Software Engineering",
    "Telecommunications Engineering",
    "هندسة معلوماتية",
    "هندسه معلوماتيه",
    "Information Technology",
    "Civil Engineering",
    "",
]
_FIELD_POOL = [
    "Computer Science",
    "Telecommunications Engineering",
    "Information Technology",
    "",
]
_SKILL_POOL = [
    "Python",
    "SQL",
    "PostgreSQL",
    "Docker",
    "Kubernetes",
    "Linux",
    "Java",
    "JavaScript",
    "C",
    "C++",
    "R",
    "ASP.NET",
    "React",
    "LTE",
]


def _random_unit_vector(rng: random.Random, dim: int, *, allow_zero: bool = False) -> list[float]:
    if allow_zero and rng.random() < 0.15:
        return [0.0] * dim
    raw = np.array([rng.gauss(0.0, 1.0) for _ in range(dim)], dtype=np.float64)
    norm = float(np.linalg.norm(raw))
    if norm < 1e-9:
        raw[0] = 1.0
        norm = 1.0
    return (raw / norm).tolist()


def _random_weights(rng: random.Random) -> ScoringWeights:
    mode = rng.random()
    if mode < 0.25:
        return ScoringWeights()
    if mode < 0.40:
        # Extreme single-facet or lexical-only weights
        choice = rng.randint(0, 4)
        vals = [0.0] * 5
        vals[choice] = 1.0
    else:
        raw = [rng.random() + 0.05 for _ in range(5)]
        total = sum(raw)
        vals = [v / total for v in raw]
        # Adjust final element so exact sum matches 1.0 within 1e-6
        vals[-1] = max(0.0, 1.0 - sum(vals[:-1]))
    return ScoringWeights(
        skills_semantic=vals[0],
        academic_semantic=vals[1],
        practical_semantic=vals[2],
        required_skills_lexical=vals[3],
        preferred_skills_lexical=vals[4],
    )


def _generate_random_cohort(seed: int) -> AllocationSolveRequest:
    rng = random.Random(seed)
    n_candidates = rng.randint(1, 25)
    n_positions = rng.randint(1, 8)
    dim = rng.choice([4, 8, 12])

    # Shared template vector to intentionally produce occasional exact ties
    tie_vec = _random_unit_vector(rng, dim)

    candidates: list[CandidateForAllocation] = []
    for i in range(n_candidates):
        cid = f"rand_cand_{i:02d}"
        use_tie = i > 0 and rng.random() < 0.12
        meta_skills = rng.sample(_SKILL_POOL, k=rng.randint(0, 5))
        cv_skills = rng.sample(_SKILL_POOL, k=rng.randint(0, 5))
        major = rng.choice(_MAJOR_POOL)
        field = rng.choice(_FIELD_POOL)
        gpa = None if rng.random() < 0.2 else round(rng.uniform(55.0, 98.0), 2)
        year = None if rng.random() < 0.2 else rng.randint(1, 5)
        full_time = rng.random() >= 0.25

        vectors = FacetedVectors(
            skills=list(tie_vec) if use_tie else _random_unit_vector(rng, dim, allow_zero=True),
            academic=list(tie_vec) if use_tie else _random_unit_vector(rng, dim, allow_zero=True),
            practical=list(tie_vec) if use_tie else _random_unit_vector(rng, dim, allow_zero=True),
        )
        candidates.append(
            CandidateForAllocation(
                candidate_id=cid,
                metadata=CandidateMetadata(
                    candidate_id=cid,
                    city=rng.choice(_CITY_POOL),
                    gpa=gpa,
                    year_of_study=year,
                    full_time_commitment=full_time,
                    program="" if rng.random() < 0.3 else "BSc",
                    field=field,
                    major=major,
                    technical_skills=meta_skills,
                    additional_info="" if rng.random() < 0.5 else "Built Python and SQL tools.",
                ),
                parsed_cv=ParsedCV(
                    skills=cv_skills,
                    experience_summary="" if rng.random() < 0.3 else "Worked with Docker and Linux.",
                    education_summary="" if rng.random() < 0.3 else "BSc Computing",
                    projects_summary="" if rng.random() < 0.4 else "Matching system project",
                    certifications=[] if rng.random() < 0.6 else ["AWS"],
                    languages=["Arabic", "English"],
                    cv_completeness_score=round(rng.uniform(0.1, 1.0), 2),
                ),
                vectors=vectors,
            )
        )

    positions: list[PositionForAllocation] = []
    for j in range(n_positions):
        pid = f"rand_pos_{j:02d}"
        max_seats = rng.randint(1, 5)
        min_seats = rng.randint(0, max_seats)
        allowed_cities = (
            []
            if rng.random() < 0.45
            else [c for c in rng.sample([c for c in _CITY_POOL if c], k=rng.randint(1, 4))]
        )
        min_gpa = None if rng.random() < 0.45 else round(rng.uniform(60.0, 88.0), 1)
        min_year = None if rng.random() < 0.45 else rng.randint(1, 5)
        req_ft = rng.random() < 0.4
        req_majors = (
            []
            if rng.random() < 0.5
            else [m for m in rng.sample([m for m in _MAJOR_POOL if m], k=rng.randint(1, 3))]
        )
        must_kw = [] if rng.random() < 0.55 else rng.sample(_SKILL_POOL, k=rng.randint(1, 2))

        positions.append(
            PositionForAllocation(
                position_id=pid,
                title=f"Syriatel Track {j}",
                required_skills=rng.sample(_SKILL_POOL, k=rng.randint(0, 4)),
                preferred_skills=rng.sample(_SKILL_POOL, k=rng.randint(0, 3)),
                responsibilities="Develop and maintain production systems.",
                min_seats=min_seats,
                max_seats=max_seats,
                constraints=PositionConstraints(
                    allowed_cities=allowed_cities,
                    min_gpa=min_gpa,
                    min_year_of_study=min_year,
                    requires_full_time_commitment=req_ft,
                    required_majors=req_majors,
                    must_have_keywords=must_kw,
                ),
                vectors=FacetedVectors(
                    skills=_random_unit_vector(rng, dim, allow_zero=True),
                    academic=_random_unit_vector(rng, dim, allow_zero=True),
                    practical=_random_unit_vector(rng, dim, allow_zero=True),
                ),
            )
        )

    # Generate valid locked_overrides respecting per-position max_seats
    locked_overrides: list[LockedOverride] = []
    if rng.random() < 0.55:
        lock_counts = {p.position_id: 0 for p in positions}
        cand_sample = rng.sample(candidates, k=rng.randint(1, min(4, n_candidates)))
        for cand in cand_sample:
            available_positions = [
                p for p in positions if lock_counts[p.position_id] < p.max_seats
            ]
            if not available_positions:
                break
            chosen_pos = rng.choice(available_positions)
            locked_overrides.append(
                LockedOverride(
                    candidate_id=cand.candidate_id,
                    position_id=chosen_pos.position_id,
                )
            )
            lock_counts[chosen_pos.position_id] += 1
        # Occasionally append an identical duplicate override to verify idempotency
        if locked_overrides and rng.random() < 0.3:
            locked_overrides.append(locked_overrides[0])

    return AllocationSolveRequest(
        candidates=candidates,
        positions=positions,
        locked_overrides=locked_overrides,
        weights=_random_weights(rng),
        min_match_threshold=rng.choice([0.0, 0.25, 0.45, 0.65, 0.90]),
        top_k_per_candidate=rng.choice([1, 2, 4, 12]),
    )


class TestRandomizedPipelineInvariants:
    @pytest.mark.parametrize("seed", range(40))
    def test_seeded_random_cohort_preserves_all_phase7_invariants(self, seed: int) -> None:
        request = _generate_random_cohort(seed)
        eligibility = evaluate_eligibility(request.candidates, request.positions)
        scoring = score_pairs(
            request.candidates, request.positions, weights=request.weights
        )
        graph = prune_sparse_graph(
            scoring,
            eligibility.eligibility_matrix,
            min_match_threshold=request.min_match_threshold,
            top_k_per_candidate=request.top_k_per_candidate,
            locked_overrides=request.locked_overrides,
        )
        response = solve_allocations(request)

        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )


class TestEdgeCaseInvariants:
    def test_zero_eligible_pairs_never_infeasible_and_reports_exact_deficits(self) -> None:
        candidates = [
            CandidateForAllocation(
                candidate_id=f"c{i}",
                metadata=CandidateMetadata(
                    candidate_id=f"c{i}",
                    city="Tartus",
                    gpa=60.0,
                    year_of_study=1,
                    full_time_commitment=False,
                    major="History",
                ),
                parsed_cv=ParsedCV(cv_completeness_score=0.8),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            )
            for i in range(10)
        ]
        positions = [
            PositionForAllocation(
                position_id=f"p{j}",
                title=f"Pos {j}",
                min_seats=j + 1,
                max_seats=j + 2,
                constraints=PositionConstraints(
                    allowed_cities=["Damascus"],
                    min_gpa=80.0,
                    min_year_of_study=4,
                    requires_full_time_commitment=True,
                    required_majors=["Computer Science"],
                    must_have_keywords=["Python"],
                ),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            )
            for j in range(4)
        ]
        request = AllocationSolveRequest(candidates=candidates, positions=positions)
        eligibility = evaluate_eligibility(candidates, positions)
        scoring = score_pairs(candidates, positions)
        graph = prune_sparse_graph(scoring, eligibility.eligibility_matrix)
        response = solve_allocations(request)

        assert response.solver_status == "OPTIMAL"
        assert response.assignments == []
        assert all(u.reason == "all_ineligible" for u in response.unassigned_candidates)
        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )

    def test_all_below_threshold_never_infeasible(self) -> None:
        candidates = [
            CandidateForAllocation(
                candidate_id=f"c{i}",
                metadata=CandidateMetadata(candidate_id=f"c{i}", city="Damascus", gpa=90.0),
                parsed_cv=ParsedCV(cv_completeness_score=0.9),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            )
            for i in range(6)
        ]
        positions = [
            PositionForAllocation(
                position_id=f"p{j}",
                title=f"Track {j}",
                min_seats=2,
                max_seats=3,
                vectors=FacetedVectors(
                    skills=[0.0, 1.0, 0.0, 0.0],
                    academic=[0.0, 1.0, 0.0, 0.0],
                    practical=[0.0, 1.0, 0.0, 0.0],
                ),
            )
            for j in range(3)
        ]
        request = AllocationSolveRequest(
            candidates=candidates, positions=positions, min_match_threshold=0.45
        )
        eligibility = evaluate_eligibility(candidates, positions)
        scoring = score_pairs(candidates, positions)
        graph = prune_sparse_graph(
            scoring, eligibility.eligibility_matrix, min_match_threshold=0.45
        )
        response = solve_allocations(request)

        assert response.solver_status == "OPTIMAL"
        assert response.assignments == []
        assert all(u.reason == "below_threshold" for u in response.unassigned_candidates)
        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )

    def test_locked_override_outside_topk_and_bypassing_constraints_still_optimal(self) -> None:
        # 1 position with max_seats=1, min_seats=1, strict constraints; 3 candidates:
        # c0 and c1 eligible with high score; c2 ineligible & orthogonal vector (score=0.0)
        # yet locked to p0 + 4 extra dummy positions so top_k=1 drops p0 for c2.
        positions = [
            PositionForAllocation(
                position_id="p0",
                title="Target",
                min_seats=1,
                max_seats=1,
                constraints=PositionConstraints(min_gpa=90.0),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            ),
            *[
                PositionForAllocation(
                    position_id=f"p{k}",
                    title=f"Other {k}",
                    min_seats=0,
                    max_seats=1,
                    vectors=FacetedVectors(
                        skills=[0.0, 1.0, 0.0, 0.0],
                        academic=[0.0, 1.0, 0.0, 0.0],
                        practical=[0.0, 1.0, 0.0, 0.0],
                    ),
                )
                for k in range(1, 5)
            ],
        ]
        candidates = [
            CandidateForAllocation(
                candidate_id="c0",
                metadata=CandidateMetadata(candidate_id="c0", gpa=95.0),
                parsed_cv=ParsedCV(cv_completeness_score=0.9),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            ),
            CandidateForAllocation(
                candidate_id="c1",
                metadata=CandidateMetadata(candidate_id="c1", gpa=92.0),
                parsed_cv=ParsedCV(cv_completeness_score=0.9),
                vectors=FacetedVectors(
                    skills=[0.9, 0.43588989, 0.0, 0.0],
                    academic=[0.9, 0.43588989, 0.0, 0.0],
                    practical=[0.9, 0.43588989, 0.0, 0.0],
                ),
            ),
            CandidateForAllocation(
                candidate_id="c2_locked",
                metadata=CandidateMetadata(candidate_id="c2_locked", gpa=65.0),
                parsed_cv=ParsedCV(cv_completeness_score=0.9),
                vectors=FacetedVectors(
                    skills=[0.0, 1.0, 0.0, 0.0],
                    academic=[0.0, 1.0, 0.0, 0.0],
                    practical=[0.0, 1.0, 0.0, 0.0],
                ),
            ),
        ]
        request = AllocationSolveRequest(
            candidates=candidates,
            positions=positions,
            locked_overrides=[LockedOverride(candidate_id="c2_locked", position_id="p0")],
            top_k_per_candidate=1,
            min_match_threshold=0.45,
        )
        eligibility = evaluate_eligibility(candidates, positions)
        scoring = score_pairs(candidates, positions)
        graph = prune_sparse_graph(
            scoring,
            eligibility.eligibility_matrix,
            min_match_threshold=request.min_match_threshold,
            top_k_per_candidate=request.top_k_per_candidate,
            locked_overrides=request.locked_overrides,
        )
        response = solve_allocations(request)

        assert response.solver_status == "OPTIMAL"
        by_cid = {a.candidate_id: a for a in response.assignments}
        assert by_cid["c2_locked"].position_id == "p0"
        assert by_cid["c2_locked"].is_locked is True
        assert by_cid["c2_locked"].needs_review is True
        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )

    def test_exact_ties_with_tight_capacity_deterministic_and_bounded(self) -> None:
        candidates = [
            CandidateForAllocation(
                candidate_id=f"tie_{i:02d}",
                metadata=CandidateMetadata(candidate_id=f"tie_{i:02d}", city="Damascus", gpa=85.0),
                parsed_cv=ParsedCV(skills=["Python"], cv_completeness_score=0.8),
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            )
            for i in range(15)
        ]
        positions = [
            PositionForAllocation(
                position_id="p_tight",
                title="Tight Position",
                required_skills=["Python"],
                min_seats=2,
                max_seats=2,
                vectors=FacetedVectors(
                    skills=[1.0, 0.0, 0.0, 0.0],
                    academic=[1.0, 0.0, 0.0, 0.0],
                    practical=[1.0, 0.0, 0.0, 0.0],
                ),
            )
        ]
        request = AllocationSolveRequest(candidates=candidates, positions=positions)
        eligibility = evaluate_eligibility(candidates, positions)
        scoring = score_pairs(candidates, positions)
        graph = prune_sparse_graph(scoring, eligibility.eligibility_matrix)
        response = solve_allocations(request)

        assert len(response.assignments) == 2
        assert len(response.unassigned_candidates) == 13
        assert all(u.reason == "capacity_full" for u in response.unassigned_candidates)
        _assert_all_pipeline_and_solver_invariants(
            request, response, eligibility, scoring, graph
        )
