from __future__ import annotations

import math

from ortools.sat.python import cp_model
import pytest

from app.core.config import settings
from app.schemas.allocation import (
    AllocationSolveRequest,
    LockedOverride,
    ScoringWeights,
)
from app.schemas.candidate import CandidateForAllocation, CandidateMetadata, ParsedCV
from app.schemas.position import FacetedVectors, PositionConstraints, PositionForAllocation
from app.services.scorer import SCORE_SCALE_FACTOR
from app.services.solver import (
    DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD,
    DEFAULT_NEAR_THRESHOLD_MARGIN,
    DEFAULT_NEAR_TIE_GAP,
    DEFAULT_SOLVER_MAX_TIME_SECONDS,
    DEFAULT_UNFILLED_PENALTY,
    solve_allocations,
)


def _vec(
    skills: list[float],
    academic: list[float] | None = None,
    practical: list[float] | None = None,
) -> FacetedVectors:
    zeros = [0.0] * len(skills)
    return FacetedVectors(
        skills=list(skills),
        academic=list(zeros) if academic is None else list(academic),
        practical=list(zeros) if practical is None else list(practical),
    )


def _candidate(
    candidate_id: str,
    *,
    skills_vec: list[float],
    city: str | None = "Damascus",
    gpa: float | None = 85.0,
    year_of_study: int | None = 4,
    full_time_commitment: bool = True,
    major: str = "Computer Science",
    technical_skills: list[str] | None = None,
    cv_completeness_score: float = 0.85,
) -> CandidateForAllocation:
    return CandidateForAllocation(
        candidate_id=candidate_id,
        metadata=CandidateMetadata(
            candidate_id=candidate_id,
            city=city,
            gpa=gpa,
            year_of_study=year_of_study,
            full_time_commitment=full_time_commitment,
            major=major,
            technical_skills=[] if technical_skills is None else technical_skills,
        ),
        parsed_cv=ParsedCV(
            skills=[] if technical_skills is None else technical_skills,
            cv_completeness_score=cv_completeness_score,
        ),
        vectors=_vec(skills_vec),
    )


def _position(
    position_id: str,
    *,
    skills_vec: list[float],
    title: str = "Software Engineering Intern",
    min_seats: int = 0,
    max_seats: int = 1,
    **constraint_overrides,
) -> PositionForAllocation:
    return PositionForAllocation(
        position_id=position_id,
        title=title,
        min_seats=min_seats,
        max_seats=max_seats,
        constraints=PositionConstraints(**constraint_overrides),
        vectors=_vec(skills_vec),
    )


def _pair_with_score(score: float, dim: int = 4, primary_axis: int = 0, residual_axis: int = 3) -> list[float]:
    """Build a unit vector with cosine similarity == ``score`` against basis vector e_{primary_axis}."""
    vec = [0.0] * dim
    vec[primary_axis] = score
    vec[residual_axis] = math.sqrt(max(0.0, 1.0 - score * score))
    return vec


def _basis(dim: int, axis: int) -> list[float]:
    vec = [0.0] * dim
    vec[axis] = 1.0
    return vec


class TestCapacityAndDeterminism:
    def test_no_double_assignment_and_max_seats_respected(self):
        # 4 candidates competing for 2 positions with max_seats 1 and 2 (total 3 seats).
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=0, max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), min_seats=0, max_seats=2)

        c1 = _candidate("c1", skills_vec=[0.9, 0.2, 0.0, math.sqrt(1 - 0.85)])
        c2 = _candidate("c2", skills_vec=[0.8, 0.5, 0.0, math.sqrt(1 - 0.89)])
        c3 = _candidate("c3", skills_vec=[0.1, 0.85, 0.0, math.sqrt(1 - 0.7325)])
        c4 = _candidate("c4", skills_vec=[0.7, 0.6, 0.0, math.sqrt(1 - 0.85)])

        request = AllocationSolveRequest(candidates=[c1, c2, c3, c4], positions=[p1, p2])
        res1 = solve_allocations(request)
        res2 = solve_allocations(request)

        assert res1 == res2
        assert res1.solver_status == "OPTIMAL"
        assert res1.model_version == settings.EMBEDDING_MODEL

        assigned_ids = [a.candidate_id for a in res1.assignments]
        unassigned_ids = [u.candidate_id for u in res1.unassigned_candidates]
        assert len(assigned_ids) == len(set(assigned_ids)) == 3
        assert len(unassigned_ids) == 1
        assert set(assigned_ids) | set(unassigned_ids) == {"c1", "c2", "c3", "c4"}

        counts = {"p1": 0, "p2": 0}
        for a in res1.assignments:
            counts[a.position_id] += 1
        assert counts["p1"] <= p1.max_seats
        assert counts["p2"] <= p2.max_seats

    def test_custom_model_version_and_assigned_alternatives_exclude_assigned_pos(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)
        p3 = _position("p3", skills_vec=_basis(4, 2), max_seats=1)
        # Scores against p1=0.80, p2=0.55, p3=0.20 (below threshold, not eligible? wait: all eligible, p3 still in eligible alternatives!)
        c1 = _candidate("c1", skills_vec=[0.80, 0.55, 0.20, math.sqrt(1 - (0.64 + 0.3025 + 0.04))])

        res = solve_allocations(
            AllocationSolveRequest(candidates=[c1], positions=[p1, p2, p3]),
            model_version="custom-bge-m3-v2",
        )
        assert res.solver_status == "OPTIMAL"
        assert res.model_version == "custom-bge-m3-v2"
        assert len(res.assignments) == 1
        a = res.assignments[0]
        assert a.position_id == "p1"
        assert [alt.position_id for alt in a.alternatives] == ["p2", "p3"]


class TestSoftMinSeatsAndPenalty:
    def test_insufficient_qualified_candidates_never_infeasible_and_reports_exact_deficit(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=3, max_seats=4)
        p2 = _position("p2", skills_vec=_basis(4, 1), min_seats=2, max_seats=2, min_gpa=95.0)
        p3 = _position("p3", skills_vec=_basis(4, 2), min_seats=0, max_seats=2)

        c1 = _candidate("c1", skills_vec=_pair_with_score(0.85, primary_axis=0), gpa=85.0)
        c2 = _candidate("c2", skills_vec=_pair_with_score(0.30, primary_axis=0), gpa=85.0)  # below threshold

        res = solve_allocations(
            AllocationSolveRequest(candidates=[c1, c2], positions=[p1, p2, p3])
        )
        assert res.solver_status == "OPTIMAL"
        assert len(res.assignments) == 1
        assert res.assignments[0].candidate_id == "c1"
        assert res.assignments[0].position_id == "p1"

        unfilled_by_id = {u.position_id: u for u in res.unfilled_positions}
        assert set(unfilled_by_id.keys()) == {"p1", "p2"}  # p3 has min_seats=0 so omitted
        assert unfilled_by_id["p1"].assigned_count == 1
        assert unfilled_by_id["p1"].deficit == 2
        assert unfilled_by_id["p2"].assigned_count == 0
        assert unfilled_by_id["p2"].deficit == 2

    def test_heavy_unfilled_penalty_prioritizes_min_seats_over_higher_optional_score(self):
        p_mandatory = _position("p_mandatory", skills_vec=_basis(4, 0), min_seats=1, max_seats=1)
        p_optional = _position("p_optional", skills_vec=_basis(4, 1), min_seats=0, max_seats=1)

        # c1 fits p_optional much better (0.85) than p_mandatory (0.52), both above 0.45 threshold.
        c1 = _candidate(
            "c1",
            skills_vec=[0.52, 0.85, 0.0, math.sqrt(1 - (0.52**2 + 0.85**2))],
        )
        request = AllocationSolveRequest(candidates=[c1], positions=[p_mandatory, p_optional])

        res_default = solve_allocations(request)
        assert res_default.solver_status == "OPTIMAL"
        assert res_default.assignments[0].position_id == "p_mandatory"
        assert res_default.unfilled_positions == []

        # With a smaller penalty (1_000 < score gain 8_500 - 5_200 = 3_300), optional wins.
        res_low_penalty = solve_allocations(request, unfilled_penalty=1_000)
        assert res_low_penalty.solver_status == "OPTIMAL"
        assert res_low_penalty.assignments[0].position_id == "p_optional"
        assert len(res_low_penalty.unfilled_positions) == 1
        assert res_low_penalty.unfilled_positions[0].position_id == "p_mandatory"
        assert res_low_penalty.unfilled_positions[0].deficit == 1

    def test_dynamic_unfilled_penalty_beats_long_augmenting_chain_over_fixed_50k(self):
        # 7 mandatory positions (min_seats=1, max_seats=1) and 7 all-eligible candidates.
        # c0..c5 strongly prefer p0..p5 (0.96 -> 9_600) over p1..p6 (0.06 -> 600), while
        # c6 only qualifies above threshold for p0 (0.06 -> 600).
        # Filling p6 requires 6 cascading reassignments (drop 6 * 9_000 = 54_000; net drop
        # 57_600 - 4_200 = 53_400 > 50_000), which exceeds fixed DEFAULT_UNFILLED_PENALTY.
        dim = 8
        positions = [
            _position(f"p{i}", skills_vec=_basis(dim, i), min_seats=1, max_seats=1)
            for i in range(7)
        ]
        candidates: list[CandidateForAllocation] = []
        for i in range(6):
            vec = [0.0] * dim
            vec[i] = 0.96
            vec[i + 1] = 0.06
            vec[7] = math.sqrt(1.0 - (0.96**2 + 0.06**2))
            candidates.append(_candidate(f"c{i}", skills_vec=vec))

        vec_c6 = [0.0] * dim
        vec_c6[0] = 0.06
        vec_c6[7] = math.sqrt(1.0 - 0.06**2)
        candidates.append(_candidate("c6", skills_vec=vec_c6))

        request = AllocationSolveRequest(
            candidates=candidates,
            positions=positions,
            min_match_threshold=0.05,
        )

        # Fixed 50_000 penalty sacrifices p6 (objective 57_600 - 50_000 = 7_600 > 4_200).
        res_fixed = solve_allocations(request, unfilled_penalty=DEFAULT_UNFILLED_PENALTY)
        assert res_fixed.solver_status == "OPTIMAL"
        assert len(res_fixed.unfilled_positions) == 1
        assert res_fixed.unfilled_positions[0].position_id == "p6"
        assert res_fixed.unfilled_positions[0].deficit == 1

        # Dynamic penalty (max(50_000, 7 * 10_000 + 1) = 70_001) fills all mandatory seats.
        res_dynamic = solve_allocations(request, unfilled_penalty=None)
        assert res_dynamic.solver_status == "OPTIMAL"
        assert res_dynamic.unfilled_positions == []
        assert res_dynamic.unassigned_candidates == []
        assert {a.candidate_id: a.position_id for a in res_dynamic.assignments} == {
            "c6": "p0",
            "c0": "p1",
            "c1": "p2",
            "c2": "p3",
            "c3": "p4",
            "c4": "p5",
            "c5": "p6",
        }
        assert solve_allocations(request) == res_dynamic


class TestGlobalVsGreedyAndEligibility:
    def test_global_optimization_beats_greedy_assignment(self):
        # Greedy takes c1 -> p1 (0.90) and leaves c2 unassigned because c2 is ineligible for p2.
        # Global assigns c1 -> p2 (0.75) and c2 -> p1 (0.80), total 1.55 > 0.90, even with min_seats=0.
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=0, max_seats=1)
        p2 = _position(
            "p2",
            skills_vec=_basis(4, 1),
            min_seats=0,
            max_seats=1,
            allowed_cities=["Damascus"],
        )

        # c1 scores 0.80 on p1? Let's make c1 score 0.90 on p1 and 0.43 on p2? No, 0.90^2 + 0.43^2 = 0.9949!
        # Wait: let's use 0.75 on p1 and 0.65 on p2? Wait: we want c1 > c2 on p1 so greedy picks c1->p1!
        # Put c1: p1=0.85, p2=0.52 (0.85^2 + 0.52^2 = 0.7225 + 0.2704 = 0.9929 <= 1!)
        # Put c2: p1=0.80 (ineligible for p2 because Aleppo).
        # Greedy: c1 -> p1 (0.85), c2 unassigned => total 0.85.
        # Global: c1 -> p2 (0.52), c2 -> p1 (0.80) => total 1.32 > 0.85!
        c1 = _candidate(
            "c1",
            city="Damascus",
            skills_vec=[0.85, 0.52, 0.0, math.sqrt(1 - (0.85**2 + 0.52**2))],
        )
        c2 = _candidate(
            "c2",
            city="Aleppo",
            skills_vec=_pair_with_score(0.80, primary_axis=0),
        )

        res = solve_allocations(AllocationSolveRequest(candidates=[c1, c2], positions=[p1, p2]))
        assert res.solver_status == "OPTIMAL"
        assigned = {a.candidate_id: a.position_id for a in res.assignments}
        assert assigned == {"c1": "p2", "c2": "p1"}

    def test_hard_eligibility_never_leaks_without_lock(self):
        # c1 has 1.0 similarity with p1, but GPA 70 < min_gpa 80.
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=1, max_seats=1, min_gpa=80.0)
        p2 = _position("p2", skills_vec=_basis(4, 1), min_seats=0, max_seats=1)

        c1 = _candidate(
            "c1",
            gpa=70.0,
            skills_vec=[0.85, 0.50, 0.0, math.sqrt(1 - (0.85**2 + 0.50**2))],
        )
        res = solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1, p2]))
        assert res.solver_status == "OPTIMAL"
        assert len(res.assignments) == 1
        assert res.assignments[0].position_id == "p2"
        assert res.unfilled_positions[0].position_id == "p1"
        assert res.unfilled_positions[0].deficit == 1


class TestLockedOverrides:
    def test_locked_override_honored_and_rebalances_others(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)

        # Without lock: c1->p1 (0.85), c2->p2 (0.80) => total 1.65 > c1->p2 (0.50) + c2->p1 (0.55) = 1.05.
        c1 = _candidate("c1", skills_vec=[0.85, 0.50, 0.0, math.sqrt(1 - (0.85**2 + 0.50**2))])
        c2 = _candidate("c2", skills_vec=[0.55, 0.80, 0.0, math.sqrt(1 - (0.55**2 + 0.80**2))])

        base = solve_allocations(AllocationSolveRequest(candidates=[c1, c2], positions=[p1, p2]))
        assert {a.candidate_id: a.position_id for a in base.assignments} == {"c1": "p1", "c2": "p2"}

        # Lock c1 -> p2; c2 must rebalance into p1!
        locked = solve_allocations(
            AllocationSolveRequest(
                candidates=[c1, c2],
                positions=[p1, p2],
                locked_overrides=[
                    LockedOverride(candidate_id="c1", position_id="p2"),
                    LockedOverride(candidate_id="c1", position_id="p2"),  # identical duplicate allowed
                ],
            )
        )
        assert locked.solver_status == "OPTIMAL"
        by_cand = {a.candidate_id: a for a in locked.assignments}
        assert by_cand["c1"].position_id == "p2"
        assert by_cand["c1"].is_locked is True
        assert by_cand["c2"].position_id == "p1"
        assert by_cand["c2"].is_locked is False

    def test_locked_override_supports_ineligible_and_below_threshold_and_outside_topk(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1, min_gpa=95.0)
        p3 = _position("p3", skills_vec=_basis(4, 2), max_seats=1)

        # c1 scores: p1=0.90 (top-1), p2=0.30 (ineligible & below threshold), p3=0.70 (outside top_k=1)
        # Wait: test c1 locked to p2 (ineligible + below threshold), and c2 locked to p3 (outside top_k=1).
        c1 = _candidate(
            "c1",
            gpa=75.0,
            skills_vec=[0.90, 0.30, 0.0, math.sqrt(1 - (0.90**2 + 0.30**2))],
        )
        c2 = _candidate(
            "c2",
            gpa=90.0,
            skills_vec=[0.80, 0.0, 0.55, math.sqrt(1 - (0.80**2 + 0.55**2))],
        )

        res = solve_allocations(
            AllocationSolveRequest(
                candidates=[c1, c2],
                positions=[p1, p2, p3],
                top_k_per_candidate=1,
                locked_overrides=[
                    LockedOverride(candidate_id="c1", position_id="p2"),
                    LockedOverride(candidate_id="c2", position_id="p3"),
                ],
            )
        )
        assert res.solver_status == "OPTIMAL"
        by_cand = {a.candidate_id: a for a in res.assignments}

        assert by_cand["c1"].position_id == "p2"
        assert by_cand["c1"].is_locked is True
        assert by_cand["c1"].needs_review is True
        assert any("eligibility" in r.lower() for r in by_cand["c1"].review_reasons)
        assert any("below minimum threshold" in r.lower() for r in by_cand["c1"].review_reasons)
        assert [alt.position_id for alt in by_cand["c1"].alternatives] == ["p1", "p3"]

        assert by_cand["c2"].position_id == "p3"
        assert by_cand["c2"].is_locked is True
        assert [alt.position_id for alt in by_cand["c2"].alternatives] == ["p1"]

    def test_over_capacity_locks_return_infeasible_cleanly(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=1, max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), min_seats=0, max_seats=1, min_gpa=95.0)

        c1 = _candidate("c1", gpa=80.0, skills_vec=_pair_with_score(0.80, primary_axis=0))
        c2 = _candidate("c2", gpa=80.0, skills_vec=_pair_with_score(0.75, primary_axis=0))
        c3 = _candidate("c3", gpa=80.0, skills_vec=_pair_with_score(0.30, primary_axis=0))

        res = solve_allocations(
            AllocationSolveRequest(
                candidates=[c1, c2, c3],
                positions=[p1, p2],
                locked_overrides=[
                    LockedOverride(candidate_id="c1", position_id="p1"),
                    LockedOverride(candidate_id="c2", position_id="p1"),
                ],
            )
        )
        assert res.solver_status == "INFEASIBLE"
        assert res.assignments == []
        assert len(res.unfilled_positions) == 1
        assert res.unfilled_positions[0].position_id == "p1"
        assert res.unfilled_positions[0].assigned_count == 0
        assert res.unfilled_positions[0].deficit == 1

        unassigned = {u.candidate_id: u for u in res.unassigned_candidates}
        assert set(unassigned.keys()) == {"c1", "c2", "c3"}
        assert unassigned["c1"].reason == "capacity_full"
        assert [alt.position_id for alt in unassigned["c1"].alternatives] == ["p1"]
        assert "p2" in unassigned["c1"].disqualification_summary
        assert unassigned["c3"].reason == "below_threshold"
        assert [alt.position_id for alt in unassigned["c3"].alternatives] == ["p1"]


class TestSolverStatuses:
    def test_timeout_unknown_returns_unknown_not_infeasible_with_unfilled_and_unassigned(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            cp_model.CpSolver,
            "solve",
            lambda self, model: cp_model.UNKNOWN,
        )

        p1 = _position(
            "p1",
            skills_vec=_basis(4, 0),
            min_seats=1,
            max_seats=1,
            allowed_cities=["Damascus"],
        )
        p2 = _position(
            "p2",
            skills_vec=_basis(4, 1),
            min_seats=0,
            max_seats=1,
            min_gpa=95.0,
        )
        c_qualified = _candidate(
            "c_qualified",
            city="Damascus",
            gpa=85.0,
            skills_vec=_pair_with_score(0.85, primary_axis=0),
        )
        c_below = _candidate(
            "c_below",
            city="Damascus",
            gpa=85.0,
            skills_vec=_pair_with_score(0.30, primary_axis=0),
        )
        c_ineligible = _candidate(
            "c_ineligible",
            city="Aleppo",
            gpa=85.0,
            skills_vec=_pair_with_score(0.90, primary_axis=0),
        )

        res = solve_allocations(
            AllocationSolveRequest(
                candidates=[c_qualified, c_below, c_ineligible],
                positions=[p1, p2],
            )
        )
        assert res.solver_status == "UNKNOWN"
        assert res.solver_status != "INFEASIBLE"
        assert res.assignments == []

        assert len(res.unfilled_positions) == 1
        assert res.unfilled_positions[0].position_id == "p1"
        assert res.unfilled_positions[0].assigned_count == 0
        assert res.unfilled_positions[0].deficit == 1

        unassigned = {u.candidate_id: u for u in res.unassigned_candidates}
        assert set(unassigned.keys()) == {"c_qualified", "c_below", "c_ineligible"}
        assert unassigned["c_qualified"].reason == "capacity_full"
        assert [alt.position_id for alt in unassigned["c_qualified"].alternatives] == ["p1"]
        assert unassigned["c_below"].reason == "below_threshold"
        assert unassigned["c_ineligible"].reason == "all_ineligible"
        assert set(unassigned["c_ineligible"].disqualification_summary.keys()) == {"p1", "p2"}

    def test_model_invalid_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(
            cp_model.CpSolver,
            "solve",
            lambda self, model: cp_model.MODEL_INVALID,
        )

        p1 = _position("p1", skills_vec=_basis(4, 0))
        c1 = _candidate("c1", skills_vec=_pair_with_score(0.85, primary_axis=0))
        with pytest.raises(RuntimeError, match="Unexpected CP-SAT solver status"):
            solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1]))


class TestUnassignedCandidatesAndDiagnostics:
    def test_unassigned_reasons_alternatives_and_disqualification_summary(self):
        p1 = _position(
            "p1",
            skills_vec=_basis(4, 0),
            max_seats=1,
            min_gpa=80.0,
            must_have_keywords=["Python"],
        )
        p2 = _position(
            "p2",
            skills_vec=_basis(4, 1),
            max_seats=1,
            allowed_cities=["Damascus"],
        )

        # c_winner takes p1
        c_winner = _candidate(
            "c_winner",
            city="Damascus",
            gpa=95.0,
            technical_skills=["Python"],
            skills_vec=_pair_with_score(0.95, primary_axis=0),
        )
        # c_cap_full is eligible for p1 (score 0.80), ineligible for p2 (Aleppo), loses p1 to c_winner
        c_cap_full = _candidate(
            "c_cap_full",
            city="Aleppo",
            gpa=88.0,
            technical_skills=["Python"],
            skills_vec=_pair_with_score(0.80, primary_axis=0),
        )
        # c_below is eligible for p1 and p2, but scores < 0.45 on both
        c_below = _candidate(
            "c_below",
            city="Damascus",
            gpa=88.0,
            technical_skills=["Python"],
            skills_vec=[0.30, 0.20, 0.0, math.sqrt(1 - (0.30**2 + 0.20**2))],
        )
        # c_ineligible fails both p1 (GPA & keyword) and p2 (city)
        c_ineligible = _candidate(
            "c_ineligible",
            city="Homs",
            gpa=65.0,
            technical_skills=["Java"],
            skills_vec=_pair_with_score(0.99, primary_axis=0),
        )

        res = solve_allocations(
            AllocationSolveRequest(
                candidates=[c_winner, c_cap_full, c_below, c_ineligible],
                positions=[p1, p2],
            )
        )
        assert res.solver_status == "OPTIMAL"
        assert [a.candidate_id for a in res.assignments] == ["c_winner"]

        unassigned = {u.candidate_id: u for u in res.unassigned_candidates}
        assert set(unassigned.keys()) == {"c_cap_full", "c_below", "c_ineligible"}

        assert unassigned["c_cap_full"].reason == "capacity_full"
        assert [alt.position_id for alt in unassigned["c_cap_full"].alternatives] == ["p1"]
        assert "p2" in unassigned["c_cap_full"].disqualification_summary
        assert "p1" not in unassigned["c_cap_full"].disqualification_summary

        assert unassigned["c_below"].reason == "below_threshold"
        assert [alt.position_id for alt in unassigned["c_below"].alternatives] == ["p1", "p2"]
        assert unassigned["c_below"].disqualification_summary == {}

        assert unassigned["c_ineligible"].reason == "all_ineligible"
        assert unassigned["c_ineligible"].alternatives == []
        assert set(unassigned["c_ineligible"].disqualification_summary.keys()) == {"p1", "p2"}


class TestReviewFlags:
    def test_clean_assignment_has_no_review_flags(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)
        # Score on p1 = 0.85 (> 0.50), p2 = 0.50 (gap 0.35 >= 0.03), completeness = 0.40 (not < 0.40)
        c1 = _candidate(
            "c1",
            cv_completeness_score=DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD,
            skills_vec=[0.85, 0.50, 0.0, math.sqrt(1 - (0.85**2 + 0.50**2))],
        )
        res = solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1, p2]))
        a = res.assignments[0]
        assert a.needs_review is False
        assert a.review_reasons == []

    def test_low_cv_completeness_triggers_review(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        c1 = _candidate(
            "c1",
            cv_completeness_score=0.39,
            skills_vec=_pair_with_score(0.90, primary_axis=0),
        )
        res = solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1]))
        a = res.assignments[0]
        assert a.needs_review is True
        assert len(a.review_reasons) == 1
        assert "completeness" in a.review_reasons[0].lower()

    def test_near_threshold_margin_boundary_and_outside_margin(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        # Exact boundary: 0.45 + 0.05 = 0.50 -> triggers near-threshold review
        c_at_boundary = _candidate(
            "c_at",
            skills_vec=_pair_with_score(0.50, primary_axis=0),
        )
        # Clearly outside margin: 0.51 -> no review
        c_above = _candidate(
            "c_above",
            skills_vec=_pair_with_score(0.51, primary_axis=0),
        )

        res_boundary = solve_allocations(
            AllocationSolveRequest(candidates=[c_at_boundary], positions=[p1])
        )
        assert res_boundary.assignments[0].needs_review is True
        assert any("near minimum threshold" in r.lower() for r in res_boundary.assignments[0].review_reasons)

        res_above = solve_allocations(
            AllocationSolveRequest(candidates=[c_above], positions=[p1])
        )
        assert res_above.assignments[0].needs_review is False
        assert res_above.assignments[0].review_reasons == []

    def test_near_tie_gap_between_top_two_eligible_positions(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)
        p3 = _position("p3", skills_vec=_basis(4, 2), max_seats=1, min_gpa=99.0)  # ineligible

        # Top 2 eligible scores: p1 = 0.70, p2 = 0.68 -> gap = 0.02 < 0.03 -> triggers review
        c_tie = _candidate(
            "c_tie",
            gpa=85.0,
            skills_vec=[0.70, 0.68, 0.20, math.sqrt(1 - (0.70**2 + 0.68**2 + 0.20**2))],
        )
        res_tie = solve_allocations(
            AllocationSolveRequest(candidates=[c_tie], positions=[p1, p2, p3])
        )
        a_tie = res_tie.assignments[0]
        assert a_tie.needs_review is True
        assert any("narrow score gap" in r.lower() for r in a_tie.review_reasons)

        # If p2 is ineligible (not in top_2_eligible), near-tie against p2 must NOT fire even if raw score was 0.69
        p2_inelig = _position("p2", skills_vec=_basis(4, 1), max_seats=1, min_gpa=99.0)
        res_no_tie = solve_allocations(
            AllocationSolveRequest(candidates=[c_tie], positions=[p1, p2_inelig, p3])
        )
        assert res_no_tie.assignments[0].needs_review is False

        # Even if c_tie is forced globally to #2 (p2) because c_strong takes #1 (p1), Rule 4 still flags the narrow gap
        c_strong = _candidate("c_strong", skills_vec=_pair_with_score(0.95, primary_axis=0))
        res_assigned_second = solve_allocations(
            AllocationSolveRequest(candidates=[c_strong, c_tie], positions=[p1, p2])
        )
        by_cand = {a.candidate_id: a for a in res_assigned_second.assignments}
        assert by_cand["c_tie"].position_id == "p2"
        assert by_cand["c_tie"].needs_review is True
        assert any("narrow score gap" in r.lower() for r in by_cand["c_tie"].review_reasons)

    def test_zero_thresholds_and_margins_disable_optional_flags(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)
        # Exact boundary edge.score == min_match_threshold (0.45 == 0.45) with cv_completeness=0.0
        # and zero score gap between p1 and p2 must not flag when thresholds/margins are 0.0.
        c1 = _candidate(
            "c1",
            cv_completeness_score=0.0,
            skills_vec=[0.45, 0.45, 0.0, math.sqrt(1 - (0.45**2 + 0.45**2))],
        )
        res = solve_allocations(
            AllocationSolveRequest(candidates=[c1], positions=[p1, p2]),
            low_cv_completeness_threshold=0.0,
            near_threshold_margin=0.0,
            near_tie_gap=0.0,
        )
        assert res.assignments[0].score == 0.45
        assert res.assignments[0].needs_review is False
        assert res.assignments[0].review_reasons == []

        # Locked override with score < min_match_threshold must still flag when near_threshold_margin=0.0.
        c_locked_low = _candidate(
            "c_locked_low",
            cv_completeness_score=0.0,
            skills_vec=_pair_with_score(0.40, primary_axis=0),
        )
        res_locked = solve_allocations(
            AllocationSolveRequest(
                candidates=[c_locked_low],
                positions=[p1, p2],
                locked_overrides=[
                    LockedOverride(candidate_id="c_locked_low", position_id="p1")
                ],
            ),
            low_cv_completeness_threshold=0.0,
            near_threshold_margin=0.0,
            near_tie_gap=0.0,
        )
        assert res_locked.assignments[0].is_locked is True
        assert res_locked.assignments[0].needs_review is True
        assert len(res_locked.assignments[0].review_reasons) == 1
        assert "below minimum threshold" in res_locked.assignments[0].review_reasons[0].lower()

    def test_multiple_review_reasons_accumulate(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), max_seats=1, min_gpa=95.0)
        p2 = _position("p2", skills_vec=_basis(4, 1), max_seats=1)
        p3 = _position("p3", skills_vec=_basis(4, 2), max_seats=1)

        # Locked to ineligible below-threshold p1 (0.20), low CV (0.20), and eligible p2 (0.68) vs p3 (0.66) gap < 0.03
        c1 = _candidate(
            "c1",
            gpa=75.0,
            cv_completeness_score=0.20,
            skills_vec=[0.20, 0.68, 0.66, math.sqrt(1 - (0.20**2 + 0.68**2 + 0.66**2))],
        )
        res = solve_allocations(
            AllocationSolveRequest(
                candidates=[c1],
                positions=[p1, p2, p3],
                locked_overrides=[LockedOverride(candidate_id="c1", position_id="p1")],
            )
        )
        a = res.assignments[0]
        assert a.needs_review is True
        assert len(a.review_reasons) == 4


class TestValidationErrors:
    def test_duplicate_candidate_or_position_ids_raise_value_error(self):
        p1 = _position("p1", skills_vec=_basis(4, 0))
        c1 = _candidate("c1", skills_vec=_pair_with_score(0.8, primary_axis=0))
        c1_dup = _candidate("c1", skills_vec=_pair_with_score(0.7, primary_axis=0))

        with pytest.raises(ValueError, match="Duplicate candidate_id"):
            solve_allocations(AllocationSolveRequest(candidates=[c1, c1_dup], positions=[p1]))

        p1_dup = _position("p1", skills_vec=_basis(4, 1))
        with pytest.raises(ValueError, match="Duplicate position_id"):
            solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1, p1_dup]))

    def test_unknown_or_conflicting_locked_overrides_raise_value_error(self):
        p1 = _position("p1", skills_vec=_basis(4, 0))
        p2 = _position("p2", skills_vec=_basis(4, 1))
        c1 = _candidate("c1", skills_vec=_pair_with_score(0.8, primary_axis=0))

        with pytest.raises(ValueError, match="Unknown candidate_id"):
            solve_allocations(
                AllocationSolveRequest(
                    candidates=[c1],
                    positions=[p1],
                    locked_overrides=[LockedOverride(candidate_id="missing", position_id="p1")],
                )
            )

        with pytest.raises(ValueError, match="Unknown position_id"):
            solve_allocations(
                AllocationSolveRequest(
                    candidates=[c1],
                    positions=[p1],
                    locked_overrides=[LockedOverride(candidate_id="c1", position_id="missing")],
                )
            )

        with pytest.raises(ValueError, match="Conflicting locked_overrides"):
            solve_allocations(
                AllocationSolveRequest(
                    candidates=[c1],
                    positions=[p1, p2],
                    locked_overrides=[
                        LockedOverride(candidate_id="c1", position_id="p1"),
                        LockedOverride(candidate_id="c1", position_id="p2"),
                    ],
                )
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"unfilled_penalty": 0},
            {"unfilled_penalty": -100},
            {"unfilled_penalty": True},
            {"unfilled_penalty": 100.5},
            {"max_time_seconds": 0.0},
            {"max_time_seconds": -1.0},
            {"max_time_seconds": float("nan")},
            {"max_time_seconds": float("inf")},
            {"max_time_seconds": True},
            {"low_cv_completeness_threshold": -0.01},
            {"low_cv_completeness_threshold": float("nan")},
            {"low_cv_completeness_threshold": False},
            {"near_threshold_margin": -0.01},
            {"near_threshold_margin": float("inf")},
            {"near_tie_gap": -0.01},
            {"near_tie_gap": float("nan")},
            {"model_version": None},
        ],
    )
    def test_invalid_solver_parameters_raise_value_error(self, kwargs):
        p1 = _position("p1", skills_vec=_basis(4, 0))
        c1 = _candidate("c1", skills_vec=_pair_with_score(0.8, primary_axis=0))
        request = AllocationSolveRequest(candidates=[c1], positions=[p1])

        with pytest.raises(ValueError):
            solve_allocations(request, **kwargs)

    def test_default_constants_and_non_request_input(self):
        assert DEFAULT_UNFILLED_PENALTY == 50_000
        assert DEFAULT_UNFILLED_PENALTY > SCORE_SCALE_FACTOR
        assert DEFAULT_SOLVER_MAX_TIME_SECONDS == 10.0
        assert DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD == 0.40
        assert DEFAULT_NEAR_THRESHOLD_MARGIN == 0.05
        assert DEFAULT_NEAR_TIE_GAP == 0.03

        with pytest.raises(ValueError):
            solve_allocations("not-a-request")  # type: ignore[arg-type]

    def test_empty_surviving_graph_with_mandatory_seats_succeeds_cleanly(self):
        p1 = _position("p1", skills_vec=_basis(4, 0), min_seats=2, max_seats=2)
        c1 = _candidate("c1", skills_vec=_pair_with_score(0.20, primary_axis=0))

        res = solve_allocations(AllocationSolveRequest(candidates=[c1], positions=[p1]))
        assert res.solver_status == "OPTIMAL"
        assert res.assignments == []
        assert len(res.unfilled_positions) == 1
        assert res.unfilled_positions[0].deficit == 2
        assert len(res.unassigned_candidates) == 1
        assert res.unassigned_candidates[0].reason == "below_threshold"
