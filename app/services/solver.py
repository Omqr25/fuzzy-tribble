"""Phase 6: Global candidate-to-position allocation via OR-Tools CP-SAT.

Orchestrates Phase 5 hard eligibility gating, hybrid scoring, and sparse graph
pruning, then solves a deterministic global integer program with hard position
caps, soft minimum-seat targets (slack + penalty), human-in-the-loop locked
overrides, and audit/review flagging for downstream HR review and explanation.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import numpy as np
from ortools.sat.python import cp_model

from app.core.config import settings
from app.schemas.allocation import (
    AllocationSolveRequest,
    AllocationSolveResponse,
    AssignmentResult,
    UnassignedCandidate,
    UnassignedReason,
    UnfilledPosition,
)
from app.schemas.position import PositionForAllocation
from app.services.constraints import EligibilityResult, evaluate_eligibility
from app.services.scorer import (
    SCORE_SCALE_FACTOR,
    PrunedGraph,
    ScoringResult,
    SparseEdge,
    prune_sparse_graph,
    score_pairs,
)

DEFAULT_UNFILLED_PENALTY: int = 50_000
DEFAULT_SOLVER_MAX_TIME_SECONDS: float = 10.0
DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD: float = 0.40
DEFAULT_NEAR_THRESHOLD_MARGIN: float = 0.05
DEFAULT_NEAR_TIE_GAP: float = 0.03

_NEAR_THRESHOLD_EPSILON = 1e-12
_SolverStatusStr = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN"]


def _validate_positive_int(value: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be an integer > 0 (got {value!r}).")
    return int(value)


def _validate_finite_float(
    value: float,
    name: str,
    *,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number (got {value!r}).")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strictly_positive and resolved <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {value!r}).")
    if not strictly_positive and resolved < 0.0:
        raise ValueError(f"{name} must be >= 0 (got {value!r}).")
    return resolved


def _validate_inputs(
    request: AllocationSolveRequest,
    *,
    model_version: str,
    unfilled_penalty: int | None,
    max_time_seconds: float,
    low_cv_completeness_threshold: float,
    near_threshold_margin: float,
    near_tie_gap: float,
) -> tuple[int, float, float, float, float]:
    if not isinstance(request, AllocationSolveRequest):
        raise ValueError(
            "request must be an AllocationSolveRequest instance "
            f"(got {type(request).__name__})."
        )
    if not isinstance(model_version, str):
        raise ValueError(
            f"model_version must be a string (got {type(model_version).__name__})."
        )
    # Scale dynamic penalty above any cohort-wide reassignment chain score drop.
    resolved_penalty = (
        max(
            DEFAULT_UNFILLED_PENALTY,
            len(request.candidates) * SCORE_SCALE_FACTOR + 1,
        )
        if unfilled_penalty is None
        else _validate_positive_int(unfilled_penalty, "unfilled_penalty")
    )
    return (
        resolved_penalty,
        _validate_finite_float(
            max_time_seconds, "max_time_seconds", strictly_positive=True
        ),
        _validate_finite_float(
            low_cv_completeness_threshold, "low_cv_completeness_threshold"
        ),
        _validate_finite_float(near_threshold_margin, "near_threshold_margin"),
        _validate_finite_float(near_tie_gap, "near_tie_gap"),
    )


def _build_cp_sat_model(
    graph: PrunedGraph,
    positions: Sequence[PositionForAllocation],
    unfilled_penalty: int,
) -> tuple[
    cp_model.CpModel,
    dict[tuple[int, int], cp_model.IntVar],
]:
    model = cp_model.CpModel()
    decision_vars: dict[tuple[int, int], cp_model.IntVar] = {}
    edges_by_position: list[list[SparseEdge]] = [[] for _ in positions]

    for edge in graph.edges:
        key = (edge.candidate_idx, edge.position_idx)
        decision_vars[key] = model.new_bool_var(
            f"x_{edge.candidate_idx}_{edge.position_idx}"
        )
        edges_by_position[edge.position_idx].append(edge)

    for cand_edges in graph.edges_by_candidate.values():
        if cand_edges:
            model.add(
                sum(
                    decision_vars[(e.candidate_idx, e.position_idx)]
                    for e in cand_edges
                )
                <= 1
            )

    slacks: dict[int, cp_model.IntVar] = {}
    for pos_idx, position in enumerate(positions):
        pos_vars = [
            decision_vars[(e.candidate_idx, e.position_idx)]
            for e in edges_by_position[pos_idx]
        ]
        if pos_vars:
            model.add(sum(pos_vars) <= position.max_seats)
        if position.min_seats > 0:
            slack = model.new_int_var(0, position.min_seats, f"slack_{pos_idx}")
            slacks[pos_idx] = slack
            model.add(sum(pos_vars) + slack >= position.min_seats)

    for edge in graph.edges:
        if edge.is_locked:
            model.add(decision_vars[(edge.candidate_idx, edge.position_idx)] == 1)

    score_term = sum(
        edge.scaled_weight * decision_vars[(edge.candidate_idx, edge.position_idx)]
        for edge in graph.edges
    )
    penalty_term = sum(unfilled_penalty * slack for slack in slacks.values())
    model.maximize(score_term - penalty_term)
    return model, decision_vars


def _map_solver_status(status: cp_model.CpSolverStatus) -> _SolverStatusStr:
    if status == cp_model.OPTIMAL:
        return "OPTIMAL"
    if status == cp_model.FEASIBLE:
        return "FEASIBLE"
    if status == cp_model.INFEASIBLE:
        return "INFEASIBLE"
    if status == cp_model.UNKNOWN:
        return "UNKNOWN"
    raise RuntimeError(f"Unexpected CP-SAT solver status: {status!r}.")


def _build_review_reasons(
    request: AllocationSolveRequest,
    edge: SparseEdge,
    eligibility: EligibilityResult,
    scoring: ScoringResult,
    *,
    low_cv_completeness_threshold: float,
    near_threshold_margin: float,
    near_tie_gap: float,
) -> list[str]:
    reasons: list[str] = []
    cand_idx = edge.candidate_idx
    pos_idx = edge.position_idx
    cv_score = request.candidates[cand_idx].parsed_cv.cv_completeness_score

    if cv_score < low_cv_completeness_threshold:
        reasons.append(
            f"Low CV completeness score ({cv_score:.2f} < "
            f"{low_cv_completeness_threshold:.2f})."
        )

    if edge.is_locked and not bool(eligibility.eligibility_matrix[cand_idx, pos_idx]):
        disq_reasons = eligibility.reasons_for_pair(cand_idx, pos_idx)
        detail = f": {'; '.join(disq_reasons)}" if disq_reasons else "."
        reasons.append(f"Locked override bypasses hard eligibility constraints{detail}")

    if edge.score < request.min_match_threshold:
        reasons.append(
            f"Match score ({edge.score:.3f}) is below minimum threshold "
            f"({request.min_match_threshold:.2f}) via locked override."
        )
    elif (
        near_threshold_margin > 0.0
        and edge.score
        <= request.min_match_threshold + near_threshold_margin + _NEAR_THRESHOLD_EPSILON
    ):
        reasons.append(
            f"Match score ({edge.score:.3f}) is near minimum threshold "
            f"({request.min_match_threshold:.2f})."
        )

    top_2_eligible = scoring.top_eligible_alternatives(
        cand_idx,
        eligibility.eligibility_matrix,
        exclude_position_idx=None,
        limit=2,
    )
    if len(top_2_eligible) >= 2:
        gap = top_2_eligible[0].score - top_2_eligible[1].score
        if gap < near_tie_gap:
            reasons.append(
                f"Top two eligible positions ({top_2_eligible[0].position_id} vs "
                f"{top_2_eligible[1].position_id}) have a narrow score gap "
                f"({gap:.3f} < {near_tie_gap:.2f})."
            )

    return reasons


def _extract_assignments(
    request: AllocationSolveRequest,
    graph: PrunedGraph,
    eligibility: EligibilityResult,
    scoring: ScoringResult,
    solver: cp_model.CpSolver,
    decision_vars: dict[tuple[int, int], cp_model.IntVar],
    *,
    low_cv_completeness_threshold: float,
    near_threshold_margin: float,
    near_tie_gap: float,
) -> tuple[list[AssignmentResult], set[int], list[int]]:
    assignments: list[AssignmentResult] = []
    assigned_candidates: set[int] = set()
    assigned_counts = [0] * len(request.positions)

    for edge in graph.edges:
        var = decision_vars[(edge.candidate_idx, edge.position_idx)]
        if not solver.boolean_value(var):
            continue

        assigned_candidates.add(edge.candidate_idx)
        assigned_counts[edge.position_idx] += 1
        alternatives = scoring.top_eligible_alternatives(
            edge.candidate_idx,
            eligibility.eligibility_matrix,
            exclude_position_idx=edge.position_idx,
            limit=2,
        )
        review_reasons = _build_review_reasons(
            request,
            edge,
            eligibility,
            scoring,
            low_cv_completeness_threshold=low_cv_completeness_threshold,
            near_threshold_margin=near_threshold_margin,
            near_tie_gap=near_tie_gap,
        )
        assignments.append(
            AssignmentResult(
                candidate_id=edge.candidate_id,
                position_id=edge.position_id,
                score=edge.score,
                score_breakdown=edge.breakdown,
                alternatives=alternatives,
                is_locked=edge.is_locked,
                needs_review=bool(review_reasons),
                review_reasons=review_reasons,
            )
        )

    return assignments, assigned_candidates, assigned_counts


def _build_unfilled_positions(
    positions: Sequence[PositionForAllocation],
    assigned_counts: Sequence[int],
) -> list[UnfilledPosition]:
    unfilled: list[UnfilledPosition] = []
    for position, assigned_count in zip(positions, assigned_counts, strict=True):
        if assigned_count < position.min_seats:
            unfilled.append(
                UnfilledPosition(
                    position_id=position.position_id,
                    min_seats=position.min_seats,
                    max_seats=position.max_seats,
                    assigned_count=assigned_count,
                    deficit=position.min_seats - assigned_count,
                )
            )
    return unfilled


def _resolve_unassigned_reason(
    cand_idx: int,
    graph: PrunedGraph,
) -> UnassignedReason:
    if not graph.has_eligible_position[cand_idx]:
        return "all_ineligible"
    if not graph.has_above_threshold_position[cand_idx]:
        return "below_threshold"
    return "capacity_full"


def _build_unassigned_candidates(
    assigned_candidates: set[int],
    graph: PrunedGraph,
    scoring: ScoringResult,
    eligibility: EligibilityResult,
) -> list[UnassignedCandidate]:
    unassigned: list[UnassignedCandidate] = []
    for cand_idx, candidate_id in enumerate(scoring.candidate_ids):
        if cand_idx in assigned_candidates:
            continue
        unassigned.append(
            UnassignedCandidate(
                candidate_id=candidate_id,
                reason=_resolve_unassigned_reason(cand_idx, graph),
                alternatives=scoring.top_eligible_alternatives(
                    cand_idx,
                    eligibility.eligibility_matrix,
                    limit=2,
                ),
                disqualification_summary=eligibility.disqualification_summary_for_candidate(
                    cand_idx
                ),
            )
        )
    return unassigned


def solve_allocations(
    request: AllocationSolveRequest,
    *,
    model_version: str = "",
    unfilled_penalty: int | None = None,
    max_time_seconds: float = DEFAULT_SOLVER_MAX_TIME_SECONDS,
    low_cv_completeness_threshold: float = DEFAULT_LOW_CV_COMPLETENESS_THRESHOLD,
    near_threshold_margin: float = DEFAULT_NEAR_THRESHOLD_MARGIN,
    near_tie_gap: float = DEFAULT_NEAR_TIE_GAP,
) -> AllocationSolveResponse:
    """Run Phase 5 eligibility/scoring/pruning and solve global CP-SAT allocation."""
    (
        resolved_penalty,
        resolved_max_time,
        resolved_cv_threshold,
        resolved_threshold_margin,
        resolved_tie_gap,
    ) = _validate_inputs(
        request,
        model_version=model_version,
        unfilled_penalty=unfilled_penalty,
        max_time_seconds=max_time_seconds,
        low_cv_completeness_threshold=low_cv_completeness_threshold,
        near_threshold_margin=near_threshold_margin,
        near_tie_gap=near_tie_gap,
    )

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

    model, decision_vars = _build_cp_sat_model(
        graph, request.positions, resolved_penalty
    )
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = resolved_max_time
    solver_status = _map_solver_status(solver.solve(model))

    assignments: list[AssignmentResult] = []
    assigned_candidates: set[int] = set()
    assigned_counts = [0] * len(request.positions)

    if solver_status in ("OPTIMAL", "FEASIBLE"):
        assignments, assigned_candidates, assigned_counts = _extract_assignments(
            request,
            graph,
            eligibility,
            scoring,
            solver,
            decision_vars,
            low_cv_completeness_threshold=resolved_cv_threshold,
            near_threshold_margin=resolved_threshold_margin,
            near_tie_gap=resolved_tie_gap,
        )

    unfilled_positions = _build_unfilled_positions(request.positions, assigned_counts)
    unassigned_candidates = _build_unassigned_candidates(
        assigned_candidates,
        graph,
        scoring,
        eligibility,
    )

    return AllocationSolveResponse(
        solver_status=solver_status,
        assignments=assignments,
        unfilled_positions=unfilled_positions,
        unassigned_candidates=unassigned_candidates,
        model_version=model_version or settings.EMBEDDING_MODEL,
    )
