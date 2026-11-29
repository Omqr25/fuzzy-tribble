from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.security import verify_api_key
from app.schemas.allocation import (
    AllocationExplainRequest,
    AllocationExplainResponse,
    AllocationSolveRequest,
    AllocationSolveResponse,
)
from app.services import explainer as explainer_service
from app.services import solver as solver_service

router = APIRouter(
    prefix="/api/v1/allocations",
    tags=["Allocations"],
    dependencies=[Depends(verify_api_key)],
)


def _resolve_model_version(request: Request) -> str:
    state_version = getattr(request.app.state, "embedding_model_version", None)
    if isinstance(state_version, str) and state_version and state_version != "none":
        return state_version
    return settings.EMBEDDING_MODEL


@router.post("/solve", response_model=AllocationSolveResponse)
async def solve_allocations(
    payload: AllocationSolveRequest,
    request: Request,
) -> AllocationSolveResponse:
    model_version = _resolve_model_version(request)
    try:
        return await run_in_threadpool(
            solver_service.solve_allocations,
            payload,
            model_version=model_version,
            unfilled_penalty=settings.SOLVER_UNFILLED_PENALTY,
            max_time_seconds=settings.SOLVER_MAX_TIME_SECONDS,
            low_cv_completeness_threshold=settings.REVIEW_MIN_CV_COMPLETENESS,
            near_threshold_margin=settings.REVIEW_THRESHOLD_MARGIN,
            near_tie_gap=settings.REVIEW_ALTERNATIVE_GAP,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.post("/explain", response_model=AllocationExplainResponse)
async def explain_allocations(
    payload: AllocationExplainRequest,
    request: Request,
) -> AllocationExplainResponse:
    provider = getattr(request.app.state, "allocation_explanation_provider", None)
    try:
        return await explainer_service.explain_allocations(
            payload.items,
            provider=provider,
            max_concurrency=settings.EXPLANATION_MAX_CONCURRENCY,
            low_cv_completeness_threshold=settings.REVIEW_MIN_CV_COMPLETENESS,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc