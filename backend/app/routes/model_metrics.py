"""Model evaluation metrics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas import ModelMetricsResponse
from backend.app.utils import ModelArtifactMissingError

router = APIRouter(tags=["Model Evaluation"])


@router.get("/model/metrics", response_model=ModelMetricsResponse, summary="Read trained model evaluation metrics")
def get_model_metrics(request: Request) -> ModelMetricsResponse:
    mgr = request.app.state.artifact_manager
    try:
        metrics = mgr.get_metrics()
    except ModelArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelMetricsResponse(**metrics)

