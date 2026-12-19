"""Alerts and energy-saving recommendations endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from backend.app.schemas import AlertsResponse, RecommendationsResponse
from backend.app.services.energy_service import compute_alerts, compute_recommendations

router = APIRouter(tags=["Alerts & Recommendations"])


@router.get("/alerts", response_model=AlertsResponse, summary="Detect unusually high consumption alerts")
def get_alerts(
    request: Request,
    limit: int = Query(default=30, ge=1, le=200),
    lookback_days: int = Query(default=60, ge=7, le=365),
) -> AlertsResponse:
    return compute_alerts(
        db_path=request.app.state.db_path,
        limit=limit,
        lookback_days=lookback_days,
    )


@router.get(
    "/recommendations",
    response_model=RecommendationsResponse,
    summary="Rule-based energy-saving recommendations",
)
def get_recommendations(request: Request) -> RecommendationsResponse:
    return compute_recommendations(db_path=request.app.state.db_path)

