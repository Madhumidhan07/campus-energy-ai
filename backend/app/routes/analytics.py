"""Analytics summary endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.schemas import AnalyticsResponse
from backend.app.services.analytics_service import get_analytics_summary

router = APIRouter(tags=["Analytics"])


@router.get("/analytics", response_model=AnalyticsResponse, summary="Daily, weekly, monthly, and peak analytics")
def get_analytics(request: Request) -> AnalyticsResponse:
    return get_analytics_summary(db_path=request.app.state.db_path)

