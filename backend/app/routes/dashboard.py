"""Dashboard summary endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.schemas import DashboardResponse
from backend.app.services.energy_service import get_dashboard_summary

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard", response_model=DashboardResponse, summary="Campus energy dashboard KPIs")
def get_dashboard(request: Request) -> DashboardResponse:
    return get_dashboard_summary(
        db_path=request.app.state.db_path,
        manager=request.app.state.artifact_manager,
    )

