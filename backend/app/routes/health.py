"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.config import settings
from backend.app.database import fetch_active_dataset_meta, get_db_connection
from backend.app.schemas import DatasetSourceInfo, HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def get_health(request: Request) -> HealthResponse:
    db_path = request.app.state.db_path
    mgr = request.app.state.artifact_manager

    database_ready = False
    record_count = 0
    try:
        with get_db_connection(db_path) as conn:
            record_count = int(
                conn.execute("SELECT COUNT(*) FROM energy_records").fetchone()[0]
            )
            database_ready = True
    except Exception:
        database_ready = False

    dataset_meta = fetch_active_dataset_meta(db_path)
    return HealthResponse(
        status="ok" if database_ready else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        database_ready=database_ready,
        record_count=record_count,
        model_ready=mgr.is_model_ready(),
        dataset=DatasetSourceInfo(**dataset_meta),
    )

