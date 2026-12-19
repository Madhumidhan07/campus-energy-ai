"""FastAPI application entry point for Smart Energy Consumption Forecasting."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import settings
from backend.app.database import init_db
from backend.app.routes import (
    alerts,
    analytics,
    buildings,
    dashboard,
    dataset,
    forecast,
    health,
    model_metrics,
)
from backend.app.utils import ModelArtifactManager, artifact_manager


def create_app(
    db_path: Path | None = None,
    processed_csv_path: Path | None = None,
    models_dir: Path | None = None,
    config_path: Path | None = None,
    manager: ModelArtifactManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_db = db_path or settings.sqlite_db_path
    resolved_csv = processed_csv_path or settings.processed_csv_path
    resolved_models_dir = models_dir or settings.models_dir
    resolved_config = config_path or settings.buildings_config_path
    resolved_mgr = manager or (
        ModelArtifactManager(
            model_path=resolved_models_dir / "energy_model.joblib",
            metrics_path=resolved_models_dir / "metrics.json",
            feature_meta_path=resolved_models_dir / "feature_columns.json",
            model_meta_path=resolved_models_dir / "model_metadata.json",
        )
        if models_dir is not None
        else artifact_manager
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_db(
            db_path=app.state.db_path,
            config_path=app.state.config_path,
            processed_csv_path=app.state.processed_csv_path,
        )
        yield

    app = FastAPI(
        title=settings.app_name,
        description=(
            "REST API for monitoring campus building electricity consumption, "
            "evaluating Random Forest forecasting performance, generating 1/7/30-day "
            "recursive forecasts, and managing campus datasets."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.state.db_path = resolved_db
    app.state.processed_csv_path = resolved_csv
    app.state.models_dir = resolved_models_dir
    app.state.config_path = resolved_config
    app.state.artifact_manager = resolved_mgr

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}"},
        )

    api_prefix = "/api"
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(dashboard.router, prefix=api_prefix)
    app.include_router(buildings.router, prefix=api_prefix)
    app.include_router(forecast.router, prefix=api_prefix)
    app.include_router(analytics.router, prefix=api_prefix)
    app.include_router(model_metrics.router, prefix=api_prefix)
    app.include_router(alerts.router, prefix=api_prefix)
    app.include_router(dataset.router, prefix=api_prefix)

    return app


app = create_app()

