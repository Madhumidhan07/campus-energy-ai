"""Recursive Random Forest forecasting endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas import ForecastRequest, ForecastResponse
from backend.app.services.forecast_service import generate_forecast
from backend.app.utils import ModelArtifactMissingError

router = APIRouter(tags=["Forecasting"])


@router.post("/forecast", response_model=ForecastResponse, summary="Generate 1, 7, or 30-day energy forecast")
def create_forecast(request: Request, payload: ForecastRequest) -> ForecastResponse:
    try:
        return generate_forecast(
            building_id=payload.building_id,
            forecast_days=payload.forecast_days,
            db_path=request.app.state.db_path,
            manager=request.app.state.artifact_manager,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

