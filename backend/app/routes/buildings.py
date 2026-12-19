"""Buildings metadata and historical consumption endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.app.schemas import BuildingsResponse, HistoryResponse
from backend.app.services.energy_service import get_building_history, get_buildings_summary

router = APIRouter(tags=["Buildings & History"])


@router.get("/buildings", response_model=BuildingsResponse, summary="List configured campus buildings")
def list_buildings(request: Request) -> BuildingsResponse:
    return get_buildings_summary(db_path=request.app.state.db_path)


@router.get("/history/{building_id}", response_model=HistoryResponse, summary="Get historical daily consumption")
def get_history(
    request: Request,
    building_id: str,
    days: int | None = Query(default=None, ge=1, le=3650, description="Return latest N days"),
    start_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
) -> HistoryResponse:
    try:
        return get_building_history(
            building_id=building_id,
            days=days,
            start_date=start_date,
            end_date=end_date,
            db_path=request.app.state.db_path,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

