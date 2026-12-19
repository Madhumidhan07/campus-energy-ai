"""Forecast service connecting FastAPI endpoints to the trained Random Forest pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backend.app.database import fetch_active_dataset_meta, fetch_all_records_df, fetch_buildings
from backend.app.schemas import ForecastModelInfo, ForecastPoint, ForecastResponse
from backend.app.utils import ModelArtifactManager, artifact_manager
from ml.predict import VALID_HORIZONS, recursive_forecast_series


def generate_forecast(
    building_id: str,
    forecast_days: int,
    db_path: Path | None = None,
    manager: ModelArtifactManager | None = None,
) -> ForecastResponse:
    """Validate forecast inputs and execute recursive Random Forest forecasting."""
    if forecast_days not in VALID_HORIZONS:
        raise ValueError(
            f"Unsupported forecast_days={forecast_days}. Allowed values: {VALID_HORIZONS}."
        )

    buildings = {b["building_id"]: b for b in fetch_buildings(db_path)}
    clean_id = building_id.strip()
    if clean_id not in buildings:
        raise KeyError(
            f"Unknown building_id={building_id!r}. Valid IDs: {sorted(buildings)}"
        )

    mgr = manager or artifact_manager
    pipeline, _, model_meta = mgr.get_model_and_metadata()
    metrics = mgr.get_metrics()

    df = fetch_all_records_df(db_path)
    bld_hist = df.loc[df["building_id"] == clean_id].sort_values("timestamp")
    if len(bld_hist) < 7:
        raise ValueError(
            f"Building {clean_id} requires at least 7 historical readings for forecasting; "
            f"found {len(bld_hist)}."
        )

    last_observed_date = pd.Timestamp(bld_hist["timestamp"].max()).strftime("%Y-%m-%d")
    raw_forecasts = recursive_forecast_series(
        pipeline=pipeline,
        building_id=clean_id,
        history_df=bld_hist,
        horizon_days=forecast_days,
    )

    points = [ForecastPoint(**item) for item in raw_forecasts]
    total_kwh = round(sum(p.predicted_kwh for p in points), 2)
    avg_kwh = round(total_kwh / len(points), 2)

    dataset_meta = fetch_active_dataset_meta(db_path)
    overall_rf = metrics.get("one_step_evaluation", {}).get("overall", {}).get("random_forest", {})

    return ForecastResponse(
        building_id=clean_id,
        building_name=buildings[clean_id]["building_name"],
        forecast_days=forecast_days,
        is_synthetic_dataset=bool(dataset_meta.get("is_synthetic", True)),
        dataset_label=str(dataset_meta.get("dataset_label", "Campus Energy Dataset")),
        last_observed_date=last_observed_date,
        forecast_start_date=points[0].date,
        forecast_end_date=points[-1].date,
        total_predicted_kwh=total_kwh,
        average_daily_kwh=avg_kwh,
        model_info=ForecastModelInfo(
            model_type=str(model_meta.get("model_type", "RandomForestRegressor")),
            forecast_method="recursive_random_forest",
            trained_at_utc=model_meta.get("trained_at_utc"),
            common_cutoff_date=model_meta.get("common_cutoff_date"),
            one_step_mae_kwh=overall_rf.get("mae"),
            one_step_r2=overall_rf.get("r2"),
        ),
        forecasts=points,
    )

