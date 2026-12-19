"""Recursive multi-day energy consumption forecasting using the trained Random Forest pipeline.

Supports 1-day, 7-day, and 30-day recursive forecasting for all six configured
campus buildings, updating lag_1, lag_7, and rolling_mean_7 step-by-step from
prior predicted values and clamping predictions to non-negative kWh.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import deque
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.app.config import load_buildings_config, settings
from ml.feature_engineering import MODEL_FEATURE_COLUMNS
from ml.preprocess import DEFAULT_OUTPUT_PATH

VALID_HORIZONS: tuple[int, ...] = (1, 7, 30)
DEFAULT_MODEL_PATH = settings.models_dir / "energy_model.joblib"
DEFAULT_FEATURE_META_PATH = settings.models_dir / "feature_columns.json"
DEFAULT_MODEL_META_PATH = settings.models_dir / "model_metadata.json"


def load_model_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_meta_path: Path = DEFAULT_FEATURE_META_PATH,
    model_meta_path: Path = DEFAULT_MODEL_META_PATH,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load persisted Random Forest pipeline, feature metadata, and model metadata."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run python -m ml.train first."
        )
    pipeline = joblib.load(io.BytesIO(model_path.read_bytes()))
    feature_meta = (
        json.loads(feature_meta_path.read_text(encoding="utf-8"))
        if feature_meta_path.is_file()
        else {}
    )
    model_meta = (
        json.loads(model_meta_path.read_text(encoding="utf-8"))
        if model_meta_path.is_file()
        else {}
    )
    return pipeline, feature_meta, model_meta


def validate_forecast_inputs(
    building_id: str,
    horizon_days: int,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Validate building_id against config/buildings.json and horizon_days in {1, 7, 30}."""
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days not in VALID_HORIZONS:
        raise ValueError(
            f"Invalid horizon_days={horizon_days!r}. Allowed values: {VALID_HORIZONS}."
        )

    cfg = load_buildings_config(config_path or settings.buildings_config_path)
    building_map = {str(b["building_id"]): b for b in cfg["buildings"]}
    clean_id = str(building_id).strip()
    if clean_id not in building_map:
        raise ValueError(
            f"Unknown building_id={building_id!r}. Allowed buildings: {sorted(building_map)}."
        )
    return building_map[clean_id]


def recursive_forecast_series(
    pipeline: Any,
    building_id: str,
    history_df: pd.DataFrame,
    horizon_days: int,
) -> list[dict[str, Any]]:
    """Run step-by-step recursive forecasting starting the day after history_df's max date."""
    bld_hist = (
        history_df.loc[history_df["building_id"] == building_id]
        .copy()
    )
    if bld_hist.empty:
        raise ValueError(f"No historical records found for building_id={building_id!r}.")

    bld_hist["timestamp"] = pd.to_datetime(bld_hist["timestamp"]).dt.normalize()
    bld_hist = bld_hist.sort_values("timestamp").reset_index(drop=True)

    if len(bld_hist) < 7:
        raise ValueError(
            f"At least 7 historical days are required for lag_7/rolling_mean_7; "
            f"found {len(bld_hist)} for {building_id}."
        )

    last_date = pd.Timestamp(bld_hist["timestamp"].iloc[-1])
    rolling_window = deque(
        [float(v) for v in bld_hist["energy_consumption_kwh"].iloc[-7:].tolist()],
        maxlen=7,
    )

    step_rows: list[dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        target_date = last_date + pd.Timedelta(days=step)
        dow = int(target_date.day_of_week)
        month = int(target_date.month)
        is_weekend = int(dow in (5, 6))

        lag_1 = float(rolling_window[-1])
        lag_7 = float(rolling_window[0])
        rolling_mean_7 = float(sum(rolling_window) / 7.0)

        X_step = pd.DataFrame(
            [
                {
                    "building_id": building_id,
                    "day_of_week": dow,
                    "month": month,
                    "is_weekend": is_weekend,
                    "lag_1": lag_1,
                    "lag_7": lag_7,
                    "rolling_mean_7": rolling_mean_7,
                }
            ],
            columns=MODEL_FEATURE_COLUMNS,
        )

        raw_pred = float(pipeline.predict(X_step)[0])
        predicted_kwh = round(max(0.0, raw_pred), 2)

        # Feed predicted value back into the 7-day buffer for subsequent steps
        rolling_window.append(predicted_kwh)

        step_rows.append(
            {
                "date": target_date.strftime("%Y-%m-%d"),
                "predicted_kwh": predicted_kwh,
                "day_of_week": dow,
                "is_weekend": bool(is_weekend),
            }
        )

    return step_rows


def _forecast_building_with_loaded(
    building_info: dict[str, Any],
    horizon_days: int,
    pipeline: Any,
    model_meta: dict[str, Any],
    history_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate a forecast dict from already-loaded model artifacts and history."""
    bld_dates = history_df.loc[
        history_df["building_id"] == building_info["building_id"], "timestamp"
    ]
    if bld_dates.empty:
        raise ValueError(f"No historical rows for {building_info['building_id']}.")

    last_observed_date = pd.Timestamp(bld_dates.max())
    forecasts = recursive_forecast_series(
        pipeline=pipeline,
        building_id=building_info["building_id"],
        history_df=history_df,
        horizon_days=horizon_days,
    )

    total_kwh = round(sum(item["predicted_kwh"] for item in forecasts), 2)
    average_kwh = round(total_kwh / len(forecasts), 2)
    is_synthetic = bool(model_meta.get("is_synthetic_dataset", True))

    return {
        "building_id": building_info["building_id"],
        "building_name": building_info["building_name"],
        "horizon_days": horizon_days,
        "forecast_method": "recursive_random_forest",
        "is_synthetic_dataset": is_synthetic,
        "dataset_label": model_meta.get(
            "dataset_label",
            "Synthetic Demonstration Dataset (Demo Forecast)",
        ),
        "last_observed_date": last_observed_date.strftime("%Y-%m-%d"),
        "forecast_start_date": forecasts[0]["date"],
        "forecast_end_date": forecasts[-1]["date"],
        "total_predicted_kwh": total_kwh,
        "average_predicted_kwh": average_kwh,
        "forecasts": forecasts,
    }


def forecast_building(
    building_id: str,
    horizon_days: int = 7,
    processed_path: Path = DEFAULT_OUTPUT_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_meta_path: Path = DEFAULT_FEATURE_META_PATH,
    model_meta_path: Path = DEFAULT_MODEL_META_PATH,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a validated 1-, 7-, or 30-day recursive forecast for one building."""
    building_info = validate_forecast_inputs(
        building_id=building_id,
        horizon_days=horizon_days,
        config_path=config_path,
    )
    pipeline, _, model_meta = load_model_artifacts(
        model_path=model_path,
        feature_meta_path=feature_meta_path,
        model_meta_path=model_meta_path,
    )
    if not processed_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run python -m ml.preprocess first."
        )

    history_df = pd.read_csv(processed_path)
    history_df["timestamp"] = pd.to_datetime(history_df["timestamp"]).dt.normalize()
    return _forecast_building_with_loaded(
        building_info=building_info,
        horizon_days=horizon_days,
        pipeline=pipeline,
        model_meta=model_meta,
        history_df=history_df,
    )


def forecast_all_buildings(
    horizon_days: int = 7,
    processed_path: Path = DEFAULT_OUTPUT_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_meta_path: Path = DEFAULT_FEATURE_META_PATH,
    model_meta_path: Path = DEFAULT_MODEL_META_PATH,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Generate recursive forecasts across all six configured campus buildings."""
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days not in VALID_HORIZONS:
        raise ValueError(
            f"Invalid horizon_days={horizon_days!r}. Allowed values: {VALID_HORIZONS}."
        )
    cfg = load_buildings_config(config_path or settings.buildings_config_path)
    pipeline, _, model_meta = load_model_artifacts(
        model_path=model_path,
        feature_meta_path=feature_meta_path,
        model_meta_path=model_meta_path,
    )
    if not processed_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run python -m ml.preprocess first."
        )
    history_df = pd.read_csv(processed_path)
    history_df["timestamp"] = pd.to_datetime(history_df["timestamp"]).dt.normalize()

    results = [
        _forecast_building_with_loaded(
            building_info=b,
            horizon_days=horizon_days,
            pipeline=pipeline,
            model_meta=model_meta,
            history_df=history_df,
        )
        for b in cfg["buildings"]
    ]
    return {
        "horizon_days": horizon_days,
        "building_count": len(results),
        "forecasts_by_building": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run recursive energy consumption forecasts for campus buildings."
    )
    parser.add_argument("--building-id", type=str, default="BLD-01")
    parser.add_argument("--horizon", type=int, default=7, choices=list(VALID_HORIZONS))
    parser.add_argument("--all-buildings", action="store_true")
    args = parser.parse_args()

    if args.all_buildings:
        result = forecast_all_buildings(horizon_days=args.horizon)
    else:
        result = forecast_building(building_id=args.building_id, horizon_days=args.horizon)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

