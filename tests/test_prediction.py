"""Automated tests for Phase 3 model persistence, evaluation, and recursive forecasting."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluate import compute_regression_metrics
from ml.predict import (
    DEFAULT_FEATURE_META_PATH,
    DEFAULT_MODEL_META_PATH,
    DEFAULT_MODEL_PATH,
    forecast_all_buildings,
    forecast_building,
    load_model_artifacts,
    recursive_forecast_series,
)
from ml.preprocess import DEFAULT_OUTPUT_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _NegativeReturningPipeline:
    """Test double that returns negative predictions to verify non-negative clamping."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), -25.5, dtype=float)


class _LagSensitivePipeline:
    """Test double whose output depends on lag_1 so recursive state updates are observable."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["lag_1"].to_numpy(dtype=float) * 0.5) + 100.0


class TestPredictionAndEvaluation(unittest.TestCase):
    """Verify saved model artifacts, metric edge cases, validation, and recursive forecasts."""

    def test_saved_artifacts_exist_and_load(self) -> None:
        pipeline, feature_meta, model_meta = load_model_artifacts()
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())
        self.assertTrue(DEFAULT_FEATURE_META_PATH.is_file())
        self.assertTrue(DEFAULT_MODEL_META_PATH.is_file())
        self.assertTrue((PROJECT_ROOT / "models" / "metrics.json").is_file())

        self.assertEqual(model_meta["model_type"], "RandomForestRegressor")
        self.assertTrue(model_meta["is_synthetic_dataset"])
        self.assertEqual(model_meta["hyperparameters"]["random_state"], 42)
        self.assertIn("lag_1", feature_meta["raw_feature_columns"])
        self.assertIn("rolling_mean_7", feature_meta["raw_feature_columns"])
        self.assertTrue(hasattr(pipeline, "predict"))

        metrics = json.loads((PROJECT_ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics["is_synthetic_dataset"])
        self.assertIn("one_step_evaluation", metrics)
        self.assertIn("recursive_backtesting", metrics)
        self.assertEqual(len(metrics["one_step_evaluation"]["by_building"]), 6)
        self.assertTrue((PROJECT_ROOT / "data" / "processed" / "actual_vs_predicted.csv").is_file())

        for chart_name in ("actual_vs_predicted.png", "residual_plot.png", "feature_importance.png"):
            self.assertTrue((PROJECT_ROOT / "models" / "evaluation_charts" / chart_name).is_file())

    def test_mape_handles_zero_actual_values(self) -> None:
        res_partial_zero = compute_regression_metrics([100.0, 0.0, 200.0], [110.0, 10.0, 180.0])
        self.assertEqual(res_partial_zero["zero_actual_count"], 1)
        # Non-zero errors: |100-110|/100 = 10%, |200-180|/200 = 10% -> mean = 10.0%
        self.assertAlmostEqual(res_partial_zero["mape_percent"], 10.0, places=4)

        res_all_zero = compute_regression_metrics([0.0, 0.0], [5.0, 10.0])
        self.assertEqual(res_all_zero["zero_actual_count"], 2)
        self.assertIsNone(res_all_zero["mape_percent"])

    def test_invalid_building_and_horizon_rejected(self) -> None:
        with self.assertRaises(ValueError):
            forecast_building("BLD-999", horizon_days=7)

        for bad_horizon in (0, -3, 5, 14, 60):
            with self.assertRaises(ValueError):
                forecast_building("BLD-01", horizon_days=bad_horizon)

    def test_recursive_forecast_horizons_and_totals(self) -> None:
        processed_df = pd.read_csv(DEFAULT_OUTPUT_PATH)
        latest_date = pd.to_datetime(processed_df["timestamp"]).max()
        expected_start = (latest_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        for horizon in (1, 7, 30):
            res = forecast_building("BLD-01", horizon_days=horizon)
            self.assertEqual(res["horizon_days"], horizon)
            self.assertEqual(len(res["forecasts"]), horizon)
            self.assertEqual(res["forecast_start_date"], expected_start)
            self.assertTrue(res["is_synthetic_dataset"])

            preds = [row["predicted_kwh"] for row in res["forecasts"]]
            self.assertTrue(all(p >= 0.0 for p in preds))
            self.assertAlmostEqual(res["total_predicted_kwh"], round(sum(preds), 2), places=2)
            self.assertAlmostEqual(
                res["average_predicted_kwh"],
                round(round(sum(preds), 2) / horizon, 2),
                places=2,
            )

        all_res = forecast_all_buildings(horizon_days=7)
        self.assertEqual(all_res["building_count"], 6)
        self.assertEqual(len(all_res["forecasts_by_building"]), 6)

    def test_recursive_state_updates_and_non_negative_clamping(self) -> None:
        history = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-12-01", periods=7, freq="D"),
                "building_id": ["BLD-01"] * 7,
                "building_name": ["Main Block"] * 7,
                "energy_consumption_kwh": [400.0] * 7,
            }
        )
        # Step 1: 400*0.5 + 100 = 300.0; Step 2: 300*0.5 + 100 = 250.0; Step 3: 250*0.5 + 100 = 225.0
        steps = recursive_forecast_series(
            pipeline=_LagSensitivePipeline(),
            building_id="BLD-01",
            history_df=history,
            horizon_days=3,
        )
        self.assertEqual([s["predicted_kwh"] for s in steps], [300.0, 250.0, 225.0])

        clamped = recursive_forecast_series(
            pipeline=_NegativeReturningPipeline(),
            building_id="BLD-01",
            history_df=history,
            horizon_days=3,
        )
        self.assertEqual([s["predicted_kwh"] for s in clamped], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

