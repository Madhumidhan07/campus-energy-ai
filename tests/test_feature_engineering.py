"""Automated tests for Phase 3 feature engineering, leakage prevention, and chronological splitting."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from ml.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    build_feature_dataset,
    chronological_train_test_split,
    create_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "processed_energy.csv"


class TestFeatureEngineering(unittest.TestCase):
    """Verify lag/rolling feature calculations, zero target leakage, and chronological split."""

    def test_feature_columns_and_warmup_drop(self) -> None:
        featured = build_feature_dataset(PROCESSED_CSV)
        for col in MODEL_FEATURE_COLUMNS:
            self.assertIn(col, featured.columns)

        # 365 days - 7 initial lag days = 358 rows per building -> 358 * 6 = 2148
        self.assertEqual(len(featured), 2148)
        self.assertFalse(featured[MODEL_FEATURE_COLUMNS].isna().any().any())
        self.assertTrue(set(featured["is_weekend"].unique()).issubset({0, 1}))
        self.assertTrue(set(featured["day_of_week"].unique()).issubset(set(range(7))))
        self.assertTrue(set(featured["month"].unique()).issubset(set(range(1, 13))))

    def test_no_cross_building_leakage_and_shifted_rolling_mean(self) -> None:
        # Build small synthetic DataFrame for 2 buildings over 10 days
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        rows = []
        for i, dt in enumerate(dates):
            rows.append(
                {
                    "timestamp": dt,
                    "building_id": "BLD-01",
                    "building_name": "Main Block",
                    "energy_consumption_kwh": 100.0 + i * 10.0,
                }
            )
            rows.append(
                {
                    "timestamp": dt,
                    "building_id": "BLD-02",
                    "building_name": "Computer Lab",
                    "energy_consumption_kwh": 5000.0 + i * 10.0,
                }
            )
        raw_df = pd.DataFrame(rows)
        featured = create_features(raw_df)

        # Only days 8, 9, 10 (indices 7, 8, 9) survive for each building -> 6 rows total
        self.assertEqual(len(featured), 6)

        b2_first = featured.loc[featured["building_id"] == "BLD-02"].iloc[0]
        # BLD-02's first featured row (day 8, value 5070) must use only BLD-02's prior 7 days (5000..5060)
        self.assertEqual(b2_first["lag_1"], 5060.0)
        self.assertEqual(b2_first["lag_7"], 5000.0)
        self.assertAlmostEqual(b2_first["rolling_mean_7"], 5030.0, places=5)

        # Target leakage check: mutating target y[t] on the last day must NOT change rolling_mean_7[t]
        mutated = raw_df.copy()
        mutated.loc[
            (mutated["building_id"] == "BLD-02") & (mutated["timestamp"] == dates[-1]),
            "energy_consumption_kwh",
        ] = 99999.0
        mutated_featured = create_features(mutated)
        orig_last = featured.loc[featured["building_id"] == "BLD-02"].iloc[-1]
        mut_last = mutated_featured.loc[mutated_featured["building_id"] == "BLD-02"].iloc[-1]
        self.assertEqual(orig_last["lag_1"], mut_last["lag_1"])
        self.assertEqual(orig_last["lag_7"], mut_last["lag_7"])
        self.assertEqual(orig_last["rolling_mean_7"], mut_last["rolling_mean_7"])

    def test_chronological_split_common_cutoff_no_leakage(self) -> None:
        featured = build_feature_dataset(PROCESSED_CSV)
        train_df, test_df, cutoff = chronological_train_test_split(featured, train_ratio=0.8)

        self.assertFalse(train_df.empty)
        self.assertFalse(test_df.empty)
        self.assertLess(train_df["timestamp"].max(), cutoff)
        self.assertGreaterEqual(test_df["timestamp"].min(), cutoff)
        self.assertLess(train_df["timestamp"].max(), test_df["timestamp"].min())

        # Every building must appear in both splits with identical date cutoffs
        self.assertEqual(train_df["building_id"].nunique(), 6)
        self.assertEqual(test_df["building_id"].nunique(), 6)
        self.assertEqual(train_df.groupby("building_id")["timestamp"].max().nunique(), 1)
        self.assertEqual(test_df.groupby("building_id")["timestamp"].min().nunique(), 1)


if __name__ == "__main__":
    unittest.main()

