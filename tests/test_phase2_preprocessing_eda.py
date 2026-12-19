"""Automated tests for Phase 2 data validation, preprocessing, and EDA."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.eda import run_eda
from ml.preprocess import DataValidationError, preprocess_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SYNTHETIC = PROJECT_ROOT / "data" / "raw" / "campus_energy_synthetic.csv"


class TestPhase2PreprocessingAndEDA(unittest.TestCase):
    """Verify validation rules, cleaning logic, invalid cases, and EDA outputs."""

    def test_valid_synthetic_dataset_preprocessing(self) -> None:
        df, report = preprocess_dataset(input_path=RAW_SYNTHETIC)

        self.assertTrue(report.is_synthetic_dataset)
        self.assertEqual(report.raw_row_count, 2190)
        self.assertEqual(report.cleaned_row_count, 2190)
        self.assertEqual(report.building_count, 6)
        self.assertTrue(report.is_consecutive_daily)
        self.assertEqual(report.duplicates_removed, 0)
        self.assertEqual(report.missing_values_imputed, 0)
        self.assertEqual(len(df), 2190)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["timestamp"]))
        self.assertTrue(
            df.equals(df.sort_values(["building_id", "timestamp"]).reset_index(drop=True))
        )

        processed_csv = PROJECT_ROOT / "data" / "processed" / "processed_energy.csv"
        self.assertTrue(processed_csv.is_file())
        saved_df = pd.read_csv(processed_csv)
        self.assertEqual(len(saved_df), 2190)

    def test_missing_required_column_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "missing_col.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01"],
                    "building_id": ["BLD-01"],
                    "building_name": ["Main Block"],
                }
            ).to_csv(bad_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=bad_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

    def test_empty_dataset_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_csv = Path(tmp) / "empty.csv"
            pd.DataFrame(
                columns=[
                    "timestamp",
                    "building_id",
                    "building_name",
                    "energy_consumption_kwh",
                ]
            ).to_csv(empty_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=empty_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

    def test_invalid_timestamp_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad_ts.csv"
            pd.DataFrame(
                {
                    "timestamp": ["not-a-date"],
                    "building_id": ["BLD-01"],
                    "building_name": ["Main Block"],
                    "energy_consumption_kwh": [500.0],
                }
            ).to_csv(bad_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=bad_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

    def test_negative_energy_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "negative.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01", "2026-01-02"],
                    "building_id": ["BLD-01", "BLD-01"],
                    "building_name": ["Main Block", "Main Block"],
                    "energy_consumption_kwh": [500.0, -12.5],
                }
            ).to_csv(bad_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=bad_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

    def test_non_finite_energy_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "inf.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01", "2026-01-02"],
                    "building_id": ["BLD-01", "BLD-01"],
                    "building_name": ["Main Block", "Main Block"],
                    "energy_consumption_kwh": [500.0, float("inf")],
                }
            ).to_csv(bad_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=bad_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

    def test_unknown_building_or_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unknown_csv = Path(tmp) / "unknown_bld.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01"],
                    "building_id": ["BLD-99"],
                    "building_name": ["Unknown Hall"],
                    "energy_consumption_kwh": [300.0],
                }
            ).to_csv(unknown_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=unknown_csv,
                    output_path=Path(tmp) / "out.csv",
                    report_path=None,
                )

            mismatch_csv = Path(tmp) / "mismatch_bld.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01"],
                    "building_id": ["BLD-01"],
                    "building_name": ["Library"],
                    "energy_consumption_kwh": [300.0],
                }
            ).to_csv(mismatch_csv, index=False)

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=mismatch_csv,
                    output_path=Path(tmp) / "out2.csv",
                    report_path=None,
                )

    def test_duplicates_missing_imputation_and_high_readings_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample_csv = Path(tmp) / "cleanable.csv"
            pd.DataFrame(
                {
                    "timestamp": [
                        "2026-01-03",
                        "2026-01-01",
                        "2026-01-02",
                        "2026-01-02",
                        "2026-01-04",
                    ],
                    "building_id": ["BLD-01"] * 5,
                    "building_name": ["Main Block", "Main Block", "", "Main Block", "Main Block"],
                    "energy_consumption_kwh": [2500.0, 800.0, None, 850.0, 820.0],
                }
            ).to_csv(sample_csv, index=False)

            df, report = preprocess_dataset(
                input_path=sample_csv,
                output_path=Path(tmp) / "out.csv",
                report_path=None,
                strict_continuity=True,
            )

            self.assertEqual(report.duplicates_removed, 1)
            self.assertEqual(report.building_names_backfilled, 1)
            self.assertTrue(report.is_consecutive_daily)
            self.assertEqual(len(df), 4)
            # Legitimate high-consumption reading (2500 kWh) must not be dropped
            self.assertEqual(float(df["energy_consumption_kwh"].max()), 2500.0)

    def test_missing_value_interpolation_and_continuity_gap_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gap_csv = Path(tmp) / "gap.csv"
            pd.DataFrame(
                {
                    "timestamp": ["2026-01-01", "2026-01-02", "2026-01-04"],
                    "building_id": ["BLD-02", "BLD-02", "BLD-02"],
                    "building_name": ["Computer Lab"] * 3,
                    "energy_consumption_kwh": [600.0, None, 640.0],
                }
            ).to_csv(gap_csv, index=False)

            df, report = preprocess_dataset(
                input_path=gap_csv,
                output_path=Path(tmp) / "out.csv",
                report_path=None,
                strict_continuity=False,
            )
            self.assertEqual(report.missing_values_imputed, 1)
            self.assertEqual(float(df.loc[1, "energy_consumption_kwh"]), 620.0)
            self.assertFalse(report.is_consecutive_daily)
            self.assertEqual(report.missing_dates_by_building, {"BLD-02": ["2026-01-03"]})

            with self.assertRaises(DataValidationError):
                preprocess_dataset(
                    input_path=gap_csv,
                    output_path=Path(tmp) / "out2.csv",
                    report_path=None,
                    strict_continuity=True,
                )

    def test_eda_generates_reports_and_all_six_charts(self) -> None:
        preprocess_dataset(input_path=RAW_SYNTHETIC)
        summary = run_eda()

        self.assertTrue(summary["is_synthetic_dataset"])
        self.assertEqual(summary["overall_statistics"]["total_records"], 2190)
        self.assertEqual(len(summary["building_summaries"]), 6)
        self.assertEqual(len(summary["outlier_analysis"]), 6)

        charts_dir = PROJECT_ROOT / "data" / "processed" / "eda_charts"
        expected_stems = [
            "01_daily_consumption_trends",
            "02_building_wise_consumption",
            "03_monthly_consumption",
            "04_weekday_vs_weekend",
            "05_consumption_distribution",
            "06_outlier_analysis",
        ]
        for stem in expected_stems:
            self.assertTrue((charts_dir / f"{stem}.png").is_file())
            self.assertTrue((charts_dir / f"{stem}.html").is_file())

        summary_json = PROJECT_ROOT / "data" / "processed" / "eda_summary.json"
        report_md = PROJECT_ROOT / "data" / "processed" / "eda_report.md"
        self.assertTrue(summary_json.is_file())
        self.assertTrue(report_md.is_file())
        parsed = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertEqual(parsed["overall_statistics"]["building_count"], 6)


if __name__ == "__main__":
    unittest.main()

