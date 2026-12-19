"""Data validation and preprocessing pipeline for campus building energy data.

Loads raw daily energy readings (defaulting to the clearly labelled
synthetic demonstration dataset ``data/raw/campus_energy_synthetic.csv``),
validates schema, types, building identifiers, finite non-negative consumption,
and daily timestamp continuity, handles missing values and duplicate records
transparently, sorts chronologically per building, and exports the cleaned
dataset to ``data/processed/processed_energy.csv``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import PROJECT_ROOT, load_buildings_config, settings

REQUIRED_COLUMNS = (
    "timestamp",
    "building_id",
    "building_name",
    "energy_consumption_kwh",
)

DEFAULT_OUTPUT_PATH = settings.data_processed_dir / "processed_energy.csv"
DEFAULT_REPORT_PATH = settings.data_processed_dir / "preprocessing_report.json"


class DataValidationError(ValueError):
    """Raised when an input energy dataset fails structural or domain validation."""


@dataclass
class ValidationReport:
    """Structured audit trail of validation, cleaning, and continuity checks."""

    input_path: str
    output_path: str
    is_synthetic_dataset: bool
    dataset_label: str
    raw_row_count: int
    cleaned_row_count: int
    building_count: int
    date_start: str
    date_end: str
    missing_values_detected: dict[str, int] = field(default_factory=dict)
    missing_values_imputed: int = 0
    building_names_backfilled: int = 0
    duplicates_detected: int = 0
    duplicates_removed: int = 0
    is_consecutive_daily: bool = True
    missing_dates_by_building: dict[str, list[str]] = field(default_factory=dict)
    high_readings_preserved_note: str = (
        "Valid high-consumption readings are preserved; outliers are flagged in EDA only."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_default_input_path() -> Path:
    """Resolve the default raw CSV path, falling back to energy_consumption.csv if configured."""
    if settings.data_raw_path.is_file():
        return settings.data_raw_path
    fallback = PROJECT_ROOT / "data" / "raw" / "energy_consumption.csv"
    if fallback.is_file():
        return fallback
    return settings.data_raw_path


def _load_expected_buildings(config_path: Path) -> dict[str, str]:
    config = load_buildings_config(config_path)
    return {
        str(b["building_id"]).strip(): str(b["building_name"]).strip()
        for b in config["buildings"]
    }


def _validate_required_columns(df: pd.DataFrame) -> None:
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise DataValidationError("Input dataset is empty (0 rows).")


def _validate_and_parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    if df["timestamp"].isna().any():
        bad_count = int(df["timestamp"].isna().sum())
        raise DataValidationError(
            f"Found {bad_count} row(s) with missing timestamp values."
        )

    parsed = pd.to_datetime(df["timestamp"], format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        # Retry flexible ISO parsing before rejecting malformed dates
        parsed_flex = pd.to_datetime(df["timestamp"], errors="coerce")
        if parsed_flex.isna().any():
            bad_samples = df.loc[parsed_flex.isna(), "timestamp"].head(5).tolist()
            raise DataValidationError(
                f"Invalid timestamp value(s) detected: {bad_samples}"
            )
        parsed = parsed_flex

    out = df.copy()
    out["timestamp"] = parsed.dt.normalize()
    return out


def _validate_buildings(
    df: pd.DataFrame,
    expected_buildings: dict[str, str],
) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    if out["building_id"].isna().any():
        raise DataValidationError("Found missing building_id values.")

    out["building_id"] = out["building_id"].astype(str).str.strip()
    unknown_ids = sorted(set(out["building_id"]) - set(expected_buildings))
    if unknown_ids:
        raise DataValidationError(
            f"Unknown building_id(s): {', '.join(unknown_ids)}. "
            f"Expected: {', '.join(sorted(expected_buildings))}."
        )

    backfilled = 0
    missing_name_mask = out["building_name"].isna() | (
        out["building_name"].astype(str).str.strip() == ""
    )
    if missing_name_mask.any():
        backfilled = int(missing_name_mask.sum())
        out.loc[missing_name_mask, "building_name"] = out.loc[
            missing_name_mask, "building_id"
        ].map(expected_buildings)

    out["building_name"] = out["building_name"].astype(str).str.strip()
    expected_names = out["building_id"].map(expected_buildings)
    mismatch_mask = out["building_name"] != expected_names
    if mismatch_mask.any():
        mismatches = (
            out.loc[mismatch_mask, ["building_id", "building_name"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise DataValidationError(
            f"building_name does not match config/buildings.json for: {mismatches}"
        )

    return out, backfilled


def _validate_energy_values(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    raw_series = out["energy_consumption_kwh"]
    non_null_mask = raw_series.notna()
    numeric_series = pd.to_numeric(raw_series, errors="coerce")

    coercion_failed = non_null_mask & numeric_series.isna()
    if coercion_failed.any():
        bad_vals = raw_series.loc[coercion_failed].head(5).tolist()
        raise DataValidationError(
            f"Non-numeric energy_consumption_kwh value(s): {bad_vals}"
        )

    finite_check = numeric_series.dropna()
    if not np.isfinite(finite_check.to_numpy(dtype=float)).all():
        raise DataValidationError(
            "Non-finite (inf/-inf) energy_consumption_kwh values are not allowed."
        )

    if (finite_check < 0).any():
        neg_vals = finite_check.loc[finite_check < 0].head(5).tolist()
        raise DataValidationError(
            f"Negative energy_consumption_kwh values are not allowed: {neg_vals}"
        )

    out["energy_consumption_kwh"] = numeric_series.astype(float)
    return out


def _handle_duplicates_and_missing(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    out = df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    dup_mask = out.duplicated(subset=["building_id", "timestamp"], keep="last")
    duplicates_detected = int(dup_mask.sum())
    if duplicates_detected > 0:
        out = out.loc[~dup_mask].reset_index(drop=True)

    missing_energy = int(out["energy_consumption_kwh"].isna().sum())
    imputed_count = 0
    if missing_energy > 0:
        filled_groups: list[pd.DataFrame] = []
        for bld_id, grp in out.groupby("building_id", sort=False):
            grp_sorted = grp.sort_values("timestamp").copy()
            if grp_sorted["energy_consumption_kwh"].notna().sum() == 0:
                raise DataValidationError(
                    f"Building {bld_id} has no valid energy_consumption_kwh readings."
                )
            grp_sorted["energy_consumption_kwh"] = (
                grp_sorted["energy_consumption_kwh"]
                .interpolate(method="linear", limit_direction="both")
                .round(2)
            )
            filled_groups.append(grp_sorted)
        out = pd.concat(filled_groups, ignore_index=True)
        imputed_count = missing_energy

    out = out.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    return out, duplicates_detected, imputed_count


def _check_daily_continuity(
    df: pd.DataFrame,
    strict_continuity: bool = False,
) -> tuple[bool, dict[str, list[str]]]:
    missing_by_building: dict[str, list[str]] = {}
    for bld_id, grp in df.groupby("building_id", sort=True):
        dates = grp["timestamp"].sort_values().drop_duplicates()
        full_range = pd.date_range(start=dates.min(), end=dates.max(), freq="D")
        missing_dates = full_range.difference(pd.DatetimeIndex(dates))
        if len(missing_dates) > 0:
            missing_by_building[str(bld_id)] = [
                ts.strftime("%Y-%m-%d") for ts in missing_dates
            ]

    is_consecutive = len(missing_by_building) == 0
    if strict_continuity and not is_consecutive:
        raise DataValidationError(
            f"Non-consecutive daily timestamps detected: {missing_by_building}"
        )
    return is_consecutive, missing_by_building


def preprocess_dataset(
    input_path: Path | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    config_path: Path | None = None,
    strict_continuity: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate, clean, sort, and persist the campus energy dataset."""
    resolved_input = input_path or resolve_default_input_path()
    resolved_config = config_path or settings.buildings_config_path

    if not resolved_input.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved_input}")

    raw_df = pd.read_csv(resolved_input)
    _validate_required_columns(raw_df)

    raw_row_count = int(len(raw_df))
    missing_detected = {
        col: int(raw_df[col].isna().sum()) for col in REQUIRED_COLUMNS
    }

    df = raw_df.loc[:, list(REQUIRED_COLUMNS)].copy()
    df = _validate_and_parse_timestamps(df)
    expected_buildings = _load_expected_buildings(resolved_config)
    df, backfilled_names = _validate_buildings(df, expected_buildings)
    df = _validate_energy_values(df)
    df, duplicates_removed, imputed_count = _handle_duplicates_and_missing(df)

    is_consecutive, missing_by_building = _check_daily_continuity(
        df,
        strict_continuity=strict_continuity,
    )

    is_synthetic = "synthetic" in resolved_input.name.lower()
    dataset_label = (
        "Synthetic Demonstration Dataset"
        if is_synthetic
        else f"Campus Energy Dataset ({resolved_input.name})"
    )

    export_df = df.copy()
    export_df["timestamp"] = export_df["timestamp"].dt.strftime("%Y-%m-%d")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False, encoding="utf-8")

    report = ValidationReport(
        input_path=str(resolved_input),
        output_path=str(output_path),
        is_synthetic_dataset=is_synthetic,
        dataset_label=dataset_label,
        raw_row_count=raw_row_count,
        cleaned_row_count=int(len(export_df)),
        building_count=int(export_df["building_id"].nunique()),
        date_start=str(export_df["timestamp"].min()),
        date_end=str(export_df["timestamp"].max()),
        missing_values_detected=missing_detected,
        missing_values_imputed=imputed_count,
        building_names_backfilled=backfilled_names,
        duplicates_detected=duplicates_removed,
        duplicates_removed=duplicates_removed,
        is_consecutive_daily=is_consecutive,
        missing_dates_by_building=missing_by_building,
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report.to_dict(), indent=2),
            encoding="utf-8",
        )

    return df, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and preprocess campus building energy consumption CSV."
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--strict-continuity", action="store_true")
    args = parser.parse_args()

    _, report = preprocess_dataset(
        input_path=args.input,
        output_path=args.output,
        report_path=args.report,
        strict_continuity=args.strict_continuity,
    )
    print(
        f"[{report.dataset_label}] Preprocessed {report.cleaned_row_count} rows "
        f"({report.building_count} buildings, {report.date_start} to {report.date_end}). "
        f"Consecutive daily: {report.is_consecutive_daily}. Saved to {report.output_path}."
    )


if __name__ == "__main__":
    main()

