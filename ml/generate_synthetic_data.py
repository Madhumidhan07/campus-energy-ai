"""Synthetic campus energy dataset generator for demonstration purposes.

Generates 365 days of daily electricity consumption (kWh) across the six
configurable campus buildings defined in ``config/buildings.json`` (2,190 rows).
The resulting CSV is clearly labelled as synthetic demonstration data and follows
the exact schema required for real campus meter data:
    timestamp, building_id, building_name, energy_consumption_kwh
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "buildings.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "campus_energy_synthetic.csv"

REQUIRED_COLUMNS = [
    "timestamp",
    "building_id",
    "building_name",
    "energy_consumption_kwh",
]


def _seasonal_multiplier(month: int, summer_boost: float, winter_boost: float) -> float:
    """Compute smooth seasonal HVAC/lighting multiplier for a calendar month."""
    if month in (4, 5, 6):
        # Peak cooling season
        weights = {4: 0.65, 5: 1.0, 6: 0.85}
        return 1.0 + (summer_boost - 1.0) * weights[month]
    if month in (12, 1, 2):
        # Winter / exam-season lighting and heating load
        weights = {12: 0.85, 1: 1.0, 2: 0.6}
        return 1.0 + (winter_boost - 1.0) * weights[month]
    if month in (7, 8):
        # Moderate monsoon/summer break transition
        return 0.94
    return 1.02


def _day_of_week_multiplier(day_of_week: int, weekend_factor: float, building_id: str) -> float:
    """Return realistic weekday/weekend profile by building type."""
    if day_of_week == 5:  # Saturday
        if building_id == "BLD-03":  # Library open on Saturdays
            return min(1.0, weekend_factor + 0.14)
        return weekend_factor + (1.0 - weekend_factor) * 0.18
    if day_of_week == 6:  # Sunday
        return weekend_factor
    if day_of_week == 0:  # Monday startup surge
        return 1.03
    if day_of_week == 4:  # Friday slightly lighter afternoon load
        return 0.97
    return 1.0


def generate_synthetic_dataset(
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    days: int = 365,
    end_date: str = "2026-12-17",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible synthetic daily energy dataset for campus buildings."""
    with config_path.open("r", encoding="utf-8") as fp:
        config = json.load(fp)

    buildings = config["buildings"]
    if len(buildings) != 6:
        raise ValueError(f"Expected 6 configured buildings, found {len(buildings)}")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end_date, periods=days, freq="D")

    records: list[dict[str, object]] = []
    for b_idx, bld in enumerate(buildings):
        building_id = str(bld["building_id"])
        building_name = str(bld["building_name"])
        base_load = float(bld["base_load_kwh"])
        weekend_factor = float(bld["weekend_factor"])
        summer_boost = float(bld["summer_boost"])
        winter_boost = float(bld["winter_boost"])

        prev_deviation = 0.0
        # Slight long-term drift across the academic year + sinusoidal weather wave
        for day_idx, ts in enumerate(dates):
            month = int(ts.month)
            dow = int(ts.day_of_week)

            seasonal = _seasonal_multiplier(month, summer_boost, winter_boost)
            weekly = _day_of_week_multiplier(dow, weekend_factor, building_id)
            annual_wave = 1.0 + 0.04 * np.sin(2.0 * np.pi * (day_idx + b_idx * 17) / 365.0)

            expected = base_load * seasonal * weekly * annual_wave
            # Autoregressive persistence + building-scaled noise for realistic lag signal
            noise = float(rng.normal(loc=0.0, scale=base_load * 0.045))
            prev_deviation = 0.42 * prev_deviation + noise
            consumption = max(50.0, expected + prev_deviation)

            records.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d"),
                    "building_id": building_id,
                    "building_name": building_name,
                    "energy_consumption_kwh": round(consumption, 2),
                }
            )

    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)
    df = df.sort_values(["timestamp", "building_id"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 365-day synthetic campus building energy consumption dataset."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--end-date", type=str, default="2026-12-17")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_synthetic_dataset(
        config_path=args.config,
        output_path=args.output,
        days=args.days,
        end_date=args.end_date,
        seed=args.seed,
    )
    print(
        f"Generated SYNTHETIC dataset at {args.output} "
        f"with {len(df)} rows across {df['building_id'].nunique()} buildings "
        f"({df['timestamp'].min()} to {df['timestamp'].max()})."
    )


if __name__ == "__main__":
    main()

