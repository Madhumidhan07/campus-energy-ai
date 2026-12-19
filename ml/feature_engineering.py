"""Feature engineering and leakage-safe chronological splitting for campus energy forecasting.

Computes per-building temporal features (day_of_week, month, is_weekend,
lag_1, lag_7, rolling_mean_7) with strict target-leakage prevention and
splits time-series records chronologically using a common date cutoff across
all buildings.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.preprocess import DEFAULT_OUTPUT_PATH

CATEGORICAL_FEATURES: list[str] = ["building_id"]
NUMERIC_FEATURES: list[str] = [
    "day_of_week",
    "month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
]
MODEL_FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN: str = "energy_consumption_kwh"


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, lag, and shifted rolling features per building.

    Rolling features are shifted by 1 day before computing the 7-day window so
    that row ``t`` only observes historical values ``t-7 .. t-1`` and never
    leaks target ``y[t]``. Initial rows lacking full 7-day history are dropped.
    """
    required = {"timestamp", "building_id", "building_name", TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {sorted(missing)}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.normalize()
    work = work.sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    featured_groups: list[pd.DataFrame] = []
    for _, grp in work.groupby("building_id", sort=True):
        g = grp.sort_values("timestamp").copy()
        g["day_of_week"] = g["timestamp"].dt.day_of_week.astype(int)
        g["month"] = g["timestamp"].dt.month.astype(int)
        g["is_weekend"] = g["day_of_week"].isin([5, 6]).astype(int)

        # Calculate lags and shifted rolling mean strictly within this building
        g["lag_1"] = g[TARGET_COLUMN].shift(1)
        g["lag_7"] = g[TARGET_COLUMN].shift(7)
        g["rolling_mean_7"] = (
            g[TARGET_COLUMN].shift(1).rolling(window=7, min_periods=7).mean()
        )
        featured_groups.append(g)

    featured = pd.concat(featured_groups, ignore_index=True)
    featured = featured.dropna(subset=MODEL_FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    featured = featured.sort_values(["timestamp", "building_id"]).reset_index(drop=True)
    return featured


def build_feature_dataset(
    processed_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load preprocessed energy CSV and build the feature-engineered DataFrame."""
    if not processed_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run ml.preprocess first."
        )
    df = pd.read_csv(processed_path)
    return create_features(df)


def chronological_train_test_split(
    featured_df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split featured records chronologically using a common date cutoff across buildings.

    No random shuffling is applied. Every building shares the same cutoff date
    such that ``train_df['timestamp'] < cutoff_date <= test_df['timestamp']``.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}")

    unique_dates = pd.DatetimeIndex(sorted(featured_df["timestamp"].unique()))
    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 distinct dates for chronological train-test split.")

    split_idx = int(len(unique_dates) * train_ratio)
    split_idx = max(1, min(split_idx, len(unique_dates) - 1))
    cutoff_date = pd.Timestamp(unique_dates[split_idx])

    train_df = (
        featured_df.loc[featured_df["timestamp"] < cutoff_date]
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )
    test_df = (
        featured_df.loc[featured_df["timestamp"] >= cutoff_date]
        .sort_values(["building_id", "timestamp"])
        .reset_index(drop=True)
    )
    return train_df, test_df, cutoff_date

