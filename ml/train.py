"""Training pipeline for the Campus Energy Consumption Random Forest model.

Fits a leakage-safe scikit-learn Pipeline (OneHotEncoder + RandomForestRegressor)
using only the chronological 80% training split, persists the trained pipeline,
feature metadata, and training configuration, and triggers full evaluation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.app.config import settings
from ml.evaluate import (
    DEFAULT_ACTUAL_VS_PRED_PATH,
    DEFAULT_EVAL_CHARTS_DIR,
    DEFAULT_METRICS_PATH,
    evaluate_model,
)
from ml.feature_engineering import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_feature_dataset,
    chronological_train_test_split,
)
from ml.predict import (
    DEFAULT_FEATURE_META_PATH,
    DEFAULT_MODEL_META_PATH,
    DEFAULT_MODEL_PATH,
)
from ml.preprocess import DEFAULT_OUTPUT_PATH


def build_training_pipeline(
    n_estimators: int = settings.rf_n_estimators,
    max_depth: int = settings.rf_max_depth,
    random_state: int = settings.random_state,
    n_jobs: int = settings.rf_n_jobs,
) -> Pipeline:
    """Create the scikit-learn preprocessing and RandomForestRegressor pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def train_and_persist(
    processed_path: Path = DEFAULT_OUTPUT_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_meta_path: Path = DEFAULT_FEATURE_META_PATH,
    model_meta_path: Path = DEFAULT_MODEL_META_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    actual_vs_pred_path: Path = DEFAULT_ACTUAL_VS_PRED_PATH,
    charts_dir: Path = DEFAULT_EVAL_CHARTS_DIR,
    train_ratio: float = settings.train_split_ratio,
    n_estimators: int = settings.rf_n_estimators,
    max_depth: int = settings.rf_max_depth,
    random_state: int = settings.random_state,
    n_jobs: int = settings.rf_n_jobs,
) -> dict[str, Any]:
    """Train the Random Forest model chronologically, save artifacts, and evaluate."""
    full_history_df = pd.read_csv(processed_path)
    featured_df = build_feature_dataset(processed_path)

    train_df, test_df, cutoff_date = chronological_train_test_split(
        featured_df,
        train_ratio=train_ratio,
    )

    pipeline = build_training_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    # Fit preprocessing encoder and Random Forest strictly on training records
    pipeline.fit(train_df[MODEL_FEATURE_COLUMNS], train_df[TARGET_COLUMN])

    is_synthetic = True
    pre_report_path = processed_path.parent / "preprocessing_report.json"
    if pre_report_path.is_file():
        pre_report = json.loads(pre_report_path.read_text(encoding="utf-8"))
        is_synthetic = bool(pre_report.get("is_synthetic_dataset", True))

    dataset_label = (
        "SYNTHETIC DEMONSTRATION RESULTS (365-day synthetic campus dataset)"
        if is_synthetic
        else "Campus Energy Dataset"
    )

    encoder: OneHotEncoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    encoded_building_cols = [f"building_id_{cat}" for cat in encoder.categories_[0].tolist()]
    transformed_feature_names = [
        str(name).replace("cat__", "").replace("num__", "")
        for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]

    feature_metadata = {
        "target_column": TARGET_COLUMN,
        "raw_feature_columns": MODEL_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "encoded_building_columns": encoded_building_cols,
        "transformed_feature_names": transformed_feature_names,
        "building_categories": encoder.categories_[0].tolist(),
        "lag_definitions": {
            "lag_1": "Prior 1-day consumption per building_id",
            "lag_7": "Prior 7-day consumption per building_id",
            "rolling_mean_7": "7-day rolling mean shifted by 1 day per building_id (t-7..t-1)",
        },
        "leakage_prevention": (
            "Lags and rolling means computed per building_id with shift(1); "
            "OneHotEncoder fit exclusively on chronological training split."
        ),
    }

    model_metadata = {
        "model_type": "RandomForestRegressor",
        "is_synthetic_dataset": is_synthetic,
        "dataset_label": dataset_label,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "processed_dataset_path": str(processed_path),
        "train_split_ratio": train_ratio,
        "common_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "train_date_start": pd.Timestamp(train_df["timestamp"].min()).strftime("%Y-%m-%d"),
        "train_date_end": pd.Timestamp(train_df["timestamp"].max()).strftime("%Y-%m-%d"),
        "test_date_start": pd.Timestamp(test_df["timestamp"].min()).strftime("%Y-%m-%d"),
        "test_date_end": pd.Timestamp(test_df["timestamp"].max()).strftime("%Y-%m-%d"),
        "train_record_count": int(len(train_df)),
        "test_record_count": int(len(test_df)),
        "dropped_initial_lag_rows": int(len(full_history_df) - len(featured_df)),
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": 2,
            "random_state": random_state,
            "n_jobs": n_jobs,
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_model_path = model_path.with_suffix(".joblib.tmp")
    joblib.dump(pipeline, tmp_model_path, compress=1)
    tmp_model_path.replace(model_path)
    feature_meta_path.write_text(json.dumps(feature_metadata, indent=2), encoding="utf-8")
    model_meta_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    metrics_payload = evaluate_model(
        pipeline=pipeline,
        test_df=test_df,
        full_history_df=full_history_df,
        cutoff_date=cutoff_date,
        model_metadata=model_metadata,
        metrics_path=metrics_path,
        actual_vs_pred_path=actual_vs_pred_path,
        charts_dir=charts_dir,
    )

    return {
        "model_path": str(model_path),
        "feature_meta_path": str(feature_meta_path),
        "model_meta_path": str(model_meta_path),
        "metrics_path": str(metrics_path),
        "model_metadata": model_metadata,
        "metrics": metrics_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Random Forest model for campus building energy forecasting."
    )
    parser.add_argument("--processed", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--train-ratio", type=float, default=settings.train_split_ratio)
    parser.add_argument("--n-estimators", type=int, default=settings.rf_n_estimators)
    parser.add_argument("--max-depth", type=int, default=settings.rf_max_depth)
    parser.add_argument("--random-state", type=int, default=settings.random_state)
    parser.add_argument("--n-jobs", type=int, default=settings.rf_n_jobs)
    args = parser.parse_args()

    result = train_and_persist(
        processed_path=args.processed,
        model_path=args.model,
        train_ratio=args.train_ratio,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    meta = result["model_metadata"]
    ov = result["metrics"]["one_step_evaluation"]["overall"]
    print(
        f"[{meta['dataset_label']}] Trained RandomForestRegressor on {meta['train_record_count']} rows "
        f"({meta['train_date_start']} to {meta['train_date_end']}); cutoff={meta['common_cutoff_date']}; "
        f"tested on {meta['test_record_count']} rows ({meta['test_date_start']} to {meta['test_date_end']})."
    )
    print(
        f"One-step RF MAE={ov['random_forest']['mae']:.2f}, "
        f"RMSE={ov['random_forest']['rmse']:.2f}, R2={ov['random_forest']['r2']:.4f}, "
        f"MAPE={ov['random_forest']['mape_percent']:.2f}% | "
        f"Persistence MAE={ov['persistence_baseline']['mae']:.2f}."
    )


if __name__ == "__main__":
    main()

