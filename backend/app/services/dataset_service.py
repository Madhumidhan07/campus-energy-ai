"""Dataset upload validation, consistent retraining, and SQLite update service."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from backend.app.config import settings
from backend.app.database import replace_energy_records
from backend.app.schemas import DatasetSourceInfo, DatasetUploadResponse
from backend.app.utils import ModelArtifactManager, artifact_manager
from ml.preprocess import DataValidationError, preprocess_dataset
from ml.train import train_and_persist


class DatasetUploadError(ValueError):
    """Raised when an uploaded dataset fails size, format, or model-compatibility checks."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def process_dataset_upload(
    filename: str,
    content_bytes: bytes,
    is_synthetic: bool = False,
    db_path: Path | None = None,
    processed_csv_path: Path | None = None,
    models_dir: Path | None = None,
    config_path: Path | None = None,
    manager: ModelArtifactManager | None = None,
) -> DatasetUploadResponse:
    """Validate uploaded CSV in staging, retrain model, and atomically update active state.

    If any validation or retraining step fails, active processed data, SQLite records,
    and saved model artifacts remain completely untouched.
    """
    clean_filename = Path(filename or "uploaded.csv").name
    if not clean_filename.lower().endswith(".csv"):
        raise DatasetUploadError("Only .csv files are supported.", status_code=400)

    if not content_bytes:
        raise DatasetUploadError("Uploaded CSV file is empty.", status_code=400)

    if len(content_bytes) > settings.max_upload_bytes:
        raise DatasetUploadError(
            f"Uploaded file exceeds maximum allowed size of {settings.max_upload_mb} MB.",
            status_code=413,
        )

    try:
        content_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetUploadError(
            "Uploaded file must be UTF-8 encoded CSV text.",
            status_code=400,
        ) from exc

    target_processed = processed_csv_path or settings.processed_csv_path
    target_models_dir = models_dir or settings.models_dir
    target_config = config_path or settings.buildings_config_path
    mgr = manager or artifact_manager

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        staged_raw = tmp_path / clean_filename
        staged_processed = tmp_path / "processed_energy.csv"
        staged_report = tmp_path / "preprocessing_report.json"
        staged_models = tmp_path / "models"
        staged_actual_pred = tmp_path / "actual_vs_predicted.csv"
        staged_charts = staged_models / "evaluation_charts"

        staged_raw.write_bytes(content_bytes)

        try:
            cleaned_df, val_report = preprocess_dataset(
                input_path=staged_raw,
                output_path=staged_processed,
                report_path=staged_report,
                config_path=target_config,
                strict_continuity=False,
            )
        except DataValidationError as exc:
            raise DatasetUploadError(str(exc), status_code=422) from exc

        # Ensure sufficient history per building to compute lag_7 + chronological 80/20 split
        min_rows_per_bld = int(cleaned_df.groupby("building_id").size().min())
        if min_rows_per_bld < 14:
            raise DatasetUploadError(
                f"Each building must have at least 14 daily records to retrain the model "
                f"(minimum found: {min_rows_per_bld}). Active dataset and model were preserved.",
                status_code=422,
            )

        # Override synthetic label based on upload flag (unless filename explicitly marked synthetic)
        effective_synthetic = bool(is_synthetic or "synthetic" in clean_filename.lower())
        dataset_label = (
            f"Synthetic Demonstration Dataset ({clean_filename})"
            if effective_synthetic
            else f"Real Campus Dataset ({clean_filename})"
        )

        # Update staged preprocessing_report.json so staged training inherits exact label
        report_dict = val_report.to_dict()
        report_dict["is_synthetic_dataset"] = effective_synthetic
        report_dict["dataset_label"] = dataset_label
        staged_report.write_text(
            __import__("json").dumps(report_dict, indent=2),
            encoding="utf-8",
        )

        try:
            train_result = train_and_persist(
                processed_path=staged_processed,
                model_path=staged_models / "energy_model.joblib",
                feature_meta_path=staged_models / "feature_columns.json",
                model_meta_path=staged_models / "model_metadata.json",
                metrics_path=staged_models / "metrics.json",
                actual_vs_pred_path=staged_actual_pred,
                charts_dir=staged_charts,
            )
        except Exception as exc:
            raise DatasetUploadError(
                f"Model retraining failed on uploaded dataset: {exc}. "
                "Active dataset and model were preserved.",
                status_code=422,
            ) from exc

        # Promote staged artifacts atomically after validation + training succeeded
        target_processed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_processed, target_processed)
        shutil.copy2(staged_report, target_processed.parent / "preprocessing_report.json")
        if staged_actual_pred.is_file():
            shutil.copy2(staged_actual_pred, target_processed.parent / "actual_vs_predicted.csv")

        target_models_dir.mkdir(parents=True, exist_ok=True)
        for artifact_name in (
            "energy_model.joblib",
            "feature_columns.json",
            "model_metadata.json",
            "metrics.json",
        ):
            shutil.copy2(staged_models / artifact_name, target_models_dir / artifact_name)

        if staged_charts.is_dir():
            dest_charts = target_models_dir / "evaluation_charts"
            dest_charts.mkdir(parents=True, exist_ok=True)
            for chart_file in staged_charts.iterdir():
                if chart_file.is_file():
                    shutil.copy2(chart_file, dest_charts / chart_file.name)

        db_meta = replace_energy_records(
            df=cleaned_df,
            filename=clean_filename,
            is_synthetic=effective_synthetic,
            dataset_label=dataset_label,
            db_path=db_path,
            config_path=target_config,
        )

    mgr.invalidate()

    ov_rf = train_result["metrics"]["one_step_evaluation"]["overall"]["random_forest"]
    return DatasetUploadResponse(
        status="success",
        message=(
            f"Validated {db_meta['row_count']} records across {db_meta['building_count']} "
            f"buildings, updated SQLite database, and retrained Random Forest model."
        ),
        dataset=DatasetSourceInfo(**db_meta),
        validation_summary={
            "raw_row_count": val_report.raw_row_count,
            "cleaned_row_count": val_report.cleaned_row_count,
            "duplicates_removed": val_report.duplicates_removed,
            "missing_values_imputed": val_report.missing_values_imputed,
            "is_consecutive_daily": val_report.is_consecutive_daily,
        },
        retrained_metrics_summary={
            "mae": ov_rf.get("mae"),
            "rmse": ov_rf.get("rmse"),
            "r2": ov_rf.get("r2"),
            "mape_percent": ov_rf.get("mape_percent"),
        },
    )

