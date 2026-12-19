"""Application settings and building configuration loader."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(PROJECT_ROOT / "backend" / ".env", override=False)


def _resolve_path(env_key: str, default_relative: str) -> Path:
    raw = os.getenv(env_key, default_relative)
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class Settings:
    """Runtime configuration resolved from environment variables."""

    app_name: str = os.getenv(
        "APP_NAME",
        "Smart Energy Consumption Forecasting for Campus Buildings",
    )
    app_env: str = os.getenv("APP_ENV", "development")
    debug: bool = os.getenv("DEBUG", "true").strip().lower() == "true"
    public_demo_mode: bool = os.getenv(
        "PUBLIC_DEMO_MODE",
        "false",
    ).strip().lower() in {"1", "true", "yes"}
    backend_host: str = os.getenv("BACKEND_HOST", "127.0.0.1")
    backend_port: int = int(os.getenv("BACKEND_PORT", "8000"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )
    data_raw_path: Path = _resolve_path(
        "DATA_RAW_PATH",
        "data/raw/campus_energy_synthetic.csv",
    )
    data_processed_dir: Path = _resolve_path("DATA_PROCESSED_DIR", "data/processed")
    buildings_config_path: Path = _resolve_path(
        "BUILDINGS_CONFIG_PATH",
        "config/buildings.json",
    )
    models_dir: Path = _resolve_path("MODELS_DIR", "models")
    sqlite_db_path: Path = _resolve_path("SQLITE_DB_PATH", "data/campus_energy.db")
    train_split_ratio: float = float(os.getenv("TRAIN_SPLIT_RATIO", "0.8"))
    random_state: int = int(os.getenv("RANDOM_STATE", "42"))
    rf_n_estimators: int = int(os.getenv("RF_N_ESTIMATORS", "150"))
    rf_max_depth: int = int(os.getenv("RF_MAX_DEPTH", "12"))
    rf_n_jobs: int = int(os.getenv("RF_N_JOBS", "2"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def processed_csv_path(self) -> Path:
        return self.data_processed_dir / "processed_energy.csv"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "energy_model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "metrics.json"

    @property
    def feature_meta_path(self) -> Path:
        return self.models_dir / "feature_columns.json"

    @property
    def model_meta_path(self) -> Path:
        return self.models_dir / "model_metadata.json"


def load_buildings_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configurable campus building definitions from JSON."""
    path = config_path or Settings().buildings_config_path
    with path.open("r", encoding="utf-8") as fp:
        data: dict[str, Any] = json.load(fp)
    if "buildings" not in data or not isinstance(data["buildings"], list):
        raise ValueError(f"Invalid buildings configuration in {path}")
    return data


settings = Settings()

