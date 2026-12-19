"""Utility helpers for model artifact caching, path safety, and error handling."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib

from backend.app.config import settings


class ModelArtifactMissingError(RuntimeError):
    """Raised when required trained model or evaluation artifacts are missing."""


class ModelArtifactManager:
    """Thread-safe mtime-aware loader for trusted local ML artifacts."""

    def __init__(
        self,
        model_path: Path | None = None,
        metrics_path: Path | None = None,
        feature_meta_path: Path | None = None,
        model_meta_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or settings.model_path
        self.metrics_path = metrics_path or settings.metrics_path
        self.feature_meta_path = feature_meta_path or settings.feature_meta_path
        self.model_meta_path = model_meta_path or settings.model_meta_path

        self._cached_model: Any = None
        self._cached_model_mtime: float | None = None
        self._cached_metrics: dict[str, Any] | None = None
        self._cached_metrics_mtime: float | None = None
        self._cached_model_meta: dict[str, Any] | None = None
        self._cached_feature_meta: dict[str, Any] | None = None

    def invalidate(self) -> None:
        """Clear cached artifacts so the next call reloads from disk."""
        self._cached_model = None
        self._cached_model_mtime = None
        self._cached_metrics = None
        self._cached_metrics_mtime = None
        self._cached_model_meta = None
        self._cached_feature_meta = None

    def get_model_and_metadata(self) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        """Load trained model pipeline and metadata, refreshing if file mtime changed."""
        if not self.model_path.is_file():
            raise ModelArtifactMissingError(
                f"Trained model artifact missing at {self.model_path}. "
                "Train the model first using: python -m ml.train"
            )

        mtime = self.model_path.stat().st_mtime
        if self._cached_model is None or self._cached_model_mtime != mtime:
            self._cached_model = joblib.load(io.BytesIO(self.model_path.read_bytes()))
            self._cached_model_mtime = mtime
            self._cached_feature_meta = (
                json.loads(self.feature_meta_path.read_text(encoding="utf-8"))
                if self.feature_meta_path.is_file()
                else {}
            )
            self._cached_model_meta = (
                json.loads(self.model_meta_path.read_text(encoding="utf-8"))
                if self.model_meta_path.is_file()
                else {}
            )

        return (
            self._cached_model,
            self._cached_feature_meta or {},
            self._cached_model_meta or {},
        )

    def get_metrics(self) -> dict[str, Any]:
        """Read evaluation metrics directly from models/metrics.json."""
        if not self.metrics_path.is_file():
            raise ModelArtifactMissingError(
                f"Evaluation metrics file missing at {self.metrics_path}. "
                "Run model training/evaluation first using: python -m ml.train"
            )
        mtime = self.metrics_path.stat().st_mtime
        if self._cached_metrics is None or self._cached_metrics_mtime != mtime:
            self._cached_metrics = json.loads(
                self.metrics_path.read_text(encoding="utf-8")
            )
            self._cached_metrics_mtime = mtime
        return self._cached_metrics

    def is_model_ready(self) -> bool:
        return self.model_path.is_file() and self.metrics_path.is_file()


artifact_manager = ModelArtifactManager()

