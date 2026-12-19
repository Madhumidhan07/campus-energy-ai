"""Pydantic v2 request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetSourceInfo(BaseModel):
    filename: str
    is_synthetic: bool
    dataset_label: str
    row_count: int
    building_count: int
    date_start: str | None = None
    date_end: str | None = None
    uploaded_at_utc: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database_ready: bool
    record_count: int
    model_ready: bool
    dataset: DatasetSourceInfo


class BuildingSummaryItem(BaseModel):
    building_id: str
    building_name: str
    category: str
    floor_area_sqm: float
    base_load_kwh: float
    alert_threshold_kwh: float
    description: str
    total_kwh: float
    mean_daily_kwh: float
    latest_date: str | None = None
    latest_kwh: float | None = None
    max_kwh: float
    min_kwh: float
    records: int


class BuildingsResponse(BaseModel):
    building_count: int
    dataset: DatasetSourceInfo
    buildings: list[BuildingSummaryItem]


class AlertItem(BaseModel):
    building_id: str
    building_name: str
    date: str
    energy_consumption_kwh: float
    threshold_kwh: float
    threshold_type: str
    excess_kwh: float
    excess_percent: float
    severity: Literal["high", "elevated"]
    message: str


class AlertsResponse(BaseModel):
    alert_count: int
    dataset: DatasetSourceInfo
    threshold_methodology: str
    alerts: list[AlertItem]


class RecommendationItem(BaseModel):
    id: str
    building_id: str
    building_name: str
    priority: Literal["high", "medium", "low"]
    category: str
    title: str
    observation: str
    recommended_action: str
    note: str


class RecommendationsResponse(BaseModel):
    recommendation_count: int
    dataset: DatasetSourceInfo
    disclaimer: str
    recommendations: list[RecommendationItem]


class DashboardBuildingStat(BaseModel):
    building_id: str
    building_name: str
    total_kwh: float
    mean_daily_kwh: float
    latest_kwh: float
    tomorrow_forecast_kwh: float | None = None
    alert_threshold_kwh: float
    is_above_threshold: bool


class DashboardResponse(BaseModel):
    dataset: DatasetSourceInfo
    total_energy_consumption_kwh: float
    building_count: int
    latest_date: str
    latest_daily_consumption_kwh: float
    tomorrow_forecast_date: str | None = None
    tomorrow_forecast_kwh: float | None = None
    model_ready: bool
    building_stats: list[DashboardBuildingStat]
    recent_alerts: list[AlertItem]


class HistoryPoint(BaseModel):
    timestamp: str
    energy_consumption_kwh: float
    day_of_week: int
    is_weekend: bool


class HistoryResponse(BaseModel):
    building_id: str
    building_name: str
    category: str
    floor_area_sqm: float
    alert_threshold_kwh: float
    record_count: int
    date_start: str | None = None
    date_end: str | None = None
    mean_kwh: float
    max_kwh: float
    min_kwh: float
    dataset: DatasetSourceInfo
    history: list[HistoryPoint]


class ForecastRequest(BaseModel):
    building_id: str = Field(..., min_length=1, max_length=32, examples=["BLD-01"])
    forecast_days: Literal[1, 7, 30] = Field(..., examples=[7])


class ForecastPoint(BaseModel):
    date: str
    predicted_kwh: float
    day_of_week: int
    is_weekend: bool


class ForecastModelInfo(BaseModel):
    model_type: str
    forecast_method: str
    trained_at_utc: str | None = None
    common_cutoff_date: str | None = None
    one_step_mae_kwh: float | None = None
    one_step_r2: float | None = None


class ForecastResponse(BaseModel):
    building_id: str
    building_name: str
    forecast_days: int
    is_synthetic_dataset: bool
    dataset_label: str
    last_observed_date: str
    forecast_start_date: str
    forecast_end_date: str
    total_predicted_kwh: float
    average_daily_kwh: float
    model_info: ForecastModelInfo
    forecasts: list[ForecastPoint]


class AnalyticsResponse(BaseModel):
    dataset: DatasetSourceInfo
    daily_summary: list[dict[str, Any]]
    weekly_summary: list[dict[str, Any]]
    monthly_summary: list[dict[str, Any]]
    building_wise_consumption: list[dict[str, Any]]
    weekday_vs_weekend: dict[str, Any]
    peak_consumption: dict[str, Any]


class ModelMetricsResponse(BaseModel):
    is_synthetic_dataset: bool
    dataset_label: str
    model_type: str
    baseline_type: str
    test_cutoff_date: str
    test_date_start: str
    test_date_end: str
    test_record_count: int
    one_step_evaluation: dict[str, Any]
    recursive_backtesting: dict[str, Any]
    feature_importances: list[dict[str, Any]]


class DatasetUploadResponse(BaseModel):
    status: str
    message: str
    dataset: DatasetSourceInfo
    validation_summary: dict[str, Any]
    retrained_metrics_summary: dict[str, Any]

