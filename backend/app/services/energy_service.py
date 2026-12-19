"""Core energy data, dashboard, history, alert, and recommendation services."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.database import (
    fetch_active_dataset_meta,
    fetch_all_records_df,
    fetch_buildings,
)
from backend.app.schemas import (
    AlertItem,
    AlertsResponse,
    BuildingSummaryItem,
    BuildingsResponse,
    DashboardBuildingStat,
    DashboardResponse,
    DatasetSourceInfo,
    HistoryPoint,
    HistoryResponse,
    RecommendationItem,
    RecommendationsResponse,
)
from backend.app.utils import ModelArtifactManager, ModelArtifactMissingError, artifact_manager
from ml.predict import recursive_forecast_series


def _build_dataset_info(db_path: Path | None = None) -> DatasetSourceInfo:
    meta = fetch_active_dataset_meta(db_path)
    return DatasetSourceInfo(**meta)


def get_buildings_summary(db_path: Path | None = None) -> BuildingsResponse:
    """Return configured campus buildings enriched with historical consumption metrics."""
    buildings = fetch_buildings(db_path)
    df = fetch_all_records_df(db_path)
    dataset_info = _build_dataset_info(db_path)

    items: list[BuildingSummaryItem] = []
    for b in buildings:
        bld_id = b["building_id"]
        grp = df.loc[df["building_id"] == bld_id].sort_values("timestamp")
        if grp.empty:
            items.append(
                BuildingSummaryItem(
                    **b,
                    total_kwh=0.0,
                    mean_daily_kwh=0.0,
                    latest_date=None,
                    latest_kwh=None,
                    max_kwh=0.0,
                    min_kwh=0.0,
                    records=0,
                )
            )
        else:
            vals = grp["energy_consumption_kwh"]
            items.append(
                BuildingSummaryItem(
                    **b,
                    total_kwh=round(float(vals.sum()), 2),
                    mean_daily_kwh=round(float(vals.mean()), 2),
                    latest_date=pd.Timestamp(grp["timestamp"].iloc[-1]).strftime("%Y-%m-%d"),
                    latest_kwh=round(float(vals.iloc[-1]), 2),
                    max_kwh=round(float(vals.max()), 2),
                    min_kwh=round(float(vals.min()), 2),
                    records=int(len(grp)),
                )
            )

    return BuildingsResponse(
        building_count=len(items),
        dataset=dataset_info,
        buildings=items,
    )


def get_building_history(
    building_id: str,
    days: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path | None = None,
) -> HistoryResponse:
    """Return historical daily consumption for a validated campus building."""
    buildings = {b["building_id"]: b for b in fetch_buildings(db_path)}
    clean_id = building_id.strip()
    if clean_id not in buildings:
        raise KeyError(
            f"Unknown building_id={building_id!r}. Valid IDs: {sorted(buildings)}"
        )

    bld_meta = buildings[clean_id]
    df = fetch_all_records_df(db_path)
    grp = df.loc[df["building_id"] == clean_id].sort_values("timestamp").copy()

    if start_date:
        start_ts = pd.to_datetime(start_date, format="%Y-%m-%d", errors="raise")
        grp = grp.loc[grp["timestamp"] >= start_ts]
    if end_date:
        end_ts = pd.to_datetime(end_date, format="%Y-%m-%d", errors="raise")
        grp = grp.loc[grp["timestamp"] <= end_ts]
    if days is not None and days > 0:
        grp = grp.tail(days)

    dataset_info = _build_dataset_info(db_path)
    if grp.empty:
        return HistoryResponse(
            building_id=clean_id,
            building_name=bld_meta["building_name"],
            category=bld_meta["category"],
            floor_area_sqm=float(bld_meta["floor_area_sqm"]),
            alert_threshold_kwh=float(bld_meta["alert_threshold_kwh"]),
            record_count=0,
            date_start=None,
            date_end=None,
            mean_kwh=0.0,
            max_kwh=0.0,
            min_kwh=0.0,
            dataset=dataset_info,
            history=[],
        )

    history = [
        HistoryPoint(
            timestamp=pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d"),
            energy_consumption_kwh=round(float(row["energy_consumption_kwh"]), 2),
            day_of_week=int(pd.Timestamp(row["timestamp"]).day_of_week),
            is_weekend=bool(pd.Timestamp(row["timestamp"]).day_of_week in (5, 6)),
        )
        for _, row in grp.iterrows()
    ]
    vals = grp["energy_consumption_kwh"]

    return HistoryResponse(
        building_id=clean_id,
        building_name=bld_meta["building_name"],
        category=bld_meta["category"],
        floor_area_sqm=float(bld_meta["floor_area_sqm"]),
        alert_threshold_kwh=float(bld_meta["alert_threshold_kwh"]),
        record_count=len(history),
        date_start=history[0].timestamp,
        date_end=history[-1].timestamp,
        mean_kwh=round(float(vals.mean()), 2),
        max_kwh=round(float(vals.max()), 2),
        min_kwh=round(float(vals.min()), 2),
        dataset=dataset_info,
        history=history,
    )


def compute_alerts(
    db_path: Path | None = None,
    limit: int = 30,
    lookback_days: int = 60,
) -> AlertsResponse:
    """Detect high-consumption readings using transparent configured and 95th-percentile thresholds."""
    buildings = {b["building_id"]: b for b in fetch_buildings(db_path)}
    df = fetch_all_records_df(db_path)
    dataset_info = _build_dataset_info(db_path)

    methodology = (
        "High-severity alerts trigger when daily consumption exceeds the building's "
        "configured alert_threshold_kwh (config/buildings.json). Elevated alerts trigger "
        "within the latest lookback window when consumption exceeds the building's historical "
        "95th percentile (P95)."
    )

    if df.empty:
        return AlertsResponse(
            alert_count=0,
            dataset=dataset_info,
            threshold_methodology=methodology,
            alerts=[],
        )

    max_date = pd.Timestamp(df["timestamp"].max())
    recent_cutoff = max_date - pd.Timedelta(days=lookback_days)
    alerts: list[AlertItem] = []

    for bld_id, grp in df.groupby("building_id", sort=True):
        bld_meta = buildings.get(str(bld_id))
        if not bld_meta:
            continue
        configured_thresh = float(bld_meta["alert_threshold_kwh"])
        p95 = float(grp["energy_consumption_kwh"].quantile(0.95))

        recent = grp.loc[grp["timestamp"] >= recent_cutoff].sort_values(
            "timestamp", ascending=False
        )
        for _, row in recent.iterrows():
            val = float(row["energy_consumption_kwh"])
            date_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d")
            if val > configured_thresh:
                excess = val - configured_thresh
                alerts.append(
                    AlertItem(
                        building_id=str(bld_id),
                        building_name=bld_meta["building_name"],
                        date=date_str,
                        energy_consumption_kwh=round(val, 2),
                        threshold_kwh=round(configured_thresh, 2),
                        threshold_type="configured_building_limit",
                        excess_kwh=round(excess, 2),
                        excess_percent=round((excess / configured_thresh) * 100.0, 2),
                        severity="high",
                        message=(
                            f"{bld_meta['building_name']} reached {val:.2f} kWh on {date_str}, "
                            f"exceeding configured threshold ({configured_thresh:.2f} kWh) by {excess:.2f} kWh."
                        ),
                    )
                )
            elif val > p95:
                excess = val - p95
                alerts.append(
                    AlertItem(
                        building_id=str(bld_id),
                        building_name=bld_meta["building_name"],
                        date=date_str,
                        energy_consumption_kwh=round(val, 2),
                        threshold_kwh=round(p95, 2),
                        threshold_type="historical_95th_percentile",
                        excess_kwh=round(excess, 2),
                        excess_percent=round((excess / p95) * 100.0, 2) if p95 > 0 else 0.0,
                        severity="elevated",
                        message=(
                            f"{bld_meta['building_name']} recorded {val:.2f} kWh on {date_str}, "
                            f"above its historical 95th percentile ({p95:.2f} kWh)."
                        ),
                    )
                )

    alerts.sort(
        key=lambda a: (0 if a.severity == "high" else 1, a.date, a.excess_percent),
        reverse=False,
    )
    # Show highest severity first, newest dates first within severity
    alerts.sort(key=lambda a: a.date, reverse=True)
    alerts.sort(key=lambda a: 0 if a.severity == "high" else 1)
    limited = alerts[:limit]

    return AlertsResponse(
        alert_count=len(limited),
        dataset=dataset_info,
        threshold_methodology=methodology,
        alerts=limited,
    )


def compute_recommendations(db_path: Path | None = None) -> RecommendationsResponse:
    """Generate rule-based energy recommendations derived from observed consumption patterns."""
    buildings = {b["building_id"]: b for b in fetch_buildings(db_path)}
    df = fetch_all_records_df(db_path)
    dataset_info = _build_dataset_info(db_path)

    disclaimer = (
        "Recommendations are rule-based diagnostics derived from observed historical consumption "
        "patterns. No energy or cost savings are claimed until verified through post-implementation metering."
    )
    if df.empty:
        return RecommendationsResponse(
            recommendation_count=0,
            dataset=dataset_info,
            disclaimer=disclaimer,
            recommendations=[],
        )

    work = df.copy()
    work["is_weekend"] = work["timestamp"].dt.day_of_week.isin([5, 6])
    work["month"] = work["timestamp"].dt.month

    recs: list[RecommendationItem] = []
    for bld_id, grp in work.groupby("building_id", sort=True):
        meta = buildings.get(str(bld_id))
        if not meta:
            continue
        bld_name = meta["building_name"]
        category = meta["category"]
        area = max(float(meta["floor_area_sqm"]), 1.0)
        threshold = float(meta["alert_threshold_kwh"])

        mean_kwh = float(grp["energy_consumption_kwh"].mean())
        max_kwh = float(grp["energy_consumption_kwh"].max())
        weekday_mean = float(grp.loc[~grp["is_weekend"], "energy_consumption_kwh"].mean())
        weekend_mean = float(grp.loc[grp["is_weekend"], "energy_consumption_kwh"].mean())
        weekend_ratio = weekend_mean / weekday_mean if weekday_mean > 0 else 0.0
        intensity = mean_kwh / area
        threshold_breaches = int((grp["energy_consumption_kwh"] > threshold).sum())

        # Rule 1: Threshold breach frequency
        if threshold_breaches > 0:
            recs.append(
                RecommendationItem(
                    id=f"REC-{bld_id}-PEAK",
                    building_id=str(bld_id),
                    building_name=bld_name,
                    priority="high",
                    category="Peak Demand Management",
                    title=f"Mitigate peak loads exceeding {threshold:.0f} kWh in {bld_name}",
                    observation=(
                        f"{bld_name} exceeded its {threshold:.2f} kWh threshold on {threshold_breaches} day(s), "
                        f"reaching a peak of {max_kwh:.2f} kWh (mean {mean_kwh:.2f} kWh)."
                    ),
                    recommended_action=(
                        "Audit peak-hour HVAC chiller staging and stagger high-draw equipment startup "
                        "before mid-day tariff windows."
                    ),
                    note="Diagnostic recommendation only; measure savings after operational adjustment.",
                )
            )

        # Rule 2: Elevated weekend load in non-residential academic/office/lab buildings
        if category != "Residential" and weekend_ratio >= 0.40:
            recs.append(
                RecommendationItem(
                    id=f"REC-{bld_id}-WKND",
                    building_id=str(bld_id),
                    building_name=bld_name,
                    priority="high" if weekend_ratio >= 0.60 else "medium",
                    category="Weekend Schedule Optimization",
                    title=f"Review weekend base load in {bld_name}",
                    observation=(
                        f"Weekend mean consumption ({weekend_mean:.2f} kWh) is {weekend_ratio * 100:.1f}% "
                        f"of weekday mean ({weekday_mean:.2f} kWh)."
                    ),
                    recommended_action=(
                        "Verify BMS HVAC setback schedules, automated lighting timers, and idle workstation "
                        "shutdown policies during Saturday/Sunday low-occupancy hours."
                    ),
                    note="Diagnostic recommendation only; measure savings after operational adjustment.",
                )
            )

        # Rule 3: High energy intensity per square meter
        if intensity >= 0.18:
            recs.append(
                RecommendationItem(
                    id=f"REC-{bld_id}-EUI",
                    building_id=str(bld_id),
                    building_name=bld_name,
                    priority="medium",
                    category="Equipment Efficiency",
                    title=f"High energy intensity per sq.m in {bld_name}",
                    observation=(
                        f"Observed daily energy intensity is {intensity:.3f} kWh/m² "
                        f"({mean_kwh:.2f} kWh across {area:,.0f} m²)."
                    ),
                    recommended_action=(
                        "Inspect dedicated cooling/UPS power usage effectiveness and verify occupancy-based "
                        "zone controls."
                    ),
                    note="Diagnostic recommendation only; measure savings after operational adjustment.",
                )
            )

        # Rule 4: Residential weekend surge (Hostel)
        if category == "Residential" and weekend_ratio > 1.05:
            recs.append(
                RecommendationItem(
                    id=f"REC-{bld_id}-RES",
                    building_id=str(bld_id),
                    building_name=bld_name,
                    priority="medium",
                    category="Residential Load Balancing",
                    title=f"Weekend residential demand rise in {bld_name}",
                    observation=(
                        f"Weekend mean ({weekend_mean:.2f} kWh) is {(weekend_ratio - 1.0) * 100:.1f}% higher "
                        f"than weekday mean ({weekday_mean:.2f} kWh)."
                    ),
                    recommended_action=(
                        "Optimize solar/electric water-heating timers and corridor lighting dimming during "
                        "off-peak late-night hours."
                    ),
                    note="Diagnostic recommendation only; measure savings after operational adjustment.",
                )
            )

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    recs.sort(key=lambda r: (priority_rank[r.priority], r.building_id))

    return RecommendationsResponse(
        recommendation_count=len(recs),
        dataset=dataset_info,
        disclaimer=disclaimer,
        recommendations=recs,
    )


def get_dashboard_summary(
    db_path: Path | None = None,
    manager: ModelArtifactManager | None = None,
) -> DashboardResponse:
    """Aggregate campus-wide KPIs, building stats, tomorrow's forecast, and alerts."""
    mgr = manager or artifact_manager
    buildings = fetch_buildings(db_path)
    df = fetch_all_records_df(db_path)
    dataset_info = _build_dataset_info(db_path)

    if df.empty:
        return DashboardResponse(
            dataset=dataset_info,
            total_energy_consumption_kwh=0.0,
            building_count=len(buildings),
            latest_date="",
            latest_daily_consumption_kwh=0.0,
            tomorrow_forecast_date=None,
            tomorrow_forecast_kwh=None,
            model_ready=mgr.is_model_ready(),
            building_stats=[],
            recent_alerts=[],
        )

    latest_ts = pd.Timestamp(df["timestamp"].max())
    latest_date_str = latest_ts.strftime("%Y-%m-%d")
    total_consumption = round(float(df["energy_consumption_kwh"].sum()), 2)
    latest_daily_total = round(
        float(df.loc[df["timestamp"] == latest_ts, "energy_consumption_kwh"].sum()),
        2,
    )

    pipeline = None
    model_ready = mgr.is_model_ready()
    if model_ready:
        try:
            pipeline, _, _ = mgr.get_model_and_metadata()
        except ModelArtifactMissingError:
            model_ready = False

    tomorrow_str: str | None = (latest_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if model_ready else None
    tomorrow_total = 0.0 if model_ready else None

    building_stats: list[DashboardBuildingStat] = []
    for b in buildings:
        bld_id = b["building_id"]
        grp = df.loc[df["building_id"] == bld_id].sort_values("timestamp")
        if grp.empty:
            continue
        latest_val = round(float(grp["energy_consumption_kwh"].iloc[-1]), 2)
        thresh = float(b["alert_threshold_kwh"])

        bld_tomorrow: float | None = None
        if pipeline is not None and len(grp) >= 7:
            f_step = recursive_forecast_series(
                pipeline=pipeline,
                building_id=bld_id,
                history_df=grp,
                horizon_days=1,
            )
            bld_tomorrow = float(f_step[0]["predicted_kwh"])
            if tomorrow_total is not None:
                tomorrow_total += bld_tomorrow

        building_stats.append(
            DashboardBuildingStat(
                building_id=bld_id,
                building_name=b["building_name"],
                total_kwh=round(float(grp["energy_consumption_kwh"].sum()), 2),
                mean_daily_kwh=round(float(grp["energy_consumption_kwh"].mean()), 2),
                latest_kwh=latest_val,
                tomorrow_forecast_kwh=bld_tomorrow,
                alert_threshold_kwh=thresh,
                is_above_threshold=latest_val > thresh,
            )
        )

    alerts_res = compute_alerts(db_path=db_path, limit=6)

    return DashboardResponse(
        dataset=dataset_info,
        total_energy_consumption_kwh=total_consumption,
        building_count=len(buildings),
        latest_date=latest_date_str,
        latest_daily_consumption_kwh=latest_daily_total,
        tomorrow_forecast_date=tomorrow_str,
        tomorrow_forecast_kwh=round(tomorrow_total, 2) if tomorrow_total is not None else None,
        model_ready=model_ready,
        building_stats=building_stats,
        recent_alerts=alerts_res.alerts,
    )

