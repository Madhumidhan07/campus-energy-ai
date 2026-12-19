"""Analytics aggregation service for daily, weekly, monthly, and peak consumption."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.database import fetch_active_dataset_meta, fetch_all_records_df
from backend.app.schemas import AnalyticsResponse, DatasetSourceInfo


def get_analytics_summary(db_path: Path | None = None) -> AnalyticsResponse:
    """Compute campus-wide daily, weekly, monthly, weekday/weekend, and peak analytics."""
    df = fetch_all_records_df(db_path)
    dataset_info = DatasetSourceInfo(**fetch_active_dataset_meta(db_path))

    if df.empty:
        return AnalyticsResponse(
            dataset=dataset_info,
            daily_summary=[],
            weekly_summary=[],
            monthly_summary=[],
            building_wise_consumption=[],
            weekday_vs_weekend={},
            peak_consumption={},
        )

    work = df.copy()
    work["date_str"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    work["year_month"] = work["timestamp"].dt.strftime("%Y-%m")
    iso_cal = work["timestamp"].dt.isocalendar()
    work["year_week"] = (
        iso_cal["year"].astype(str) + "-W" + iso_cal["week"].astype(str).str.zfill(2)
    )
    work["is_weekend"] = work["timestamp"].dt.day_of_week.isin([5, 6])

    # Daily campus totals
    daily_grp = (
        work.groupby("date_str", sort=True)["energy_consumption_kwh"]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
    daily_summary = [
        {
            "date": str(r["date_str"]),
            "total_kwh": round(float(r["sum"]), 2),
            "mean_per_building_kwh": round(float(r["mean"]), 2),
            "building_count": int(r["count"]),
        }
        for _, r in daily_grp.iterrows()
    ]

    # Weekly campus totals
    weekly_grp = (
        work.groupby("year_week", sort=True)
        .agg(
            total_kwh=("energy_consumption_kwh", "sum"),
            mean_reading_kwh=("energy_consumption_kwh", "mean"),
            week_start=("date_str", "min"),
            week_end=("date_str", "max"),
        )
        .reset_index()
    )
    weekly_summary = [
        {
            "year_week": str(r["year_week"]),
            "week_start": str(r["week_start"]),
            "week_end": str(r["week_end"]),
            "total_kwh": round(float(r["total_kwh"]), 2),
            "mean_reading_kwh": round(float(r["mean_reading_kwh"]), 2),
        }
        for _, r in weekly_grp.iterrows()
    ]

    # Monthly campus totals
    monthly_grp = (
        work.groupby("year_month", sort=True)["energy_consumption_kwh"]
        .agg(["sum", "mean", "max", "min"])
        .reset_index()
    )
    monthly_summary = [
        {
            "year_month": str(r["year_month"]),
            "total_kwh": round(float(r["sum"]), 2),
            "mean_reading_kwh": round(float(r["mean"]), 2),
            "max_reading_kwh": round(float(r["max"]), 2),
            "min_reading_kwh": round(float(r["min"]), 2),
        }
        for _, r in monthly_grp.iterrows()
    ]

    # Building-wise consumption
    bld_rows: list[dict[str, Any]] = []
    for bld_id, grp in work.groupby("building_id", sort=True):
        vals = grp["energy_consumption_kwh"]
        wd_mean = float(grp.loc[~grp["is_weekend"], "energy_consumption_kwh"].mean())
        we_mean = float(grp.loc[grp["is_weekend"], "energy_consumption_kwh"].mean())
        bld_rows.append(
            {
                "building_id": str(bld_id),
                "building_name": str(grp["building_name"].iloc[0]),
                "total_kwh": round(float(vals.sum()), 2),
                "mean_daily_kwh": round(float(vals.mean()), 2),
                "std_kwh": round(float(vals.std(ddof=1)), 2) if len(vals) > 1 else 0.0,
                "min_kwh": round(float(vals.min()), 2),
                "max_kwh": round(float(vals.max()), 2),
                "weekday_mean_kwh": round(wd_mean, 2),
                "weekend_mean_kwh": round(we_mean, 2),
            }
        )

    weekday_overall = float(work.loc[~work["is_weekend"], "energy_consumption_kwh"].mean())
    weekend_overall = float(work.loc[work["is_weekend"], "energy_consumption_kwh"].mean())
    weekday_vs_weekend = {
        "overall": {
            "weekday_mean_kwh": round(weekday_overall, 2),
            "weekend_mean_kwh": round(weekend_overall, 2),
            "weekend_vs_weekday_pct": round(
                ((weekend_overall - weekday_overall) / weekday_overall) * 100.0, 2
            )
            if weekday_overall > 0
            else 0.0,
        },
        "by_building": [
            {
                "building_id": b["building_id"],
                "building_name": b["building_name"],
                "weekday_mean_kwh": b["weekday_mean_kwh"],
                "weekend_mean_kwh": b["weekend_mean_kwh"],
            }
            for b in bld_rows
        ],
    }

    peak_day_row = daily_grp.loc[daily_grp["sum"].idxmax()]
    peak_reading_row = work.loc[work["energy_consumption_kwh"].idxmax()]
    peak_consumption = {
        "peak_campus_day": {
            "date": str(peak_day_row["date_str"]),
            "total_kwh": round(float(peak_day_row["sum"]), 2),
        },
        "peak_single_building_reading": {
            "date": str(peak_reading_row["date_str"]),
            "building_id": str(peak_reading_row["building_id"]),
            "building_name": str(peak_reading_row["building_name"]),
            "energy_consumption_kwh": round(
                float(peak_reading_row["energy_consumption_kwh"]), 2
            ),
        },
    }

    return AnalyticsResponse(
        dataset=dataset_info,
        daily_summary=daily_summary,
        weekly_summary=weekly_summary,
        monthly_summary=monthly_summary,
        building_wise_consumption=bld_rows,
        weekday_vs_weekend=weekday_vs_weekend,
        peak_consumption=peak_consumption,
    )

