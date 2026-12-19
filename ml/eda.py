"""Exploratory Data Analysis (EDA) and chart generation for campus energy data.

Computes descriptive statistics, building-wise summaries, monthly trends,
weekday vs. weekend comparisons, distribution statistics, and IQR/Z-score
outlier flags (preserving all valid high-consumption readings). Saves JSON/Markdown
reports and all six EDA visualizations as both PNG images and interactive Plotly HTML.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

from backend.app.config import load_buildings_config, settings
from ml.preprocess import DEFAULT_OUTPUT_PATH

DEFAULT_EDA_DIR = settings.data_processed_dir / "eda_charts"
DEFAULT_SUMMARY_JSON = settings.data_processed_dir / "eda_summary.json"
DEFAULT_REPORT_MD = settings.data_processed_dir / "eda_report.md"

BUILDING_COLORS: dict[str, str] = {
    "BLD-01": "#2563eb",
    "BLD-02": "#0d9488",
    "BLD-03": "#7c3aed",
    "BLD-04": "#ea580c",
    "BLD-05": "#db2777",
    "BLD-06": "#ca8a04",
}


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_canvas(
    title: str,
    subtitle: str,
    width: int = 1200,
    height: int = 680,
) -> tuple[Image.Image, ImageDraw.ImageDraw, tuple[int, int, int, int]]:
    img = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(22)
    sub_font = _load_font(14)

    draw.text((64, 22), title, fill="#0f172a", font=title_font)
    draw.text((64, 52), subtitle, fill="#475569", font=sub_font)
    plot_box = (86, 94, width - 48, height - 96)
    draw.rectangle(plot_box, outline="#cbd5e1", width=1)
    return img, draw, plot_box


def _draw_y_grid(
    draw: ImageDraw.ImageDraw,
    plot_box: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    ticks: int = 5,
    unit: str = "",
) -> None:
    x0, y0, x1, y1 = plot_box
    tick_font = _load_font(12)
    span = max(y_max - y_min, 1e-6)
    for i in range(ticks + 1):
        frac = i / ticks
        y_px = int(y1 - frac * (y1 - y0))
        val = y_min + frac * span
        draw.line([(x0, y_px), (x1, y_px)], fill="#e2e8f0", width=1)
        label = f"{val:,.0f}{unit}"
        draw.text((12, y_px - 7), label, fill="#475569", font=tick_font)
    draw.line([(x0, y0), (x0, y1)], fill="#334155", width=2)
    draw.line([(x0, y1), (x1, y1)], fill="#334155", width=2)


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    items: list[tuple[str, str]],
    start_x: int,
    y: int,
) -> None:
    font = _load_font(13)
    cx = start_x
    for label, color in items:
        draw.rectangle([cx, y + 2, cx + 14, y + 14], fill=color)
        draw.text((cx + 20, y), label, fill="#1e293b", font=font)
        cx += max(120, len(label) * 8 + 38)


def load_processed_data(
    processed_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load preprocessed CSV and attach calendar helper columns."""
    if not processed_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run ml.preprocess first."
        )
    df = pd.read_csv(processed_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d")
    df = df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month
    df["year_month"] = df["timestamp"].dt.strftime("%Y-%m")
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    return df


def compute_eda_summary(
    df: pd.DataFrame,
    config_path: Path | None = None,
    is_synthetic: bool = True,
) -> dict[str, Any]:
    """Compute descriptive statistics, summaries, and outlier flags."""
    bld_cfg = load_buildings_config(config_path or settings.buildings_config_path)
    area_map = {
        str(b["building_id"]): float(b["floor_area_sqm"])
        for b in bld_cfg["buildings"]
    }

    s = df["energy_consumption_kwh"]
    overall_stats = {
        "total_records": int(len(df)),
        "building_count": int(df["building_id"].nunique()),
        "days_covered": int(df["timestamp"].nunique()),
        "date_start": df["timestamp"].min().strftime("%Y-%m-%d"),
        "date_end": df["timestamp"].max().strftime("%Y-%m-%d"),
        "total_consumption_kwh": round(float(s.sum()), 2),
        "mean_kwh": round(float(s.mean()), 2),
        "std_kwh": round(float(s.std(ddof=1)), 2),
        "min_kwh": round(float(s.min()), 2),
        "q25_kwh": round(float(s.quantile(0.25)), 2),
        "median_kwh": round(float(s.median()), 2),
        "q75_kwh": round(float(s.quantile(0.75)), 2),
        "max_kwh": round(float(s.max()), 2),
    }

    building_summaries: list[dict[str, Any]] = []
    outlier_summaries: list[dict[str, Any]] = []

    for bld_id, grp in df.groupby("building_id", sort=True):
        vals = grp["energy_consumption_kwh"]
        bld_name = str(grp["building_name"].iloc[0])
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        iqr_outliers = grp[(vals < lower_fence) | (vals > upper_fence)]
        mean_val = float(vals.mean())
        std_val = float(vals.std(ddof=1))
        z_outliers = (
            grp[((vals - mean_val).abs() / std_val) > 3.0]
            if std_val > 0
            else grp.iloc[0:0]
        )

        weekday_mean = float(grp.loc[~grp["is_weekend"], "energy_consumption_kwh"].mean())
        weekend_mean = float(grp.loc[grp["is_weekend"], "energy_consumption_kwh"].mean())
        weekend_diff_pct = (
            ((weekend_mean - weekday_mean) / weekday_mean) * 100.0
            if weekday_mean > 0
            else 0.0
        )
        area_sqm = area_map.get(str(bld_id), 1.0)

        building_summaries.append(
            {
                "building_id": str(bld_id),
                "building_name": bld_name,
                "records": int(len(grp)),
                "floor_area_sqm": area_sqm,
                "total_kwh": round(float(vals.sum()), 2),
                "mean_kwh": round(mean_val, 2),
                "std_kwh": round(std_val, 2),
                "min_kwh": round(float(vals.min()), 2),
                "q25_kwh": round(q1, 2),
                "median_kwh": round(float(vals.median()), 2),
                "q75_kwh": round(q3, 2),
                "max_kwh": round(float(vals.max()), 2),
                "mean_kwh_per_sqm": round(mean_val / area_sqm, 4),
                "weekday_mean_kwh": round(weekday_mean, 2),
                "weekend_mean_kwh": round(weekend_mean, 2),
                "weekend_vs_weekday_pct": round(weekend_diff_pct, 2),
            }
        )

        outlier_summaries.append(
            {
                "building_id": str(bld_id),
                "building_name": bld_name,
                "q1_kwh": round(q1, 2),
                "q3_kwh": round(q3, 2),
                "iqr_kwh": round(iqr, 2),
                "lower_fence_kwh": round(lower_fence, 2),
                "upper_fence_kwh": round(upper_fence, 2),
                "iqr_outlier_count": int(len(iqr_outliers)),
                "zscore_outlier_count": int(len(z_outliers)),
                "flagged_readings_sample": [
                    {
                        "timestamp": row["timestamp"].strftime("%Y-%m-%d"),
                        "energy_consumption_kwh": round(float(row["energy_consumption_kwh"]), 2),
                    }
                    for _, row in iqr_outliers.head(5).iterrows()
                ],
                "action_taken": "Flagged for inspection only; all valid readings retained.",
            }
        )

    monthly_df = (
        df.groupby("year_month", sort=True)["energy_consumption_kwh"]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
    monthly_summary = [
        {
            "year_month": str(row["year_month"]),
            "total_kwh": round(float(row["sum"]), 2),
            "mean_daily_per_building_kwh": round(float(row["mean"]), 2),
            "records": int(row["count"]),
        }
        for _, row in monthly_df.iterrows()
    ]

    weekday_overall = float(df.loc[~df["is_weekend"], "energy_consumption_kwh"].mean())
    weekend_overall = float(df.loc[df["is_weekend"], "energy_consumption_kwh"].mean())

    return {
        "is_synthetic_dataset": is_synthetic,
        "dataset_label": (
            "SYNTHETIC DEMONSTRATION DATASET (365 days, 6 campus buildings)"
            if is_synthetic
            else "Campus Energy Dataset"
        ),
        "overall_statistics": overall_stats,
        "weekday_vs_weekend_overall": {
            "weekday_mean_kwh": round(weekday_overall, 2),
            "weekend_mean_kwh": round(weekend_overall, 2),
            "weekend_vs_weekday_pct": round(
                ((weekend_overall - weekday_overall) / weekday_overall) * 100.0, 2
            ),
        },
        "building_summaries": building_summaries,
        "monthly_summary": monthly_summary,
        "outlier_analysis": outlier_summaries,
    }


def _build_plotly_figures(df: pd.DataFrame, summary: dict[str, Any]) -> dict[str, go.Figure]:
    subtitle = summary["dataset_label"]
    figs: dict[str, go.Figure] = {}

    # 1. Daily energy consumption trends
    fig1 = go.Figure()
    for bld_id, grp in df.groupby("building_id", sort=True):
        fig1.add_trace(
            go.Scatter(
                x=grp["timestamp"],
                y=grp["energy_consumption_kwh"],
                mode="lines",
                name=f"{bld_id} {grp['building_name'].iloc[0]}",
                line={"color": BUILDING_COLORS.get(str(bld_id), "#2563eb"), "width": 1.8},
            )
        )
    fig1.update_layout(
        title=f"Daily Energy Consumption Trends ({subtitle})",
        xaxis_title="Date",
        yaxis_title="Energy Consumption (kWh)",
        template="plotly_white",
    )
    figs["01_daily_consumption_trends"] = fig1

    # 2. Building-wise energy consumption
    bld_df = pd.DataFrame(summary["building_summaries"])
    fig2 = go.Figure(
        data=[
            go.Bar(
                x=bld_df["building_name"],
                y=bld_df["mean_kwh"],
                marker_color=[BUILDING_COLORS.get(b, "#2563eb") for b in bld_df["building_id"]],
                text=bld_df["mean_kwh"],
                textposition="outside",
            )
        ]
    )
    fig2.update_layout(
        title=f"Building-Wise Mean Daily Consumption ({subtitle})",
        xaxis_title="Campus Building",
        yaxis_title="Mean Daily Consumption (kWh)",
        template="plotly_white",
    )
    figs["02_building_wise_consumption"] = fig2

    # 3. Monthly energy consumption
    mon_df = pd.DataFrame(summary["monthly_summary"])
    fig3 = go.Figure(
        data=[
            go.Bar(
                x=mon_df["year_month"],
                y=mon_df["total_kwh"],
                marker_color="#2563eb",
            )
        ]
    )
    fig3.update_layout(
        title=f"Monthly Total Campus Energy Consumption ({subtitle})",
        xaxis_title="Month",
        yaxis_title="Total Monthly Consumption (kWh)",
        template="plotly_white",
    )
    figs["03_monthly_consumption"] = fig3

    # 4. Weekday vs weekend consumption
    fig4 = go.Figure(
        data=[
            go.Bar(name="Weekday Mean", x=bld_df["building_name"], y=bld_df["weekday_mean_kwh"], marker_color="#2563eb"),
            go.Bar(name="Weekend Mean", x=bld_df["building_name"], y=bld_df["weekend_mean_kwh"], marker_color="#f59e0b"),
        ]
    )
    fig4.update_layout(
        barmode="group",
        title=f"Weekday vs. Weekend Mean Consumption ({subtitle})",
        xaxis_title="Campus Building",
        yaxis_title="Mean Daily Consumption (kWh)",
        template="plotly_white",
    )
    figs["04_weekday_vs_weekend"] = fig4

    # 5. Energy consumption distribution
    fig5 = go.Figure()
    for bld_id, grp in df.groupby("building_id", sort=True):
        fig5.add_trace(
            go.Histogram(
                x=grp["energy_consumption_kwh"],
                name=str(grp["building_name"].iloc[0]),
                opacity=0.55,
                marker_color=BUILDING_COLORS.get(str(bld_id), "#2563eb"),
            )
        )
    fig5.update_layout(
        barmode="overlay",
        title=f"Daily Consumption Distribution by Building ({subtitle})",
        xaxis_title="Daily Energy Consumption (kWh)",
        yaxis_title="Frequency (Days)",
        template="plotly_white",
    )
    figs["05_consumption_distribution"] = fig5

    # 6. Outlier analysis
    fig6 = go.Figure()
    for bld_id, grp in df.groupby("building_id", sort=True):
        fig6.add_trace(
            go.Box(
                y=grp["energy_consumption_kwh"],
                name=str(grp["building_name"].iloc[0]),
                boxpoints="outliers",
                marker_color=BUILDING_COLORS.get(str(bld_id), "#2563eb"),
            )
        )
    fig6.update_layout(
        title=f"Outlier Analysis (IQR Boxplots — All Readings Retained) ({subtitle})",
        xaxis_title="Campus Building",
        yaxis_title="Daily Energy Consumption (kWh)",
        template="plotly_white",
    )
    figs["06_outlier_analysis"] = fig6

    return figs


def _save_png_charts(
    df: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: Path,
) -> list[Path]:
    subtitle = f"{summary['dataset_label']} | {summary['overall_statistics']['date_start']} to {summary['overall_statistics']['date_end']}"
    saved_paths: list[Path] = []
    small_font = _load_font(12)

    # 1. Daily trends
    img, draw, box = _create_canvas("Daily Energy Consumption Trends (kWh)", subtitle)
    x0, y0, x1, y1 = box
    y_max = float(df["energy_consumption_kwh"].max()) * 1.08
    _draw_y_grid(draw, box, 0.0, y_max)
    unique_dates = sorted(df["timestamp"].unique())
    n_days = max(len(unique_dates) - 1, 1)
    legend_items: list[tuple[str, str]] = []
    for bld_id, grp in df.groupby("building_id", sort=True):
        color = BUILDING_COLORS.get(str(bld_id), "#2563eb")
        legend_items.append((str(grp["building_name"].iloc[0]), color))
        pts = [
            (
                x0 + (idx / n_days) * (x1 - x0),
                y1 - (val / y_max) * (y1 - y0),
            )
            for idx, val in enumerate(grp.sort_values("timestamp")["energy_consumption_kwh"])
        ]
        draw.line(pts, fill=color, width=2)
    draw.text((x0, y1 + 12), unique_dates[0].strftime("%Y-%m-%d"), fill="#475569", font=small_font)
    draw.text((x1 - 80, y1 + 12), unique_dates[-1].strftime("%Y-%m-%d"), fill="#475569", font=small_font)
    _draw_legend(draw, legend_items, x0, y1 + 42)
    p1 = output_dir / "01_daily_consumption_trends.png"
    img.save(p1)
    saved_paths.append(p1)

    # 2. Building-wise mean consumption
    bld_rows = summary["building_summaries"]
    img, draw, box = _create_canvas("Building-Wise Mean Daily Energy Consumption (kWh)", subtitle)
    x0, y0, x1, y1 = box
    y_max2 = max(r["mean_kwh"] for r in bld_rows) * 1.18
    _draw_y_grid(draw, box, 0.0, y_max2)
    slot_w = (x1 - x0) / len(bld_rows)
    for i, row in enumerate(bld_rows):
        bx0 = x0 + i * slot_w + slot_w * 0.2
        bx1 = x0 + (i + 1) * slot_w - slot_w * 0.2
        by0 = y1 - (row["mean_kwh"] / y_max2) * (y1 - y0)
        color = BUILDING_COLORS.get(row["building_id"], "#2563eb")
        draw.rectangle([bx0, by0, bx1, y1], fill=color)
        draw.text((bx0 + 4, by0 - 18), f"{row['mean_kwh']:.1f}", fill="#0f172a", font=small_font)
        draw.text((bx0, y1 + 10), row["building_name"][:14], fill="#334155", font=small_font)
    p2 = output_dir / "02_building_wise_consumption.png"
    img.save(p2)
    saved_paths.append(p2)

    # 3. Monthly campus consumption
    mon_rows = summary["monthly_summary"]
    img, draw, box = _create_canvas("Monthly Total Campus Energy Consumption (kWh)", subtitle)
    x0, y0, x1, y1 = box
    y_max3 = max(r["total_kwh"] for r in mon_rows) * 1.15
    _draw_y_grid(draw, box, 0.0, y_max3)
    slot_w3 = (x1 - x0) / max(len(mon_rows), 1)
    for i, row in enumerate(mon_rows):
        bx0 = x0 + i * slot_w3 + slot_w3 * 0.16
        bx1 = x0 + (i + 1) * slot_w3 - slot_w3 * 0.16
        by0 = y1 - (row["total_kwh"] / y_max3) * (y1 - y0)
        draw.rectangle([bx0, by0, bx1, y1], fill="#2563eb")
        draw.text((bx0, y1 + 10), row["year_month"], fill="#334155", font=small_font)
    p3 = output_dir / "03_monthly_consumption.png"
    img.save(p3)
    saved_paths.append(p3)

    # 4. Weekday vs Weekend
    img, draw, box = _create_canvas("Weekday vs. Weekend Mean Daily Consumption (kWh)", subtitle)
    x0, y0, x1, y1 = box
    y_max4 = max(max(r["weekday_mean_kwh"], r["weekend_mean_kwh"]) for r in bld_rows) * 1.18
    _draw_y_grid(draw, box, 0.0, y_max4)
    slot_w4 = (x1 - x0) / len(bld_rows)
    for i, row in enumerate(bld_rows):
        cx = x0 + i * slot_w4 + slot_w4 * 0.14
        bw = slot_w4 * 0.32
        h_wd = y1 - (row["weekday_mean_kwh"] / y_max4) * (y1 - y0)
        h_we = y1 - (row["weekend_mean_kwh"] / y_max4) * (y1 - y0)
        draw.rectangle([cx, h_wd, cx + bw, y1], fill="#2563eb")
        draw.rectangle([cx + bw + 4, h_we, cx + 2 * bw + 4, y1], fill="#f59e0b")
        draw.text((cx, y1 + 10), row["building_name"][:14], fill="#334155", font=small_font)
    _draw_legend(draw, [("Weekday Mean", "#2563eb"), ("Weekend Mean", "#f59e0b")], x0, y1 + 42)
    p4 = output_dir / "04_weekday_vs_weekend.png"
    img.save(p4)
    saved_paths.append(p4)

    # 5. Overall consumption distribution histogram (daily building-level readings)
    img, draw, box = _create_canvas("Energy Consumption Distribution (All Building-Day Readings)", subtitle)
    x0, y0, x1, y1 = box
    vals = df["energy_consumption_kwh"].to_numpy(dtype=float)
    counts, edges = np.histogram(vals, bins=24)
    max_count = max(int(counts.max()), 1) * 1.12
    _draw_y_grid(draw, box, 0.0, max_count)
    bar_w5 = (x1 - x0) / len(counts)
    for i, cnt in enumerate(counts):
        bx0 = x0 + i * bar_w5 + 2
        bx1 = x0 + (i + 1) * bar_w5 - 2
        by0 = y1 - (cnt / max_count) * (y1 - y0)
        draw.rectangle([bx0, by0, bx1, y1], fill="#0d9488")
        if i % 4 == 0:
            draw.text((bx0, y1 + 10), f"{edges[i]:.0f}", fill="#475569", font=small_font)
    draw.text((x1 - 55, y1 + 10), f"{edges[-1]:.0f} kWh", fill="#475569", font=small_font)
    p5 = output_dir / "05_consumption_distribution.png"
    img.save(p5)
    saved_paths.append(p5)

    # 6. Outlier analysis (IQR boxplot per building)
    img, draw, box = _create_canvas("Outlier Analysis — Building IQR Boxplots (All Readings Retained)", subtitle)
    x0, y0, x1, y1 = box
    y_max6 = float(df["energy_consumption_kwh"].max()) * 1.08
    _draw_y_grid(draw, box, 0.0, y_max6)
    slot_w6 = (x1 - x0) / len(bld_rows)
    for i, (row, out_info) in enumerate(zip(bld_rows, summary["outlier_analysis"])):
        bld_id = row["building_id"]
        color = BUILDING_COLORS.get(bld_id, "#2563eb")
        bld_vals = df.loc[df["building_id"] == bld_id, "energy_consumption_kwh"]
        lf = out_info["lower_fence_kwh"]
        uf = out_info["upper_fence_kwh"]
        inliers = bld_vals[(bld_vals >= lf) & (bld_vals <= uf)]
        outliers = bld_vals[(bld_vals < lf) | (bld_vals > uf)]

        w_low = float(inliers.min()) if not inliers.empty else row["min_kwh"]
        w_high = float(inliers.max()) if not inliers.empty else row["max_kwh"]

        def y_map(v: float) -> float:
            return y1 - (v / y_max6) * (y1 - y0)

        mid_x = x0 + (i + 0.5) * slot_w6
        bw = slot_w6 * 0.42
        draw.line([(mid_x, y_map(w_high)), (mid_x, y_map(row["q75_kwh"]))], fill="#334155", width=2)
        draw.line([(mid_x, y_map(row["q25_kwh"])), (mid_x, y_map(w_low))], fill="#334155", width=2)
        draw.rectangle(
            [mid_x - bw / 2, y_map(row["q75_kwh"]), mid_x + bw / 2, y_map(row["q25_kwh"])],
            fill=color,
            outline="#1e293b",
            width=2,
        )
        draw.line(
            [(mid_x - bw / 2, y_map(row["median_kwh"])), (mid_x + bw / 2, y_map(row["median_kwh"]))],
            fill="#ffffff",
            width=3,
        )
        for ov in outliers:
            oy = y_map(float(ov))
            draw.ellipse([mid_x - 4, oy - 4, mid_x + 4, oy + 4], fill="#dc2626", outline="#7f1d1d")
        draw.text((mid_x - bw / 2, y1 + 10), row["building_name"][:14], fill="#334155", font=small_font)
        draw.text((mid_x - bw / 2, y1 + 32), f"IQR out: {out_info['iqr_outlier_count']}", fill="#dc2626", font=small_font)
    p6 = output_dir / "06_outlier_analysis.png"
    img.save(p6)
    saved_paths.append(p6)

    return saved_paths


def _render_markdown_report(summary: dict[str, Any]) -> str:
    o = summary["overall_statistics"]
    ww = summary["weekday_vs_weekend_overall"]
    lines = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        f"> **Dataset Notice:** `{summary['dataset_label']}` — synthetic demonstration data; valid high-consumption readings are preserved (flagged only, never removed).",
        "",
        "## Overall Statistics",
        "",
        f"- **Records:** `{o['total_records']}` across `{o['building_count']}` buildings (`{o['days_covered']}` days)",
        f"- **Date Range:** `{o['date_start']}` to `{o['date_end']}`",
        f"- **Total Consumption:** `{o['total_consumption_kwh']:,.2f} kWh`",
        f"- **Mean / Std:** `{o['mean_kwh']:,.2f} kWh` / `{o['std_kwh']:,.2f} kWh`",
        f"- **Min / Median / Max:** `{o['min_kwh']:,.2f}` / `{o['median_kwh']:,.2f}` / `{o['max_kwh']:,.2f} kWh`",
        f"- **Weekday vs. Weekend Mean:** `{ww['weekday_mean_kwh']:,.2f} kWh` vs. `{ww['weekend_mean_kwh']:,.2f} kWh` (`{ww['weekend_vs_weekday_pct']:+.2f}%`)",
        "",
        "## Building-Wise Summary",
        "",
        "| ID | Building | Mean (kWh) | Std (kWh) | Min (kWh) | Max (kWh) | Weekday Mean | Weekend Mean | Weekend vs Weekday |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in summary["building_summaries"]:
        lines.append(
            f"| {b['building_id']} | {b['building_name']} | {b['mean_kwh']:.2f} | "
            f"{b['std_kwh']:.2f} | {b['min_kwh']:.2f} | {b['max_kwh']:.2f} | "
            f"{b['weekday_mean_kwh']:.2f} | {b['weekend_mean_kwh']:.2f} | "
            f"{b['weekend_vs_weekday_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Outlier Analysis (IQR & Z-Score, Non-Destructive)",
            "",
            "| ID | Building | Q1 | Q3 | Lower Fence | Upper Fence | IQR Outliers | |Z|>3 Outliers |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for out in summary["outlier_analysis"]:
        lines.append(
            f"| {out['building_id']} | {out['building_name']} | {out['q1_kwh']:.2f} | "
            f"{out['q3_kwh']:.2f} | {out['lower_fence_kwh']:.2f} | {out['upper_fence_kwh']:.2f} | "
            f"{out['iqr_outlier_count']} | {out['zscore_outlier_count']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_eda(
    processed_path: Path = DEFAULT_OUTPUT_PATH,
    charts_dir: Path = DEFAULT_EDA_DIR,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run complete EDA, export JSON/Markdown reports, and save PNG + HTML charts."""
    df = load_processed_data(processed_path)
    is_synthetic = True
    pre_report = processed_path.parent / "preprocessing_report.json"
    if pre_report.is_file():
        is_synthetic = bool(
            json.loads(pre_report.read_text(encoding="utf-8")).get("is_synthetic_dataset", True)
        )

    summary = compute_eda_summary(df, config_path=config_path, is_synthetic=is_synthetic)

    charts_dir.mkdir(parents=True, exist_ok=True)
    png_paths = _save_png_charts(df, summary, charts_dir)

    figs = _build_plotly_figures(df, summary)
    html_paths: list[Path] = []
    for name, fig in figs.items():
        html_path = charts_dir / f"{name}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        html_paths.append(html_path)

    summary["generated_charts"] = {
        "png": [str(p) for p in png_paths],
        "html": [str(p) for p in html_paths],
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(_render_markdown_report(summary), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate EDA statistics, summary reports, and visualizations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_EDA_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args()

    summary = run_eda(
        processed_path=args.input,
        charts_dir=args.charts_dir,
        summary_json_path=args.summary_json,
        report_md_path=args.report_md,
    )
    stats = summary["overall_statistics"]
    print(
        f"EDA complete for {stats['total_records']} records "
        f"({stats['date_start']} to {stats['date_end']}). "
        f"Saved {len(summary['generated_charts']['png'])} PNGs and "
        f"{len(summary['generated_charts']['html'])} HTML charts to {args.charts_dir}."
    )


if __name__ == "__main__":
    main()

