"""Model evaluation, baseline comparison, backtesting, and diagnostic plots.

Evaluates the trained Random Forest pipeline against a persistence baseline on
the exact same chronological test records (MAE, RMSE, R^2, zero-safe MAPE),
performs historical recursive 7-day and 30-day backtesting, saves actual vs.
predicted records and ``models/metrics.json``, and renders diagnostic PNG +
interactive HTML charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.app.config import settings
from ml.eda import BUILDING_COLORS, _create_canvas, _draw_legend, _draw_y_grid, _load_font
from ml.feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_feature_dataset,
    chronological_train_test_split,
)
from ml.predict import (
    DEFAULT_MODEL_PATH,
    load_model_artifacts,
    recursive_forecast_series,
)
from ml.preprocess import DEFAULT_OUTPUT_PATH

DEFAULT_METRICS_PATH = settings.models_dir / "metrics.json"
DEFAULT_ACTUAL_VS_PRED_PATH = settings.data_processed_dir / "actual_vs_predicted.csv"
DEFAULT_EVAL_CHARTS_DIR = settings.models_dir / "evaluation_charts"


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R^2, and zero-safe MAPE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 0 else None

    non_zero_mask = yt != 0.0
    zero_count = int((~non_zero_mask).sum())
    if non_zero_mask.any():
        mape = float(
            np.mean(np.abs((yt[non_zero_mask] - yp[non_zero_mask]) / yt[non_zero_mask])) * 100.0
        )
        mape_rounded: float | None = round(mape, 4)
        mape_note = (
            "Calculated over non-zero actual values."
            if zero_count == 0
            else f"Excluded {zero_count} zero-actual record(s) from MAPE."
        )
    else:
        mape_rounded = None
        mape_note = "MAPE undefined because all actual values are zero."

    return {
        "n_samples": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if r2 is not None else None,
        "mape_percent": mape_rounded,
        "zero_actual_count": zero_count,
        "mape_note": mape_note,
    }


def extract_feature_importances(pipeline: Any) -> list[dict[str, Any]]:
    """Extract sorted feature importances from the fitted Random Forest pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        str(name).replace("cat__", "").replace("num__", "")
        for name in raw_names
    ]
    importances = regressor.feature_importances_
    rows = [
        {"feature": name, "importance": round(float(imp), 6)}
        for name, imp in zip(clean_names, importances)
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def evaluate_recursive_backtest(
    pipeline: Any,
    full_history_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    horizon_days: int,
    step_days: int = 7,
) -> dict[str, Any]:
    """Backtest recursive multi-day forecasting strictly within the test period."""
    hist = full_history_df.copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"]).dt.normalize()
    hist = hist.sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    test_dates = pd.DatetimeIndex(
        sorted(hist.loc[hist["timestamp"] >= cutoff_date, "timestamp"].unique())
    )
    if len(test_dates) < horizon_days:
        return {
            "horizon_days": horizon_days,
            "feasible": False,
            "reason": f"Only {len(test_dates)} test days available; need >= {horizon_days}.",
        }

    # Origin is the day prior to the first forecast day; origins start at cutoff_date - 1 day
    first_origin = cutoff_date - pd.Timedelta(days=1)
    max_origin = test_dates[-1] - pd.Timedelta(days=horizon_days)
    origins: list[pd.Timestamp] = []
    cur = first_origin
    while cur <= max_origin:
        origins.append(cur)
        cur = cur + pd.Timedelta(days=step_days)

    rf_actuals: list[float] = []
    rf_preds: list[float] = []
    pers_preds: list[float] = []

    for origin in origins:
        obs_up_to_origin = hist.loc[hist["timestamp"] <= origin]
        for bld_id, bld_obs in obs_up_to_origin.groupby("building_id", sort=True):
            if len(bld_obs) < 7:
                continue
            last_known_val = float(bld_obs.sort_values("timestamp")["energy_consumption_kwh"].iloc[-1])
            forecast_rows = recursive_forecast_series(
                pipeline=pipeline,
                building_id=str(bld_id),
                history_df=bld_obs,
                horizon_days=horizon_days,
            )
            bld_future = hist.loc[
                (hist["building_id"] == bld_id)
                & (hist["timestamp"] > origin)
                & (hist["timestamp"] <= origin + pd.Timedelta(days=horizon_days))
            ].set_index("timestamp")["energy_consumption_kwh"]

            for f_row in forecast_rows:
                f_ts = pd.Timestamp(f_row["date"])
                if f_ts in bld_future.index:
                    rf_actuals.append(float(bld_future.loc[f_ts]))
                    rf_preds.append(float(f_row["predicted_kwh"]))
                    pers_preds.append(last_known_val)

    if not rf_actuals:
        return {
            "horizon_days": horizon_days,
            "feasible": False,
            "reason": "Insufficient aligned actual records in backtest window.",
        }

    rf_metrics = compute_regression_metrics(rf_actuals, rf_preds)
    pers_metrics = compute_regression_metrics(rf_actuals, pers_preds)

    return {
        "horizon_days": horizon_days,
        "feasible": True,
        "evaluation_type": f"recursive_{horizon_days}d_historical_backtest",
        "origin_count": len(origins),
        "origin_dates": [o.strftime("%Y-%m-%d") for o in origins],
        "random_forest": rf_metrics,
        "persistence_baseline_flat": pers_metrics,
        "mae_improvement_vs_baseline": round(pers_metrics["mae"] - rf_metrics["mae"], 4),
    }


def _save_evaluation_charts(
    eval_df: pd.DataFrame,
    feature_importances: list[dict[str, Any]],
    charts_dir: Path,
    dataset_label: str,
) -> dict[str, list[str]]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    small_font = _load_font(12)
    subtitle = f"{dataset_label} | Chronological Test Split ({len(eval_df)} records)"
    png_paths: list[str] = []
    html_paths: list[str] = []

    # 1. Actual vs Predicted (daily campus total on test set for clean readability)
    daily_cmp = (
        eval_df.groupby("timestamp", sort=True)[["actual_kwh", "rf_predicted_kwh"]]
        .sum()
        .reset_index()
    )
    img, draw, box = _create_canvas("Test Set: Actual vs. Random Forest Predicted (Campus Daily Total)", subtitle)
    x0, y0, x1, y1 = box
    y_max = max(float(daily_cmp["actual_kwh"].max()), float(daily_cmp["rf_predicted_kwh"].max())) * 1.10
    _draw_y_grid(draw, box, 0.0, y_max)
    n_pts = max(len(daily_cmp) - 1, 1)
    pts_act = [
        (x0 + (i / n_pts) * (x1 - x0), y1 - (v / y_max) * (y1 - y0))
        for i, v in enumerate(daily_cmp["actual_kwh"])
    ]
    pts_pred = [
        (x0 + (i / n_pts) * (x1 - x0), y1 - (v / y_max) * (y1 - y0))
        for i, v in enumerate(daily_cmp["rf_predicted_kwh"])
    ]
    draw.line(pts_act, fill="#0f172a", width=3)
    draw.line(pts_pred, fill="#2563eb", width=2)
    draw.text((x0, y1 + 12), str(daily_cmp["timestamp"].iloc[0]), fill="#475569", font=small_font)
    draw.text((x1 - 80, y1 + 12), str(daily_cmp["timestamp"].iloc[-1]), fill="#475569", font=small_font)
    _draw_legend(draw, [("Actual Total (kWh)", "#0f172a"), ("Random Forest Predicted (kWh)", "#2563eb")], x0, y1 + 42)
    p1 = charts_dir / "actual_vs_predicted.png"
    img.save(p1)
    png_paths.append(str(p1))

    fig1 = go.Figure()
    for bld_id, grp in eval_df.groupby("building_id", sort=True):
        color = BUILDING_COLORS.get(str(bld_id), "#2563eb")
        name = str(grp["building_name"].iloc[0])
        fig1.add_trace(
            go.Scatter(
                x=grp["timestamp"],
                y=grp["actual_kwh"],
                mode="lines",
                name=f"{name} Actual",
                line={"color": color, "width": 2},
            )
        )
        fig1.add_trace(
            go.Scatter(
                x=grp["timestamp"],
                y=grp["rf_predicted_kwh"],
                mode="lines",
                name=f"{name} Predicted",
                line={"color": color, "width": 1.5, "dash": "dot"},
            )
        )
    fig1.update_layout(
        title=f"Actual vs. Predicted Energy Consumption ({subtitle})",
        xaxis_title="Date",
        yaxis_title="Energy Consumption (kWh)",
        template="plotly_white",
    )
    h1 = charts_dir / "actual_vs_predicted.html"
    fig1.write_html(str(h1), include_plotlyjs="cdn")
    html_paths.append(str(h1))

    # 2. Residual plot (actual - predicted vs predicted)
    img, draw, box = _create_canvas("Test Set Residual Plot (Actual - Predicted kWh)", subtitle)
    x0, y0, x1, y1 = box
    res = eval_df["rf_residual_kwh"].to_numpy(dtype=float)
    pred = eval_df["rf_predicted_kwh"].to_numpy(dtype=float)
    max_abs_res = max(float(np.max(np.abs(res))), 10.0) * 1.15
    _draw_y_grid(draw, box, -max_abs_res, max_abs_res)
    zero_y = int(y1 - ((0.0 - (-max_abs_res)) / (2 * max_abs_res)) * (y1 - y0))
    draw.line([(x0, zero_y), (x1, zero_y)], fill="#dc2626", width=2)
    p_min = float(pred.min())
    p_span = max(float(pred.max()) - p_min, 1.0)
    for _, row in eval_df.iterrows():
        px = x0 + ((float(row["rf_predicted_kwh"]) - p_min) / p_span) * (x1 - x0)
        py = y1 - ((float(row["rf_residual_kwh"]) + max_abs_res) / (2 * max_abs_res)) * (y1 - y0)
        c = BUILDING_COLORS.get(str(row["building_id"]), "#2563eb")
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=c)
    draw.text((x0, y1 + 12), f"Predicted min: {p_min:.0f} kWh", fill="#475569", font=small_font)
    draw.text((x1 - 160, y1 + 12), f"Predicted max: {pred.max():.0f} kWh", fill="#475569", font=small_font)
    p2 = charts_dir / "residual_plot.png"
    img.save(p2)
    png_paths.append(str(p2))

    fig2 = go.Figure()
    for bld_id, grp in eval_df.groupby("building_id", sort=True):
        fig2.add_trace(
            go.Scatter(
                x=grp["rf_predicted_kwh"],
                y=grp["rf_residual_kwh"],
                mode="markers",
                name=str(grp["building_name"].iloc[0]),
                marker={"color": BUILDING_COLORS.get(str(bld_id), "#2563eb"), "size": 7, "opacity": 0.75},
            )
        )
    fig2.add_hline(y=0, line_dash="dash", line_color="#dc2626")
    fig2.update_layout(
        title=f"Residuals vs. Predicted Values ({subtitle})",
        xaxis_title="Predicted Energy Consumption (kWh)",
        yaxis_title="Residual (Actual - Predicted kWh)",
        template="plotly_white",
    )
    h2 = charts_dir / "residual_plot.html"
    fig2.write_html(str(h2), include_plotlyjs="cdn")
    html_paths.append(str(h2))

    # 3. Feature Importance chart
    img, draw, box = _create_canvas("Random Forest Feature Importances", subtitle)
    x0, y0, x1, y1 = box
    top_feats = feature_importances[:12]
    max_imp = max((f["importance"] for f in top_feats), default=1.0) * 1.15
    _draw_y_grid(draw, box, 0.0, max_imp * 100.0, unit="%")
    slot_w = (x1 - x0) / max(len(top_feats), 1)
    for i, feat in enumerate(top_feats):
        bx0 = x0 + i * slot_w + slot_w * 0.16
        bx1 = x0 + (i + 1) * slot_w - slot_w * 0.16
        by0 = y1 - (feat["importance"] / max_imp) * (y1 - y0)
        draw.rectangle([bx0, by0, bx1, y1], fill="#0d9488")
        draw.text((bx0, by0 - 16), f"{feat['importance']*100:.1f}%", fill="#0f172a", font=small_font)
        draw.text((bx0, y1 + 10), feat["feature"][:11], fill="#334155", font=small_font)
    p3 = charts_dir / "feature_importance.png"
    img.save(p3)
    png_paths.append(str(p3))

    fig3 = go.Figure(
        data=[
            go.Bar(
                x=[f["feature"] for f in top_feats],
                y=[round(f["importance"] * 100.0, 2) for f in top_feats],
                marker_color="#0d9488",
            )
        ]
    )
    fig3.update_layout(
        title=f"Random Forest Feature Importance ({subtitle})",
        xaxis_title="Feature",
        yaxis_title="Importance (%)",
        template="plotly_white",
    )
    h3 = charts_dir / "feature_importance.html"
    fig3.write_html(str(h3), include_plotlyjs="cdn")
    html_paths.append(str(h3))

    return {"png": png_paths, "html": html_paths}


def evaluate_model(
    pipeline: Any,
    test_df: pd.DataFrame,
    full_history_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    model_metadata: dict[str, Any] | None = None,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    actual_vs_pred_path: Path = DEFAULT_ACTUAL_VS_PRED_PATH,
    charts_dir: Path = DEFAULT_EVAL_CHARTS_DIR,
) -> dict[str, Any]:
    """Evaluate one-step accuracy, baseline comparison, recursive backtests, and charts."""
    X_test = test_df[MODEL_FEATURE_COLUMNS]
    y_true = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    rf_pred = np.maximum(0.0, pipeline.predict(X_test))
    persistence_pred = test_df["lag_1"].to_numpy(dtype=float)

    overall_rf = compute_regression_metrics(y_true, rf_pred)
    overall_pers = compute_regression_metrics(y_true, persistence_pred)

    eval_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(test_df["timestamp"]).dt.strftime("%Y-%m-%d"),
            "building_id": test_df["building_id"].astype(str),
            "building_name": test_df["building_name"].astype(str),
            "actual_kwh": np.round(y_true, 2),
            "rf_predicted_kwh": np.round(rf_pred, 2),
            "persistence_predicted_kwh": np.round(persistence_pred, 2),
            "rf_residual_kwh": np.round(y_true - rf_pred, 2),
            "persistence_residual_kwh": np.round(y_true - persistence_pred, 2),
        }
    ).sort_values(["building_id", "timestamp"]).reset_index(drop=True)

    actual_vs_pred_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(actual_vs_pred_path, index=False, encoding="utf-8")

    by_building: list[dict[str, Any]] = []
    for bld_id, grp in eval_df.groupby("building_id", sort=True):
        bld_rf = compute_regression_metrics(grp["actual_kwh"], grp["rf_predicted_kwh"])
        bld_pers = compute_regression_metrics(grp["actual_kwh"], grp["persistence_predicted_kwh"])
        by_building.append(
            {
                "building_id": str(bld_id),
                "building_name": str(grp["building_name"].iloc[0]),
                "random_forest": bld_rf,
                "persistence_baseline": bld_pers,
                "mae_improvement_vs_baseline": round(bld_pers["mae"] - bld_rf["mae"], 4),
            }
        )

    feat_importances = extract_feature_importances(pipeline)
    backtest_7d = evaluate_recursive_backtest(
        pipeline=pipeline,
        full_history_df=full_history_df,
        cutoff_date=cutoff_date,
        horizon_days=7,
        step_days=7,
    )
    backtest_30d = evaluate_recursive_backtest(
        pipeline=pipeline,
        full_history_df=full_history_df,
        cutoff_date=cutoff_date,
        horizon_days=30,
        step_days=14,
    )

    meta = model_metadata or {}
    is_synthetic = bool(meta.get("is_synthetic_dataset", True))
    dataset_label = meta.get(
        "dataset_label",
        "SYNTHETIC DEMONSTRATION RESULTS (365-day synthetic campus dataset)",
    )

    chart_files = _save_evaluation_charts(
        eval_df=eval_df,
        feature_importances=feat_importances,
        charts_dir=charts_dir,
        dataset_label=dataset_label,
    )

    metrics_payload: dict[str, Any] = {
        "is_synthetic_dataset": is_synthetic,
        "dataset_label": dataset_label,
        "model_type": "RandomForestRegressor",
        "baseline_type": "Persistence (lag_1 for 1-step; last observed value for multi-day backtest)",
        "test_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "test_date_start": str(eval_df["timestamp"].min()),
        "test_date_end": str(eval_df["timestamp"].max()),
        "test_record_count": int(len(eval_df)),
        "one_step_evaluation": {
            "description": (
                "One-step-ahead test evaluation using observed prior lags "
                "(distinct from recursive multi-day forecasting)."
            ),
            "overall": {
                "random_forest": overall_rf,
                "persistence_baseline": overall_pers,
                "mae_improvement_vs_baseline": round(overall_pers["mae"] - overall_rf["mae"], 4),
                "rmse_improvement_vs_baseline": round(overall_pers["rmse"] - overall_rf["rmse"], 4),
            },
            "by_building": by_building,
        },
        "recursive_backtesting": {
            "description": (
                "Multi-day recursive historical backtesting within the test window "
                "using only observations up to each origin date."
            ),
            "horizon_7_days": backtest_7d,
            "horizon_30_days": backtest_30d,
        },
        "feature_importances": feat_importances,
        "artifacts": {
            "actual_vs_predicted_csv": str(actual_vs_pred_path),
            "charts": chart_files,
        },
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Random Forest model against persistence baseline."
    )
    parser.add_argument("--processed", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    pipeline, _, model_meta = load_model_artifacts(model_path=args.model)
    full_df = pd.read_csv(args.processed)
    featured_df = build_feature_dataset(args.processed)
    train_ratio = float(model_meta.get("train_split_ratio", settings.train_split_ratio))
    _, test_df, cutoff_date = chronological_train_test_split(
        featured_df,
        train_ratio=train_ratio,
    )

    results = evaluate_model(
        pipeline=pipeline,
        test_df=test_df,
        full_history_df=full_df,
        cutoff_date=cutoff_date,
        model_metadata=model_meta,
        metrics_path=args.metrics,
    )
    ov = results["one_step_evaluation"]["overall"]
    print(
        f"[{results['dataset_label']}] One-step RF MAE={ov['random_forest']['mae']:.2f}, "
        f"RMSE={ov['random_forest']['rmse']:.2f}, R2={ov['random_forest']['r2']:.4f}, "
        f"MAPE={ov['random_forest']['mape_percent']:.2f}% | "
        f"Persistence MAE={ov['persistence_baseline']['mae']:.2f}."
    )


if __name__ == "__main__":
    main()

