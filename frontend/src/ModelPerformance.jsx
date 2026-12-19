import { useEffect, useState } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import api from "./api";

let metricsRequest = null;

function requestMetrics() {
  if (!metricsRequest) {
    metricsRequest = api.get("/model/metrics").finally(() => {
      metricsRequest = null;
    });
  }
  return metricsRequest;
}

function metricValue(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return value.toFixed(4);
}

function MetricCard({ label, value, unit }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{metricValue(value)}</strong>
      {typeof value === "number" && unit ? <small>{unit}</small> : null}
    </div>
  );
}

function DatasetBadge({ data }) {
  if (!data) return null;
  return (
    <span className={`dataset-badge ${data.is_synthetic_dataset ? "synthetic" : ""}`}>
      {data.is_synthetic_dataset ? "Synthetic dataset" : "Dataset"} · {data.dataset_label || "Not available"}
    </span>
  );
}

export default function ModelPerformance() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");

    requestMetrics()
      .then((response) => {
        if (active) setData(response.data);
      })
      .catch((requestError) => {
        if (active) {
          setError(
            requestError.response?.data?.detail ||
              requestError.message ||
              "Unable to load model metrics"
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="loading">
        <RefreshCw className="spin" /> Loading model performance...
      </div>
    );
  }

  if (error) {
    return (
      <div className="error-state">
        <AlertTriangle /> {error}
      </div>
    );
  }

  if (!data) {
    return <div className="error-state"><AlertTriangle /> Model metrics are unavailable.</div>;
  }

  const overall = data.one_step_evaluation?.overall;
  const modelMetrics = overall?.random_forest || {};
  const baselineMetrics = overall?.persistence_baseline || {};
  const featureData = Array.isArray(data.feature_importances)
    ? data.feature_importances
        .filter((item) => item && typeof item.feature === "string" && typeof item.importance === "number")
        .sort((a, b) => b.importance - a.importance)
        .slice(0, 12)
    : [];

  return (
    <>
      <header className="page-header">
        <div>
          <h1>Model Performance</h1>
          <p>{data.model_type || "Model type unavailable"} · {data.dataset_label || "Dataset unavailable"}</p>
        </div>
        <DatasetBadge data={data} />
      </header>

      <h2 className="model-section-title">Random Forest</h2>
      <div className="kpis">
        <MetricCard label="MAE" value={modelMetrics.mae} unit="kWh" />
        <MetricCard label="RMSE" value={modelMetrics.rmse} unit="kWh" />
        <MetricCard label="R²" value={modelMetrics.r2} />
        <MetricCard label="MAPE" value={modelMetrics.mape_percent} unit="%" />
      </div>

      <h2 className="model-section-title">Persistence Baseline</h2>
      <div className="kpis">
        <MetricCard label="Baseline MAE" value={baselineMetrics.mae} unit="kWh" />
        <MetricCard label="Baseline RMSE" value={baselineMetrics.rmse} unit="kWh" />
        <MetricCard label="Baseline R²" value={baselineMetrics.r2} />
        <MetricCard label="Baseline MAPE" value={baselineMetrics.mape_percent} unit="%" />
      </div>

      <section className="card">
        <div className="card-head"><h2>Feature importances</h2></div>
        {featureData.length ? (
          <div className="chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={featureData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={120} />
                <Tooltip />
                <Bar dataKey="importance" fill="#10b981" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="empty">Feature importance data unavailable</div>
        )}
      </section>
    </>
  );
}
