import { useEffect, useState } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import api from "./api";

export function useGet(path) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    const load = () => {
      setLoading(true);
      setError("");
      api.get(path)
        .then(({ data: responseData }) => {
          if (active) setData(responseData);
        })
        .catch((requestError) => {
          if (active) {
            setError(requestError.response?.data?.detail || requestError.message || "Unable to load data");
          }
        })
        .finally(() => {
          if (active) setLoading(false);
        });
    };
    const refresh = () => load();
    load();
    window.addEventListener("dataset-uploaded", refresh);
    return () => {
      active = false;
      window.removeEventListener("dataset-uploaded", refresh);
    };
  }, [path]);

  return { data, loading, error };
}

export function DatasetBadge({ dataset }) {
  if (!dataset) return null;
  return (
    <span className={`dataset-badge ${dataset.is_synthetic ? "synthetic" : ""}`}>
      {dataset.is_synthetic ? "Synthetic dataset" : "User dataset"} · {dataset.dataset_label || dataset.filename}
    </span>
  );
}

export function PageState({ loading, error, children }) {
  if (loading) return <div className="loading"><RefreshCw className="spin" /> Loading data...</div>;
  if (error) return <div className="error-state"><AlertTriangle /> {typeof error === "string" ? error : "Unable to load data"}</div>;
  return children;
}

export function Card({ title, action, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && <div className="card-head"><h2>{title}</h2>{action}</div>}
      {children}
    </section>
  );
}

export function Kpi({ label, value, unit }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{value ?? "—"}</strong>
      {unit && <small>{unit}</small>}
    </div>
  );
}

export function PageHeader({ title, subtitle, dataset }) {
  return (
    <header className="page-header">
      <div><h1>{title}</h1><p>{subtitle}</p></div>
      <DatasetBadge dataset={dataset} />
    </header>
  );
}

export function Empty({ text }) {
  return <div className="empty">{text}</div>;
}

export function downloadCsv(filename, rows) {
  if (!rows?.length) return;
  const keys = Object.keys(rows[0]);
  const escape = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const csv = [keys.join(","), ...rows.map((row) => keys.map((key) => escape(row[key])).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
