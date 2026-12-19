import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import {
  BarChart3, Bell, Building2, Database, LayoutDashboard, Leaf, Menu,
  TrendingUp, Info, Gauge, X, UploadCloud, AlertTriangle, RefreshCw
} from "lucide-react";
import api from "./api";
import { Card, Empty, PageHeader, PageState, useGet } from "./components";

const Dashboard = lazy(() => import("./pages/Dashboard"));
const Buildings = lazy(() => import("./pages/Buildings"));
const Forecast = lazy(() => import("./pages/Forecast"));
const Analytics = lazy(() => import("./pages/Analytics"));
const ModelPerformance = lazy(() => import("./ModelPerformance"));

const nav = [
  ["/", "Dashboard", LayoutDashboard],
  ["/buildings", "Buildings", Building2],
  ["/forecast", "Energy Forecast", TrendingUp],
  ["/analytics", "Analytics", BarChart3],
  ["/model", "Model Performance", Gauge],
  ["/alerts", "Alerts & Recommendations", Bell],
  ["/dataset", "Dataset Management", Database],
  ["/about", "About Project", Info],
];

function RouteLoading() {
  return <div className="loading"><RefreshCw className="spin" /> Loading page...</div>;
}

function Alerts() {
  const alerts = useGet("/alerts?limit=100&lookback_days=60");
  const recommendations = useGet("/recommendations");
  return (
    <>
      <PageHeader title="Alerts & Recommendations" subtitle="Threshold-based alerts and operational actions" dataset={alerts.data?.dataset || recommendations.data?.dataset} />
      <PageState loading={alerts.loading || recommendations.loading} error={alerts.error || recommendations.error}>
        <div className="grid two">
          <Card title={`Alerts (${alerts.data?.alert_count || 0})`}>
            <div className="table-wrap">
              <table><thead><tr><th>Building</th><th>Date</th><th>Severity</th><th>Excess</th></tr></thead>
                <tbody>{alerts.data?.alerts?.map((alert, index) => (
                  <tr key={index}><td>{alert.building_name}</td><td>{alert.date}</td><td><span className={`severity ${alert.severity}`}>{alert.severity}</span></td><td>{alert.excess_kwh?.toFixed(1)} kWh</td></tr>
                ))}</tbody>
              </table>
            </div>
            {!alerts.data?.alerts?.length && <Empty text="No alerts detected" />}
          </Card>
          <Card title={`Recommendations (${recommendations.data?.recommendation_count || 0})`}>
            <div className="recommendations">{recommendations.data?.recommendations?.map((recommendation) => (
              <article key={recommendation.id}><span className={`priority ${recommendation.priority}`}>{recommendation.priority}</span><h3>{recommendation.title}</h3><p>{recommendation.recommended_action}</p><small>{recommendation.building_name}</small></article>
            ))}</div>
          </Card>
        </div>
      </PageState>
    </>
  );
}

function DatasetManagement() {
  const publicDemoMode = import.meta.env.VITE_PUBLIC_DEMO_MODE === "true";
  const [file, setFile] = useState(null);
  const [synthetic, setSynthetic] = useState(false);
  const [result, setResult] = useState(null);
  const [activeDataset, setActiveDataset] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const uploadInProgress = useRef(false);

  useEffect(() => {
    let active = true;
    api.get("/dataset")
      .then(({ data }) => {
        if (active) setActiveDataset(data);
      })
      .catch((requestError) => {
        if (active) setError(requestError.response?.data?.detail || requestError.message || "Unable to load active dataset");
      });
    return () => { active = false; };
  }, []);

  const upload = async (event) => {
    event.preventDefault();
    if (uploadInProgress.current) return;
    if (publicDemoMode) return;
    if (!file) return setError("Select a CSV file.");
    const form = new FormData();
    form.append("file", file);
    form.append("is_synthetic", String(synthetic));
    uploadInProgress.current = true;
    setLoading(true);
    setError("");
    try {
      const { data } = await api.post("/dataset/upload", form, {
        timeout: 300000,
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(data);
      setActiveDataset(data.dataset);
      window.dispatchEvent(new Event("dataset-uploaded"));
    } catch (requestError) {
      if (requestError.code === "ECONNABORTED" || requestError.message?.includes("timeout")) {
        setError("Dataset upload timed out. The server may still be validating or retraining; please wait and check the dataset status before retrying.");
      } else {
        const detail = requestError.response?.data?.detail;
        setError(typeof detail === "string" ? detail : detail?.message || requestError.message || "Dataset upload failed.");
      }
    } finally {
      uploadInProgress.current = false;
      setLoading(false);
    }
  };

  return (
    <>
      <PageHeader title="Dataset Management" subtitle="Upload and validate a campus energy CSV" />
      <div className="grid two">
        <Card title="Upload dataset">
          {publicDemoMode && <div className="error-state"><AlertTriangle /> Dataset upload and model retraining are disabled in public demonstration mode.</div>}
          <form className="upload" onSubmit={upload}>
            <label className="drop"><UploadCloud /><strong>{file?.name || "Choose CSV file"}</strong><input type="file" accept=".csv,text/csv" disabled={publicDemoMode} onChange={(event) => setFile(event.target.files?.[0])} /></label>
            <label className="checkbox"><input type="checkbox" checked={synthetic} disabled={publicDemoMode} onChange={(event) => setSynthetic(event.target.checked)} /> Dataset is synthetic demonstration data</label>
            {loading && <div className="loading" role="status"><RefreshCw className="spin" /> Validating dataset and retraining Random Forest model...</div>}
            <button className="primary" disabled={loading || publicDemoMode}>{loading ? "Please wait..." : "Upload & retrain"}</button>
          </form>
        </Card>
        <Card title="Upload result">
          {error && <div className="error-state"><AlertTriangle /> {error}</div>}
          {(activeDataset || result?.dataset) ? (
            <dl className="details">
              {result?.status && <div><dt>Status</dt><dd>{result.status}</dd></div>}
              <div><dt>Filename</dt><dd>{(activeDataset || result?.dataset)?.filename}</dd></div>
              <div><dt>Dataset type</dt><dd>{(activeDataset || result?.dataset)?.is_synthetic ? "Synthetic" : "Real campus data"}</dd></div>
              <div><dt>Dataset</dt><dd>{(activeDataset || result?.dataset)?.dataset_label}</dd></div>
              <div><dt>Rows</dt><dd>{(activeDataset || result?.dataset)?.row_count}</dd></div>
              <div><dt>Buildings</dt><dd>{(activeDataset || result?.dataset)?.building_count}</dd></div>
              <div><dt>Date range</dt><dd>{(activeDataset || result?.dataset)?.date_start} to {(activeDataset || result?.dataset)?.date_end}</dd></div>
              <div><dt>Uploaded at</dt><dd>{(activeDataset || result?.dataset)?.uploaded_at_utc}</dd></div>
            </dl>
          ) : <Empty text="No active dataset available" />}
        </Card>
      </div>
    </>
  );
}

function About() {
  return (
    <>
      <PageHeader title="About Campus Energy AI" subtitle="Project overview and methodology" />
      <div className="grid two">
        <Card title="Project"><p>Smart Energy Consumption Forecasting for Campus Buildings is an end-to-end application for monitoring, analyzing, and forecasting daily electricity use across campus buildings.</p><p>It uses an existing FastAPI backend, SQLite data store, processed dataset, and Random Forest model. Predictions are generated by the live backend.</p></Card>
        <Card title="Technology"><ul className="tech"><li>React + Vite</li><li>FastAPI</li><li>Random Forest Regressor</li><li>SQLite + CSV</li><li>Recharts</li></ul></Card>
        <Card title="Synthetic data notice" className="notice"><p>When the active dataset is synthetic, dashboards and forecasts are clearly labelled. Synthetic demonstration performance is not evidence of real-world performance.</p></Card>
        <Card title="Forecast methodology"><p>The backend uses recursive 1, 7, and 30-day forecasts with lag and calendar features. Forecast values should be interpreted as operational estimates, not guaranteed usage.</p></Card>
      </div>
    </>
  );
}

export default function App() {
  const [open, setOpen] = useState(false);
  return (
    <div className="app-shell">
      <aside className={open ? "sidebar open" : "sidebar"}>
        <div className="brand"><div className="brand-mark"><Leaf /></div><div><strong>Campus Energy</strong><small>AI Forecasting</small></div><button className="close" onClick={() => setOpen(false)}><X /></button></div>
        <nav>{nav.map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === "/"} onClick={() => setOpen(false)}><Icon />{label}</NavLink>)}</nav>
        <div className="sidebar-foot">Smart campus operations</div>
      </aside>
      <main>
        <div className="topbar"><button className="menu" onClick={() => setOpen(true)}><Menu /></button><span>Campus Energy AI</span></div>
        <div className="content">
          <Suspense fallback={<RouteLoading />}>
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/buildings" element={<Buildings />} />
              <Route path="/forecast" element={<Forecast />} />
              <Route path="/analytics" element={<Analytics />} />
              <Route path="/model" element={<ModelPerformance />} />
              <Route path="/alerts" element={<Alerts />} />
              <Route path="/dataset" element={<DatasetManagement />} />
              <Route path="/about" element={<About />} />
            </Routes>
          </Suspense>
        </div>
      </main>
    </div>
  );
}
