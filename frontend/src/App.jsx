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
  const [modelReady, setModelReady] = useState(null);
  const [datasetLoading, setDatasetLoading] = useState(true);
  const [datasetError, setDatasetError] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const uploadInProgress = useRef(false);

  useEffect(() => {
    let active = true;
    Promise.allSettled([api.get("/dataset"), api.get("/health")])
      .then(([datasetResult, healthResult]) => {
        if (!active) return;
        if (datasetResult.status === "fulfilled") {
          setActiveDataset(datasetResult.value.data);
        } else {
          const requestError = datasetResult.reason;
          setDatasetError(requestError.response?.data?.detail || requestError.message || "Unable to load active dataset");
        }
        if (healthResult.status === "fulfilled") {
          setModelReady(healthResult.value.data.model_ready);
        }
      })
      .finally(() => {
        if (active) setDatasetLoading(false);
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
      api.get("/health").then(({ data: healthData }) => setModelReady(healthData.model_ready)).catch(() => setModelReady(null));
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
    <div className="dataset-management-page">
      <PageHeader
        title="Dataset Management"
        subtitle={publicDemoMode ? "View the active demonstration dataset" : "Upload and validate a campus energy CSV"}
      />

      {datasetLoading ? (
        <div className="dataset-loading" role="status"><RefreshCw className="spin" /> Loading active dataset...</div>
      ) : datasetError ? (
        <div className="dataset-api-error" role="alert"><AlertTriangle /> <div><strong>Dataset information unavailable</strong><p>{datasetError}</p></div></div>
      ) : (
        <>
          {publicDemoMode && (
            <div className="dataset-demo-note" role="note">
              <Info />
              <div>
                <strong>Synthetic demonstration dataset</strong>
                <p>This public application uses a synthetic demonstration dataset. Dataset upload and model retraining are disabled.</p>
              </div>
            </div>
          )}

          <section className={`dataset-overview-grid ${publicDemoMode ? "public-demo" : ""}`}>
            {!publicDemoMode && (
              <Card title="Upload dataset">
                <form className="upload" onSubmit={upload}>
                  <label className="drop"><UploadCloud /><strong>{file?.name || "Choose CSV file"}</strong><input type="file" accept=".csv,text/csv" onChange={(event) => setFile(event.target.files?.[0])} /></label>
                  <label className="checkbox"><input type="checkbox" checked={synthetic} onChange={(event) => setSynthetic(event.target.checked)} /> Dataset is synthetic demonstration data</label>
                  {loading && <div className="dataset-action-loading" role="status"><RefreshCw className="spin" /> Validating dataset and retraining Random Forest model...</div>}
                  <button className="primary" disabled={loading}>{loading ? "Please wait..." : "Upload & retrain"}</button>
                </form>
              </Card>
            )}

            <Card title="Active dataset">
              {error && <div className="dataset-action-error" role="alert"><AlertTriangle /> {error}</div>}
              {activeDataset ? (
                <dl className="dataset-details">
                  {result?.status && <div><dt>Status</dt><dd>{result.status}</dd></div>}
                  <div><dt>Filename</dt><dd>{activeDataset.filename}</dd></div>
                  <div><dt>Dataset type</dt><dd>{activeDataset.is_synthetic ? "Synthetic" : "Real campus data"}</dd></div>
                  <div><dt>Total records</dt><dd>{activeDataset.row_count?.toLocaleString()}</dd></div>
                  <div><dt>Buildings</dt><dd>{activeDataset.building_count?.toLocaleString()}</dd></div>
                  <div><dt>Date range</dt><dd>{activeDataset.date_start || "—"} to {activeDataset.date_end || "—"}</dd></div>
                  <div><dt>Model status</dt><dd><span className={`dataset-model-status ${modelReady === true ? "ready" : modelReady === false ? "not-ready" : "unavailable"}`}>{modelReady === true ? "Ready" : modelReady === false ? "Not ready" : "Unavailable"}</span></dd></div>
                </dl>
              ) : <Empty text="No active dataset available" />}
            </Card>
          </section>

          <Card title="Dataset columns" className="dataset-columns-card">
            <div className="table-wrap">
              <table className="dataset-columns-table">
                <thead><tr><th>Column</th><th>Type</th><th>Description</th></tr></thead>
                <tbody>
                  <tr><td><code>timestamp</code></td><td>Date</td><td>Daily observation date</td></tr>
                  <tr><td><code>building_id</code></td><td>Identifier</td><td>Campus building identifier</td></tr>
                  <tr><td><code>building_name</code></td><td>Text</td><td>Human-readable campus building name</td></tr>
                  <tr><td><code>energy_consumption_kwh</code></td><td>Numeric</td><td>Daily energy consumption in kilowatt-hours</td></tr>
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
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
