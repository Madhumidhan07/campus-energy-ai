import { useEffect, useState } from "react";
import { AlertTriangle, Download, RefreshCw, TrendingUp } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import api from "../api";
import { Card, Kpi, PageHeader, downloadCsv, useGet } from "../components";

const inflight = new Map();

function getForecast(buildingId, days) {
  const key = `${buildingId}:${days}`;
  if (!inflight.has(key)) {
    const request = api.post("/forecast", { building_id: buildingId, forecast_days: days }).finally(() => inflight.delete(key));
    inflight.set(key, request);
  }
  return inflight.get(key);
}

export default function Forecast() {
  const buildings = useGet("/buildings");
  const [buildingId, setBuildingId] = useState("");
  const [days, setDays] = useState(7);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!buildingId && buildings.data?.buildings?.length) setBuildingId(buildings.data.buildings[0].building_id);
  }, [buildings.data, buildingId]);

  useEffect(() => {
    if (!buildingId) return;
    let active = true;
    setLoading(true);
    setError("");
    getForecast(buildingId, days)
      .then(({ data }) => { if (active) setResult(data); })
      .catch((requestError) => { if (active) setError(requestError.response?.data?.detail || requestError.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [buildingId, days]);

  return (
    <>
      <PageHeader title="Energy Forecast" subtitle="Recursive Random Forest forecasts" dataset={result?.dataset_label ? { is_synthetic: result.is_synthetic_dataset, dataset_label: result.dataset_label } : buildings.data?.dataset} />
      <Card>
        <div className="controls">
          <label>Building<select value={buildingId} onChange={(event) => setBuildingId(event.target.value)}>{buildings.data?.buildings?.map((building) => <option key={building.building_id} value={building.building_id}>{building.building_name}</option>)}</select></label>
          <label>Forecast horizon<select value={days} onChange={(event) => setDays(Number(event.target.value))}><option value="1">1 day</option><option value="7">7 days</option><option value="30">30 days</option></select></label>
        </div>
      </Card>
      {error && <div className="error-state"><AlertTriangle /> {error}</div>}
      {loading ? <div className="loading"><RefreshCw className="spin" /> Generating forecast...</div> : result && (
        <>
          <div className="kpis"><Kpi label="Average Daily" value={result.average_daily_kwh?.toFixed(1)} unit="kWh" /><Kpi label="Total Predicted" value={result.total_predicted_kwh?.toFixed(1)} unit="kWh" /></div>
          <Card title="Forecast" action={<button className="ghost" onClick={() => downloadCsv(`${buildingId}-${days}-day-forecast.csv`, result.forecasts)}><Download /> Export</button>}>
            <div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={result.forecasts}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="date" tickFormatter={(value) => value.slice(5)} /><YAxis /><Tooltip /><Area type="monotone" dataKey="predicted_kwh" stroke="#10b981" fill="#d1fae5" name="Predicted kWh" /></AreaChart></ResponsiveContainer></div>
          </Card>
        </>
      )}
    </>
  );
}
