import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, PageHeader, PageState, downloadCsv, useGet } from "../components";

export default function Buildings() {
  const buildings = useGet("/buildings");
  const [selected, setSelected] = useState("");
  useEffect(() => {
    if (!selected && buildings.data?.buildings?.length) setSelected(buildings.data.buildings[0].building_id);
  }, [buildings.data, selected]);
  const history = useGet(selected ? `/history/${selected}?days=90` : "/history/BLD-01?days=1");
  if (buildings.loading || buildings.error) return <PageState loading={buildings.loading} error={buildings.error} />;
  return (
    <>
      <PageHeader title="Campus Buildings" subtitle="Configured buildings and 90-day histories" dataset={buildings.data.dataset} />
      <div className="building-layout">
        <div className="building-list">{buildings.data.buildings.map((building) => (
          <button key={building.building_id} className={selected === building.building_id ? "active" : ""} onClick={() => setSelected(building.building_id)}>
            <strong>{building.building_name}</strong><span>{building.building_id}</span><small>{building.mean_daily_kwh?.toFixed(1)} kWh/day</small>
          </button>
        ))}</div>
        <Card title={history.data?.building_name || "Building history"} action={history.data && <button className="ghost" onClick={() => downloadCsv(`${selected}-history.csv`, history.data.history)}><Download /> Export</button>}>
          <PageState loading={history.loading} error={history.error}>
            {history.data?.history && <div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={history.data.history}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="timestamp" tickFormatter={(value) => value.slice(5)} /><YAxis /><Tooltip /><Line type="monotone" dataKey="energy_consumption_kwh" stroke="#10b981" name="kWh" /></LineChart></ResponsiveContainer></div>}
          </PageState>
        </Card>
      </div>
    </>
  );
}
