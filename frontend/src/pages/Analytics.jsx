import { Bar, BarChart, CartesianGrid, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, PageHeader, PageState, useGet } from "../components";

export default function Analytics() {
  const { data, loading, error } = useGet("/analytics");
  if (loading || error) return <PageState loading={loading} error={error} />;
  const buildingData = data.building_wise_consumption || [];
  const weekday = data.weekday_vs_weekend ? Object.entries(data.weekday_vs_weekend).map(([name, value]) => ({ name, value })) : [];
  return (
    <>
      <PageHeader title="Energy Analytics" subtitle="Consumption trends and patterns" dataset={data.dataset} />
      <div className="grid two">
        <Card title="Daily consumption"><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={data.daily_summary || []}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="date" hide /><YAxis /><Tooltip /><Line dataKey="energy_consumption_kwh" stroke="#10b981" /></LineChart></ResponsiveContainer></div></Card>
        <Card title="Building-wise consumption"><div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={buildingData}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="building_name" /><YAxis /><Tooltip /><Bar dataKey="total_kwh" fill="#0f766e" /></BarChart></ResponsiveContainer></div></Card>
        <Card title="Weekday vs weekend"><div className="chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={weekday} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={90} fill="#10b981" label /><Tooltip /></PieChart></ResponsiveContainer></div></Card>
        <Card title="Peak consumption">{data.peak_consumption && <dl className="details">{Object.entries(data.peak_consumption).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{typeof value === "number" ? value.toLocaleString() : String(value)}</dd></div>)}</dl>}</Card>
      </div>
    </>
  );
}
