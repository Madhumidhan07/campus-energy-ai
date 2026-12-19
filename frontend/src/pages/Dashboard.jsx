import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, Kpi, PageHeader, PageState, useGet } from "../components";

export default function Dashboard() {
  const { data, loading, error } = useGet("/dashboard");
  if (loading || error) return <PageState loading={loading} error={error} />;
  return (
    <>
      <PageHeader title="Campus Energy Dashboard" subtitle={`Latest data: ${data.latest_date}`} dataset={data.dataset} />
      <div className="kpis">
        <Kpi label="Total Consumption" value={data.total_energy_consumption_kwh?.toLocaleString()} unit="kWh" />
        <Kpi label="Buildings" value={data.building_count} />
        <Kpi label="Latest Day" value={data.latest_daily_consumption_kwh?.toLocaleString()} unit="kWh" />
        <Kpi label="Tomorrow Forecast" value={data.tomorrow_forecast_kwh?.toLocaleString()} unit="kWh" />
      </div>
      <div className="grid two">
        <Card title="Building consumption">
          <div className="chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.building_stats}>
                <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="building_name" hide /><YAxis />
                <Tooltip /><Bar dataKey="latest_kwh" fill="#10b981" name="Latest kWh" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Recent alerts">
          {data.recent_alerts?.length ? (
            <div className="table-wrap">
              <table><thead><tr><th>Building</th><th>Date</th><th>Excess</th></tr></thead>
                <tbody>{data.recent_alerts.slice(0, 8).map((alert, index) => (
                  <tr key={index}><td>{alert.building_name}</td><td>{alert.date}</td><td>{alert.excess_kwh?.toFixed(1)} kWh</td></tr>
                ))}</tbody>
              </table>
            </div>
          ) : <div className="empty">No recent alerts</div>}
        </Card>
      </div>
    </>
  );
}
