import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

export default function ComparisonChart({ stats }) {
  const data = [
    { model: 'ResNet-50', accuracy: ((stats?.resnet50?.top1_accuracy ?? stats?.resnet50?.accuracy) ?? 0) * 100, latency: (stats?.resnet50?.average_latency_ms ?? stats?.resnet50?.avg_latency_ms) ?? 0 },
    { model: 'MobileNetV3', accuracy: ((stats?.mobilenetv3?.top1_accuracy ?? stats?.mobilenetv3?.accuracy) ?? 0) * 100, latency: (stats?.mobilenetv3?.average_latency_ms ?? stats?.mobilenetv3?.avg_latency_ms) ?? 0 },
  ];
  return (
    <div className="chart-card">
      <div className="section-heading"><div><span className="eyebrow">MODEL COMPARISON</span><h3>Retrieval performance</h3></div><span className="chart-note">Recorded searches</span></div>
      <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 12, right: 8, left: -18, bottom: 4 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" /><XAxis dataKey="model" axisLine={false} tickLine={false} tick={{ fill: '#697981', fontSize: 12 }} /><YAxis yAxisId="left" axisLine={false} tickLine={false} tick={{ fill: '#87949a', fontSize: 11 }} /><YAxis yAxisId="right" orientation="right" axisLine={false} tickLine={false} tick={{ fill: '#87949a', fontSize: 11 }} /><Tooltip contentStyle={{ borderRadius: 12, border: '1px solid #e6edef', boxShadow: '0 8px 24px #173e5012' }} /><Legend iconType="circle" /><Bar yAxisId="left" dataKey="accuracy" name="Top-1 accuracy (%)" fill="#00685f" radius={[4, 4, 0, 0]} maxBarSize={48} /><Bar yAxisId="right" dataKey="latency" name="Latency (ms)" fill="#213145" radius={[4, 4, 0, 0]} maxBarSize={48} /></BarChart></ResponsiveContainer></div>
    </div>
  );
}
