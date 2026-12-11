import { useEffect, useState } from 'react';
import { Activity, ArrowDownToLine, Clock3, Database, FlaskConical, Gauge, Play } from 'lucide-react';
import { evaluateDataset, getDashboardStats, imageUrl } from '../api/cbirApi';
import ComparisonChart from '../components/ComparisonChart';

function Metric({ icon: Icon, label, value }) { return <div className="metric-card"><span className="metric-icon"><Icon size={17} /></span><span className="eyebrow">{label}</span><strong>{value}</strong></div>; }

export default function DashboardPage() {
  const [stats, setStats] = useState(null);
  const [model, setModel] = useState('both');
  const [preprocessMode, setPreprocessMode] = useState('raw');
  const [compareModes, setCompareModes] = useState(false);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const refresh = () => getDashboardStats().then(setStats).catch((err) => setError(err.message));
  useEffect(() => { refresh(); }, []);
  async function runEvaluation() {
    setBusy(true); setError('');
    try { const data = await evaluateDataset({ model, preprocess_mode: compareModes ? 'all' : preprocessMode, compare_all_modes: compareModes, top_ks: [3, 5, 10] }); setReport(data.reports); await refresh(); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  const metricModel = model === 'both' ? stats?.models?.resnet50 : stats?.models?.[model];
  const accuracy = metricModel?.accuracy ?? metricModel?.top1_accuracy;
  const precision = metricModel?.precision;
  const avgLatency = metricModel?.avg_latency_ms ?? metricModel?.average_latency_ms;
  const reports = report || [];
  const reportLatency = (item) => item.avg_latency_ms ?? item.average_latency_ms;
  const formatPercent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
  // Derive per-class TP/FP/FN (and aggregate TN) from the multiclass confusion matrix.
  function deriveCounts(item) {
    const matrix = item.matrix || [];
    const labels = item.labels || [];
    const total = matrix.reduce((sum, row) => sum + row.reduce((a, b) => a + b, 0), 0);
    let tp = 0, fp = 0, fn = 0, precisionSum = 0, precisionCount = 0;
    const perClass = labels.map((label, i) => {
      const classTp = matrix[i]?.[i] ?? 0;
      const classFp = matrix.reduce((sum, row) => sum + (row[i] ?? 0), 0) - classTp;
      const classFn = (matrix[i] || []).reduce((a, b) => a + b, 0) - classTp;
      const denom = classTp + classFp;
      tp += classTp; fp += classFp; fn += classFn;
      if (denom > 0) { precisionSum += classTp / denom; precisionCount += 1; }
      return { label, tp: classTp, fp: classFp, fn: classFn };
    });
    return { total, tp, fp, fn, tn: Math.max(total - tp - fp - fn, 0), perClass, precision: precisionCount ? precisionSum / precisionCount : null };
  }
  return (
    <main className="page-shell dashboard-page">
      <section className="dashboard-heading"><div><div className="eyebrow"><span className="live-dot" /> MODEL BENCHMARK</div><h1>Benchmark</h1></div><div className="run-controls"><select aria-label="Models to evaluate" value={model} onChange={(e) => setModel(e.target.value)}><option value="both">Both models</option><option value="resnet50">ResNet-50</option><option value="mobilenetv3">MobileNetV3Small</option></select><select aria-label="Preprocessing mode" value={preprocessMode} disabled={compareModes} onChange={(e) => setPreprocessMode(e.target.value)}><option value="raw">P0: Raw / Baseline</option><option value="cropping">P1: Auto-Cropping</option><option value="clahe">P2: CLAHE</option><option value="thresholding">P3: Thresholding</option><option value="combined">P4: Combined</option></select><label className="compare-mode-toggle"><input type="checkbox" checked={compareModes} onChange={(e) => setCompareModes(e.target.checked)} /> Compare P0–P4</label><button className="primary-button compact" onClick={runEvaluation} disabled={busy}>{busy ? <span className="spinner" /> : <Play size={15} />}{busy ? 'Evaluating…' : 'Run benchmark'}</button></div></section>
      {error && <div className="error-banner" role="alert">{error}</div>}
      <div className="metrics-grid"><Metric icon={Database} label="DATASET IMAGES" value={stats?.total_images ?? '—'} /><Metric icon={Activity} label="ACCURACY" value={formatPercent(accuracy)} /><Metric icon={Gauge} label="PRECISION" value={formatPercent(precision)} /><Metric icon={Clock3} label="AVG LATENCY" value={avgLatency == null ? '—' : `${Number(avgLatency).toFixed(2)} ms`} /></div>
      <div className="dashboard-grid"><ComparisonChart stats={stats?.models} /><section className="protocol-card"><div className="section-heading"><div><span className="eyebrow">MODEL METRICS</span><h3>Comparison</h3></div><FlaskConical size={20} className="protocol-icon" /></div><div className="protocol-list"><div><span>01</span><p><strong>ResNet-50</strong><small>{formatPercent(stats?.models?.resnet50?.top1_accuracy ?? stats?.models?.resnet50?.accuracy)} · {stats?.models?.resnet50?.average_latency_ms == null ? '—' : `${Number(stats.models.resnet50.average_latency_ms).toFixed(2)} ms`}</small></p></div><div><span>02</span><p><strong>MobileNetV3Small</strong><small>{formatPercent(stats?.models?.mobilenetv3?.top1_accuracy ?? stats?.models?.mobilenetv3?.accuracy)} · {stats?.models?.mobilenetv3?.average_latency_ms == null ? '—' : `${Number(stats.models.mobilenetv3.average_latency_ms).toFixed(2)} ms`}</small></p></div><div><span>03</span><p><strong>References</strong><small>{stats?.reference_count ?? '—'} · Test {stats?.query_count ?? '—'}</small></p></div></div></section></div>
      {reports.length > 0 && <section className="report-section"><div className="section-heading"><div><span className="eyebrow">LATEST RUN</span><h3>Evaluation Logs</h3></div></div><div className="evaluation-table-wrap"><table className="evaluation-table"><thead><tr><th>Model</th><th>Preprocess</th><th>Top-K</th><th>TP</th><th>TN</th><th>FP</th><th>FN</th><th>Accuracy</th><th>Precision</th><th>Latency</th><th>Export</th></tr></thead><tbody>{reports.map((item) => { const counts = deriveCounts(item); return <tr key={`${item.model}-${item.preprocess_mode}-${item.top_k}`}><td>{item.model === 'resnet50' ? 'ResNet-50' : 'MobileNetV3Small'}</td><td>{item.preprocess_mode || 'raw'}</td><td>{item.top_k ?? 5}</td><td>{item.tp ?? counts.tp}</td><td>{item.tn ?? counts.tn}</td><td>{item.fp ?? counts.fp}</td><td>{item.fn ?? counts.fn}</td><td>{formatPercent(item.accuracy)}</td><td>{formatPercent(item.precision ?? counts.precision)}</td><td>{reportLatency(item) == null ? '—' : `${Number(reportLatency(item)).toFixed(2)} ms`}</td><td><a href={imageUrl(item.csv_url)} download aria-label={`Export ${item.model} CSV`}><ArrowDownToLine size={15} /> CSV</a></td></tr> })}</tbody></table></div><div className="report-grid">{reports.map((item) => <article className="matrix-card" key={`${item.model}-${item.preprocess_mode}-${item.top_k}-matrix`}><div className="matrix-head"><div><strong>{item.model === 'resnet50' ? 'ResNet-50' : 'MobileNetV3Small'}</strong><span>{item.evaluated} queries · {reportLatency(item) == null ? '—' : `${Number(reportLatency(item)).toFixed(2)} ms`}</span></div><div className="accuracy-chip">{formatPercent(item.accuracy)}<small>ACCURACY</small></div></div><div className="matrix-wrap"><table><thead><tr><th>Actual \ Pred.</th>{item.labels.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{item.matrix.map((row, i) => <tr key={item.labels[i]}><th>{item.labels[i]}</th>{row.map((value, j) => <td className={i === j ? 'diagonal' : ''} key={j}>{value}</td>)}</tr>)}</tbody></table></div><div className="downloads"><a href={imageUrl(item.csv_url)} download><ArrowDownToLine size={14} /> CSV</a><a href={imageUrl(item.json_url)} download><ArrowDownToLine size={14} /> JSON</a></div>{item.class_predictions && <details className="predictions-details"><summary>Predictions ({item.class_predictions.length})</summary><div className="predictions-list">{item.class_predictions.map((prediction) => <div key={prediction.image_name}><img src={imageUrl(prediction.image_url)} alt={prediction.image_name} loading="lazy" /><span>{prediction.image_name}</span><span>{prediction.actual}</span><strong className={prediction.actual === prediction.predicted ? 'prediction-correct' : 'prediction-mismatch'}>{prediction.predicted}</strong></div>)}</div></details>}</article>)}</div></section>}
    </main>
  );
}
