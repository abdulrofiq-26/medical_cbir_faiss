import { useEffect, useState } from 'react';
import { Activity, ArrowDownToLine, Clock3, Database, FlaskConical, Gauge, Play } from 'lucide-react';
import { evaluateDataset, getDashboardStats } from '../api/cbirApi';
import ComparisonChart from '../components/ComparisonChart';
import { imageUrl } from '../api/cbirApi';

function Metric({ icon: Icon, label, value, note }) { return <div className="metric-card"><span className="metric-icon"><Icon size={17} /></span><span className="eyebrow">{label}</span><strong>{value}</strong><small>{note}</small></div>; }

export default function DashboardPage() {
  const [stats, setStats] = useState(null);
  const [model, setModel] = useState('both');
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const refresh = () => getDashboardStats().then(setStats).catch((err) => setError(err.message));
  useEffect(() => { refresh(); }, []);
  async function runEvaluation() {
    setBusy(true); setError('');
    try { const data = await evaluateDataset({ model, top_k: 5 }); setReport(data.reports); await refresh(); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  const searches = (stats?.models?.resnet50?.searches || 0) + (stats?.models?.mobilenetv3?.searches || 0);
  return (
    <main className="page-shell dashboard-page">
      <section className="dashboard-heading"><div><div className="eyebrow"><span className="live-dot" /> EXPERIMENT TELEMETRY</div><h1>Benchmark <em>overview.</em></h1><p>Evaluate retrieval quality on the held-out Mini-MIAS test split and compare model performance.</p></div><div className="run-controls"><select aria-label="Models to evaluate" value={model} onChange={(e) => setModel(e.target.value)}><option value="both">Compare both models</option><option value="resnet50">ResNet-50</option><option value="mobilenetv3">MobileNetV3Small</option></select><button className="primary-button compact" onClick={runEvaluation} disabled={busy}>{busy ? <span className="spinner" /> : <Play size={15} />}{busy ? 'Evaluating…' : 'Run evaluation'}</button></div></section>
      {error && <div className="error-banner">{error}</div>}
      <div className="metrics-grid"><Metric icon={Database} label="DATASET IMAGES" value={stats?.total_images ?? '—'} note={`${stats?.reference_count ?? 0} reference · ${stats?.query_count ?? 0} test`} /><Metric icon={Activity} label="RECORDED SEARCHES" value={searches} note="Across both extractors" /><Metric icon={Gauge} label="RESNET-50 LATENCY" value={stats?.models?.resnet50?.average_latency_ms == null ? '—' : `${stats.models.resnet50.average_latency_ms.toFixed(2)} ms`} note="Mean FAISS query time" /><Metric icon={Clock3} label="MOBILENETV3 LATENCY" value={stats?.models?.mobilenetv3?.average_latency_ms == null ? '—' : `${stats.models.mobilenetv3.average_latency_ms.toFixed(2)} ms`} note="Mean FAISS query time" /></div>
      <div className="dashboard-grid"><ComparisonChart stats={stats?.models} /><section className="protocol-card"><div className="section-heading"><div><span className="eyebrow">EXPERIMENT PROTOCOL</span><h3>Evaluation setup</h3></div><FlaskConical size={20} className="protocol-icon" /></div><div className="protocol-list"><div><span>01</span><p><strong>Feature extractors</strong><small>ImageNet weights · global average pooling</small></p></div><div><span>02</span><p><strong>Vector dimensions</strong><small>ResNet-50: 2048 · MobileNetV3: 576</small></p></div><div><span>03</span><p><strong>Similarity index</strong><small>FAISS IndexIDMap · IndexFlatL2</small></p></div><div><span>04</span><p><strong>Classification</strong><small>Top-5 majority vote · held-out test split</small></p></div></div></section></div>
      {report && <section className="report-section"><div className="section-heading"><div><span className="eyebrow">LATEST RUN</span><h3>Confusion matrix results</h3></div></div><div className="report-grid">{report.map((item) => <article className="matrix-card" key={item.model}><div className="matrix-head"><div><strong>{item.model === 'resnet50' ? 'ResNet-50' : 'MobileNetV3Small'}</strong><span>{item.evaluated} queries · {item.average_latency_ms.toFixed(2)} ms mean latency</span></div><div className="accuracy-chip">{(item.accuracy * 100).toFixed(1)}%<small>ACCURACY</small></div></div><div className="matrix-wrap"><table><thead><tr><th>Actual \ Pred.</th>{item.labels.map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{item.matrix.map((row, i) => <tr key={item.labels[i]}><th>{item.labels[i]}</th>{row.map((value, j) => <td className={i === j ? 'diagonal' : ''} key={j}>{value}</td>)}</tr>)}</tbody></table></div><div className="downloads"><a href={imageUrl(item.csv_url)} download><ArrowDownToLine size={14} /> CSV</a><a href={imageUrl(item.json_url)} download><ArrowDownToLine size={14} /> JSON</a></div>{item.class_predictions && <details className="predictions-details"><summary>Review per-image predictions ({item.class_predictions.length})</summary><div className="predictions-list">{item.class_predictions.map((prediction) => <div key={prediction.image_name}><img src={imageUrl(prediction.image_url)} alt={prediction.image_name} loading="lazy" /><span>{prediction.image_name}</span><span>{prediction.actual}</span><strong className={prediction.actual === prediction.predicted ? 'prediction-correct' : 'prediction-mismatch'}>{prediction.predicted}</strong></div>)}</div></details>}</article>)}</div></section>}
      <p className="dashboard-note">Latency measures FAISS index search time only; feature extraction is excluded. Evaluation uses class majority vote and is intended for academic benchmarking, not clinical use.</p>
    </main>
  );
}
