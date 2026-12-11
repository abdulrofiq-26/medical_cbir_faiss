import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Clock3, Database, FileImage, Search, SlidersHorizontal, Upload, X } from 'lucide-react';
import { getDatasetSummary, getHealth, imageUrl, searchSimilar, searchUploadedImage } from '../api/cbirApi';
import ImageResultCard from '../components/ImageResultCard';

function TriageCard({ results }) {
  const items = results || [];
  const counts = { malignant: 0, benign: 0, normal: 0 };
  let distanceSum = 0;
  items.forEach((item) => {
    const label = String(item.category_label ?? item.class_label ?? '').toLowerCase();
    if (label in counts) counts[label] += 1;
    const distance = Number(item.distance);
    if (Number.isFinite(distance)) distanceSum += distance;
  });
  const total = items.length || 1;
  const pct = (count) => `${((count / total) * 100).toFixed(0)}%`;
  return (
    <div className="triage-card">
      <span className="eyebrow">TRIAGE ALIGNMENT</span>
      <p><strong>{counts.malignant} of {items.length}</strong> matches confirm malignant pathology. Mean L2 radius: <strong className="mono">{distanceSum ? (distanceSum / total).toFixed(3) : '—'}</strong>.</p>
      <div className="consensus-row"><span>PATHOLOGY CONSENSUS</span><span className="consensus-value">{pct(counts.malignant)} MALIGNANT</span></div>
      <div className="consensus-bar">
        <div className="seg malignant" style={{ width: `${(counts.malignant / total) * 100}%` }} />
        <div className="seg benign" style={{ width: `${(counts.benign / total) * 100}%` }} />
        <div className="seg normal" style={{ width: `${(counts.normal / total) * 100}%` }} />
      </div>
      <div className="consensus-legend"><span>{counts.malignant} Malignant</span><span>{counts.benign} Benign</span><span>{counts.normal} Normal</span></div>
    </div>
  );
}

export default function SearchPage() {
  const [summary, setSummary] = useState(null);
  const [selected, setSelected] = useState('');
  const [model, setModel] = useState('resnet50');
  const [preprocessMode, setPreprocessMode] = useState('raw');
  const [topK, setTopK] = useState(8);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [sourceMode, setSourceMode] = useState('dataset');
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadPreview, setUploadPreview] = useState('');
  const [dragging, setDragging] = useState(false);
  const [indexStatus, setIndexStatus] = useState({ resnet50: null, mobilenetv3: null });
  const [setupMessage, setSetupMessage] = useState('');
  const fileInput = useRef(null);

  async function refreshIndexStatus() {
    try {
      const health = await getHealth();
      setIndexStatus(health.indexes || {});
      const anyIndex = Object.values(health.indexes || {}).some((modes) => typeof modes === 'object' && Object.values(modes).some(Boolean));
      if (!health.dataset_ready) setSetupMessage('Dataset referensi belum disiapkan. Jalankan backend/scripts/prepare_mias.py lalu backend/scripts/seed_and_index.py.');
      else if (!anyIndex) setSetupMessage('Indeks FAISS belum dibuat. Jalankan perintah seed_and_index.py sebelum melakukan pencarian.');
      else setSetupMessage('');
    } catch (err) {
      setSetupMessage(`Backend API belum dapat dihubungi: ${err.message}`);
    }
  }

  useEffect(() => {
    refreshIndexStatus();
    getDatasetSummary().then((data) => {
      setSummary(data);
      if (data.queries?.length) setSelected(String(data.queries[0].id));
    }).catch((err) => setError(err.message));
  }, []);
  useEffect(() => {
    if (!uploadFile) { setUploadPreview(''); return undefined; }
    const objectUrl = URL.createObjectURL(uploadFile);
    setUploadPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [uploadFile]);

  const queryImage = summary?.queries?.find((item) => String(item.id) === selected);
  const activePreview = sourceMode === 'upload' ? uploadPreview : queryImage ? imageUrl(queryImage.image_url) : '';
  const canSearch = sourceMode === 'upload' ? Boolean(uploadFile) : Boolean(selected);

  function chooseFile(file) {
    setError('');
    setResult(null);
    if (!file) return;
    const supportedImage = file.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|tiff?|pgm|ppm|pbm)$/i.test(file.name);
    if (!supportedImage) { setError('Pilih file gambar yang valid (PNG, JPG, WEBP, BMP, TIFF, atau PGM).'); return; }
    if (file.size > 20 * 1024 * 1024) { setError('Ukuran gambar maksimal 20 MB.'); return; }
    setUploadFile(file);
    setSourceMode('upload');
  }

  async function runSearch(event) {
    event.preventDefault();
    if (!canSearch) return;
    setLoading(true);
    setError('');
    setResult(null);
    try {
      const response = sourceMode === 'upload'
        ? await searchUploadedImage(uploadFile, model, topK, preprocessMode)
        : await searchSimilar({ query_image_id: Number(selected), model, top_k: topK, preprocess_mode: preprocessMode });
      setResult(response);
    } catch (err) {
      setError(err.message);
      if (err.message.includes('Indeks') && (err.message.includes('belum tersedia') || err.message.includes('not valid'))) {
        await refreshIndexStatus();
      }
    } finally {
      setLoading(false);
    }
  }

  const previewData = result?.query_preview_base64
    ? (result.query_preview_base64.startsWith('data:') ? result.query_preview_base64 : `data:image/png;base64,${result.query_preview_base64}`)
    : '';
  const queryViewportImage = sourceMode === 'upload' ? (previewData || activePreview) : activePreview;
  const queryName = result?.query_image_name || uploadFile?.name || queryImage?.image_name;

  return (
    <main className="page-shell search-page">
      {setupMessage && <div className="setup-banner"><Database size={16} /><span>{setupMessage}</span></div>}
      <div className="search-layout">
        <aside className="control-panel">
          <div className="panel-title"><span className="icon-tile"><SlidersHorizontal size={17} /></span><div><span className="eyebrow">QUERY CASE</span><h2>Search setup</h2></div></div>
          <form onSubmit={runSearch}>
            <div className="source-tabs" role="tablist" aria-label="Query image source">
              <button type="button" role="tab" aria-selected={sourceMode === 'dataset'} className={sourceMode === 'dataset' ? 'source-tab active' : 'source-tab'} onClick={() => { setSourceMode('dataset'); setResult(null); setError(''); }}>Mini-MIAS</button>
              <button type="button" role="tab" aria-selected={sourceMode === 'upload'} className={sourceMode === 'upload' ? 'source-tab active' : 'source-tab'} onClick={() => { setSourceMode('upload'); setResult(null); setError(''); }}>Upload</button>
            </div>
            {sourceMode === 'dataset' ? <>
              <label className="field-label" htmlFor="query-image">Query Case</label>
              <select id="query-image" value={selected} onChange={(e) => { setSelected(e.target.value); setResult(null); }}><option value="">Choose case</option>{summary?.queries?.map((item) => <option key={item.id} value={item.id}>{item.image_name} · {item.class_label}</option>)}</select>
            </> : <>
              <label className="field-label" htmlFor="query-upload">Query Case</label>
              <input ref={fileInput} id="query-upload" className="file-input-hidden" type="file" accept="image/*,.pgm,.ppm,.pbm" onChange={(event) => chooseFile(event.target.files?.[0])} />
              <button type="button" className={`upload-dropzone${dragging ? ' drag-active' : ''}`} onClick={() => fileInput.current?.click()} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files?.[0]); }}>
                {uploadPreview && !/\.(pgm|ppm|pbm)$/i.test(uploadFile?.name || '') ? <img className="upload-preview" src={uploadPreview} alt="Selected mammogram" /> : <span className="upload-icon"><Upload size={19} /></span>}
                <strong>{uploadFile ? uploadFile.name : 'Choose image'}</strong>
                <span>{uploadFile ? `${(uploadFile.size / (1024 * 1024)).toFixed(2)} MB` : 'PNG · JPG · TIFF · PGM'}</span>
              </button>
              {uploadFile && <button type="button" className="clear-upload" onClick={() => { setUploadFile(null); setResult(null); if (fileInput.current) fileInput.current.value = ''; }}><X size={13} /> Remove</button>}
            </>}
            <label className="field-label" htmlFor="feature-model">Model</label>
            <select id="feature-model" value={model} onChange={(e) => { setModel(e.target.value); setResult(null); }}><option value="resnet50">ResNet-50 · 2048-D</option><option value="mobilenetv3">MobileNetV3Small · 576-D</option></select>
            <label className="field-label" htmlFor="preprocess-mode">Preprocessing Mode</label>
            <select id="preprocess-mode" value={preprocessMode} onChange={(e) => { setPreprocessMode(e.target.value); setResult(null); }}><option value="raw">P0: Raw / Baseline</option><option value="cropping">P1: Auto-Cropping</option><option value="clahe">P2: CLAHE</option><option value="thresholding">P3: Thresholding</option><option value="combined">P4: Combined</option></select>
            <div className="field-label range-label"><label htmlFor="top-k">Top-K</label><strong>{topK}</strong></div>
            <input id="top-k" type="range" min="1" max="20" value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
            <button className="primary-button" type="submit" disabled={!canSearch || loading}>{loading ? <span className="spinner" /> : <Search size={17} />}{loading ? 'Searching…' : 'Search'}<ArrowRight size={16} /></button>
          </form>
          {result && <TriageCard results={result.results} />}
          <div className={`panel-foot${indexStatus[model]?.[preprocessMode] === false ? ' index-missing' : ''}`}><Database size={15} /> {summary ? `${summary.reference_count} references · ${indexStatus[model]?.[preprocessMode] === false ? 'index missing' : 'FAISS'}` : 'Loading index'}</div>
        </aside>
        <section className="results-section">
          <div className="results-heading"><div><span className="eyebrow">SIMILARITY SEARCH</span><h2>Results</h2></div>{result && <div className="latency-badge"><Clock3 size={15} /><strong>{Number(result.latency_ms).toFixed(2)} ms</strong><span>LATENCY</span></div>}</div>
          {error && <div className="error-banner" role="alert">{error}</div>}
          <div className="query-comparison">
            <div className="query-stage">
              {queryViewportImage ? <img src={queryViewportImage} alt={queryName || 'Original query mammogram'} /> : <div className="viewport-empty"><FileImage size={26} /><span>Query Case</span></div>}
              <span className="viewport-name">Original Query{queryName ? ` · ${queryName}` : ''}</span>
            </div>
            <div className="query-stage">
              {result?.preprocessed_query_base64 ? <img src={imageUrl(result.preprocessed_query_base64)} alt={`Preprocessed query (${preprocessMode})`} /> : <div className="viewport-empty"><FileImage size={26} /><span>Run search to preview</span></div>}
              <span className="viewport-name">Preprocessed Query · {preprocessMode}</span>
            </div>
          </div>
          {result && <div className="result-status"><span className="model-chip">{result.model_used || model}</span><span>Top-{result.results.length}</span>{result.ephemeral_query && <span>UPLOAD</span>}</div>}
          {result ? <div className="result-grid">{result.results.map((item, i) => <ImageResultCard item={item} rank={i + 1} key={item.id ?? item.image_name ?? i} />)}</div> : <div className="empty-results"><span>Select a case or upload an image</span></div>}
          {result && result.results.length === 0 && <p className="preview-empty">No results</p>}
        </section>
      </div>
    </main>
  );
}
