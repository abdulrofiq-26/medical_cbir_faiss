import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Clock3, Database, FileImage, Search, ShieldCheck, SlidersHorizontal, Upload, X } from 'lucide-react';
import { getDatasetSummary, imageUrl, searchSimilar, searchUploadedImage } from '../api/cbirApi';
import ImageResultCard from '../components/ImageResultCard';

export default function SearchPage() {
  const [summary, setSummary] = useState(null);
  const [selected, setSelected] = useState('');
  const [model, setModel] = useState('resnet50');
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
      const response = await fetch('/api/health');
      if (!response.ok) throw new Error(`Backend returned ${response.status}`);
      const health = await response.json();
      setIndexStatus(health.indexes || {});
      if (!health.dataset_ready) setSetupMessage('Dataset referensi belum disiapkan. Jalankan backend/scripts/prepare_mias.py lalu backend/scripts/seed_and_index.py.');
      else if (!health.indexes?.resnet50 && !health.indexes?.mobilenetv3) setSetupMessage('Indeks FAISS belum dibuat. Jalankan perintah seed_and_index.py sebelum melakukan pencarian.');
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
        ? await searchUploadedImage(uploadFile, model, topK)
        : await searchSimilar({ query_image_id: Number(selected), model, top_k: topK });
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

  return (
    <main className="page-shell">
      <section className="hero-row"><div><div className="eyebrow"><span className="live-dot" /> IMAGE RETRIEVAL WORKBENCH</div><h1>Find visual patterns.<br /><em>Benchmark the signal.</em></h1><p>Compare deep feature representations across a curated mammography dataset—built for reproducible research, not clinical diagnosis.</p></div><div className="hero-stamp"><span>DATASET</span><strong>MIAS</strong><small>MINI-MIAS · {summary?.total_images ?? 322} IMAGES</small></div></section>
      <div className="notice"><ShieldCheck size={17} /><span><strong>Research use only.</strong> Similarity results are experimental and are not intended for clinical diagnosis.</span></div>
      {setupMessage && <div className="setup-banner"><Database size={16} /><span>{setupMessage}</span></div>}
      <div className="search-layout">
        <aside className="control-panel">
          <div className="panel-title"><span className="icon-tile"><SlidersHorizontal size={17} /></span><div><span className="eyebrow">RETRIEVAL SETUP</span><h2>Configure search</h2></div></div>
          <form onSubmit={runSearch}>
            <div className="source-tabs" role="tablist" aria-label="Query image source">
              <button type="button" role="tab" aria-selected={sourceMode === 'dataset'} className={sourceMode === 'dataset' ? 'source-tab active' : 'source-tab'} onClick={() => { setSourceMode('dataset'); setResult(null); setError(''); }}>Mini-MIAS test set</button>
              <button type="button" role="tab" aria-selected={sourceMode === 'upload'} className={sourceMode === 'upload' ? 'source-tab active' : 'source-tab'} onClick={() => { setSourceMode('upload'); setResult(null); setError(''); }}>My image</button>
            </div>
            {sourceMode === 'dataset' ? <>
              <label className="field-label" htmlFor="query-image">Query mammogram <span>TEST SPLIT</span></label>
              <select id="query-image" value={selected} onChange={(e) => { setSelected(e.target.value); setResult(null); }}><option value="">Choose an image</option>{summary?.queries?.map((item) => <option key={item.id} value={item.id}>{item.image_name} · {item.class_label}</option>)}</select>
              <div className="query-preview">{queryImage ? <><img src={imageUrl(queryImage.image_url)} alt={queryImage.image_name} /><div><strong>{queryImage.image_name}</strong><span>{queryImage.class_label} · Mini-MIAS</span></div></> : <div className="preview-empty">Select a query image from the test split</div>}</div>
            </> : <>
              <span className="field-label">Local image <span>ONE-OFF QUERY · NOT SAVED</span></span>
              <input ref={fileInput} className="file-input-hidden" type="file" accept="image/*,.pgm,.ppm,.pbm" onChange={(event) => chooseFile(event.target.files?.[0])} />
              <button type="button" className={`upload-dropzone${dragging ? ' drag-active' : ''}`} onClick={() => fileInput.current?.click()} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files?.[0]); }}>
                {uploadPreview ? <img className="upload-preview" src={uploadPreview} alt="Selected mammogram preview" /> : <span className="upload-icon"><Upload size={19} /></span>}
                <strong>{uploadFile ? uploadFile.name : 'Klik untuk pilih gambar'}</strong>
                <span>{uploadFile ? `${(uploadFile.size / (1024 * 1024)).toFixed(2)} MB · RGB preview` : 'atau tarik gambar ke sini · hingga 20 MB'}</span>
              </button>
              {uploadFile && <button type="button" className="clear-upload" onClick={() => { setUploadFile(null); setResult(null); if (fileInput.current) fileInput.current.value = ''; }}><X size={13} /> Remove image</button>}
              <div className="upload-privacy"><ShieldCheck size={14} /> Gambar diproses sebagai query sementara dan tidak disimpan ke dataset.</div>
            </>}
            <label className="field-label" htmlFor="feature-model">Feature extractor</label>
            <select id="feature-model" value={model} onChange={(e) => setModel(e.target.value)}><option value="resnet50">ResNet-50 · 2048-D{indexStatus.resnet50 === false ? ' · index not ready' : ''}</option><option value="mobilenetv3">MobileNetV3Small · 576-D{indexStatus.mobilenetv3 === false ? ' · index not ready' : ''}</option></select>
            <div className="field-label range-label"><label htmlFor="top-k">Similar images</label><strong>Top {topK}</strong></div>
            <input id="top-k" type="range" min="1" max="20" value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
            <button className="primary-button" type="submit" disabled={!canSearch || loading}>{loading ? <span className="spinner" /> : <Search size={17} />}{loading ? 'Searching index…' : 'Search similarity'}<ArrowRight size={16} /></button>
          </form>
          <div className={`panel-foot${indexStatus[model] === false ? ' index-missing' : ''}`}><Database size={15} /> {summary ? `${summary.reference_count} reference images · ${indexStatus[model] === false ? 'index missing' : 'FAISS index'}` : 'Loading dataset index'}</div>
        </aside>
        <section className="results-section">
          <div className="results-heading"><div><span className="eyebrow">VISUAL NEIGHBORS</span><h2>{result ? 'Closest matches' : 'Similarity results'}</h2></div>{result && <div className="latency-badge"><Clock3 size={15} /><strong>{result.latency_ms.toFixed(2)} ms</strong><span>INDEX SEARCH</span></div>}</div>
          {error && <div className="error-banner" role="alert">{error}</div>}
          {result ? <><div className="submitted-query"><img src={result.query_image_url || activePreview} alt="Search query" /><div><span className="eyebrow">SEARCHED IMAGE · {result.ephemeral_query ? 'LOCAL FILE' : 'MINI-MIAS'}</span><strong>{result.query_image_name || queryImage?.image_name}</strong></div><FileImage size={18} /></div><div className="result-grid">{result.results.map((item, i) => <ImageResultCard item={item} rank={i + 1} key={item.id} />)}</div>{result.results.length === 0 && <p className="preview-empty">No neighbors returned. Build a reference FAISS index first.</p>}</> : <div className="empty-results"><div className="empty-art"><div className="scan-circle" /><Search size={25} /></div><h3>Ready when you are</h3><p>Pilih gambar Mini-MIAS atau unggah gambar dari perangkat, lalu cari tetangga visual di indeks.</p><div className="empty-caption"><span /> FAISS · IndexFlatL2 <span /> L2-NORMALIZED FEATURES</div></div>}
        </section>
      </div>
      {result && <div className="result-caption">Distances shown are squared L2 distances between L2-normalized feature vectors. Lower values indicate closer feature-space neighbors.</div>}
    </main>
  );
}
