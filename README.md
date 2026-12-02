# MedFind — Medical CBIR Research Benchmark
Standalone research benchmark for Mini-MIAS mammogram content-based image retrieval. FastAPI serves the API and static PNGs; TensorFlow/Keras creates ImageNet feature vectors in-process; FAISS performs exact L2 vector search. The React/Vite UI provides similarity search and held-out-set benchmarking. This software is for academic research only, not clinical diagnosis.

## Dataset preparation
This workspace has the extracted images in project-root `MIAS/` and metadata CSVs `mias_info.csv` and `mias_derived_info.csv` beside it. Install dependencies, prepare the stratified PNG splits, and build both indexes:

```powershell
python -m pip install -r backend/requirements.txt
python backend/scripts/prepare_mias.py
python backend/scripts/seed_and_index.py --models resnet50 mobilenetv3
```

`prepare_mias.py` defaults to root-level `MIAS/`, `mias_info.csv`, and `mias_derived_info.csv`. It maps image stems through `REFNUM`, ignores tumor coordinates, converts mammograms to 3-channel RGB PNG, and stratifies with `random_state=42` into `dataset/reference/{Class}/` and `dataset/query_test/{Class}/`. Use `--models resnet50` or `--models mobilenetv3` to build a single model index per run.

The index build downloads ImageNet weights on first run and builds `resnet.index` and `mobilenet.index` in `backend/storage/faiss_db/`; reference vectors are L2-normalized. SQLite metadata is stored at `backend/storage/medical_cbir.db`.

## Run
First check that TCP port 8000 is free. If Uvicorn reports `WinError 10013`, try another local port such as 8010. For TensorFlow experiments, limit CPU thread usage to avoid heavy oversubscription on smaller Windows machines:

```powershell
$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "2"
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8010 --reload
```

The API and Vite proxy must use the same backend port. For an alternate API port 8010, set `$env:CBIR_API_TARGET = "http://127.0.0.1:8010"` before starting Vite. If you use a Vite port other than 5173/5174 and access the API directly rather than through the proxy, add that frontend origin to `allow_origins` in `backend/app/main.py`.

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. API documentation is available at `http://localhost:8000/docs`.

## API
- `GET /api/health`
- `GET /api/dataset-summary`
- `POST /api/search` — `{ "query_image_id": 1, "model": "resnet50", "top_k": 8 }`
- `GET /api/dashboard-stats`
- `POST /api/evaluate` — `{ "model": "both", "top_k": 5 }`; returns confusion-matrix reports and downloadable CSV/JSON exports.

`resnet50` uses 2048-D vectors; `mobilenetv3` uses MobileNetV3Small 576-D vectors. Evaluation uses class majority voting among retrieved neighbors. Reported search latency covers FAISS index search only and excludes feature extraction.
