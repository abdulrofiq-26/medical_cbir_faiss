# 📋 Alur Kerja Sistem — Medical CBIR (MammoCBIR)

Sistem **Content-Based Image Retrieval (CBIR)** untuk citra mammogram **Mini-MIAS** menggunakan ekstraksi fitur CNN pretrained (**ResNet-50** & **MobileNetV3-Small**) dan pencarian tetangga terdekat dengan **FAISS**, dilengkapi frontend React untuk pencarian visual dan benchmark evaluasi.

---

## 🗂️ Struktur Proyek

```
medical_cbir_faiss/
├── MIAS/                          # Dataset mentah Mini-MIAS (.pgm) + file info CSV
├── dataset/
│   ├── reference/                 # 80% citra referensi (dikelompokkan per kelas: Normal/Benign/Malignant)
│   └── query_test/                # 20% citra uji (query)
├── backend/
│   ├── app/
│   │   ├── main.py                # Entry point FastAPI (CORS, static files, router)
│   │   ├── database.py            # Koneksi SQLAlchemy + SQLite
│   │   ├── models.py              # Tabel: MedicalImage, EvaluationLog
│   │   ├── schemas.py             # Pydantic request/response model
│   │   ├── paths.py               # Konstanta path proyek
│   │   ├── routers/
│   │   │   ├── search.py          # Endpoint pencarian & dataset summary
│   │   │   └── benchmark.py       # Endpoint evaluasi & statistik dashboard
│   │   └── services/
│   │       ├── feature_extractor.py  # Ekstraksi vektor fitur CNN (TensorFlow/Keras)
│   │       ├── faiss_engine.py       # Build, load, dan search indeks FAISS
│   │       └── evaluator.py          # Confusion matrix, akurasi, ekspor hasil
│   ├── scripts/
│   │   ├── prepare_mias.py        # Pra-pemrosesan dataset & stratified split
│   │   └── seed_and_index.py      # Seeding DB + build indeks FAISS
│   ├── storage/
│   │   ├── faiss_db/              # File .index (resnet.index, mobilenet.index) + vectors.npz
│   │   ├── evaluation_results/    # Hasil evaluasi (.csv/.json) per timestamp
│   │   └── app.db                 # Database SQLite
│   └── run.py                     # Launcher backend
└── frontend/                      # React + Vite (halaman Search & Dashboard)
    └── src/api/cbirApi.js         # Client HTTP ke backend API
```

---

## 🔄 Alur Kerja Secara Keseluruhan

Sistem bekerja dalam **4 fase berurutan**:

```
┌─────────────┐   ┌──────────────────┐   ┌─────────────────┐   ┌──────────────────────┐
│  FASE 1      │   │  FASE 2           │   │  FASE 3          │   │  FASE 4               │
│  Persiapan   │──▶│  Ekstraksi Fitur  │──▶│  Indexing FAISS  │──▶│  Pencarian & Evaluasi │
│  Dataset     │   │  (Offline)        │   │  + Seeding DB    │   │  (Online / Runtime)   │
└─────────────┘   └──────────────────┘   └─────────────────┘   └──────────────────────┘
   prepare_mias.py   seed_and_index.py        seed_and_index.py     FastAPI + React
```

---

## 🔹 FASE 1 — Persiapan Dataset (`backend/scripts/prepare_mias.py`)

1. **Membaca citra mentah** Mini-MIAS (format `.pgm`) dari folder `MIAS/` di root proyek.
2. **Membaca metadata** dari `mias_info.csv` (dan opsional `mias_derived_info.csv` sebagai fallback):
   - Kolom wajib: `REFNUM` + (`SEVERITY` atau `CLASS`).
   - Label dipetakan ke 3 kelas: `Normal`, `Benign`, `Malignant`.
   - Satu citra bisa punya beberapa baris anotasi lesi; label gambar ditentukan **per gambar**: jika ada lesi malignant → Malignant, jika ada benign → Benign, selain itu Normal.
3. **Konversi & normalisasi**: setiap citra dikonversi ke **RGB PNG**.
4. **Stratified split 80:20**:
   - 80% → `dataset/reference/<Kelas>/` (galeri referensi yang diindeks)
   - 20% → `dataset/query_test/<Kelas>/` (citra query untuk pengujian)

---

## 🔹 FASE 2 — Seeding Database & Ekstraksi Fitur (`backend/scripts/seed_and_index.py`)

1. **Buat/migrasi tabel** SQLite (`medical_images`, `evaluation_logs`) via SQLAlchemy.
2. **Reset & seeding metadata**: setiap file PNG di `dataset/reference/` dan `dataset/query_test/` dicatat ke tabel `medical_images` dengan field `image_name`, `image_path`, `class_label`, `split` (reference/query).
3. **Ekstraksi fitur** (`app/services/feature_extractor.py`) untuk **setiap citra referensi**, per model:
   - Muat model Keras pretrained ImageNet, `include_top=False`:
     - **ResNet-50** → vektor **2048-dim**
     - **MobileNetV3-Small** → vektor **576-dim**
   - Pra-pemrosesan gambar:
     - Buka dengan PIL → `convert("RGB")` → `resize(224×224)` (bilinear)
     - Preprocess input spesifik model (`resnet50.preprocess_input` / `mobilenet_v3.preprocess_input`)
   - Forward pass → **GlobalAveragePooling2D** → vektor fitur
   - **L2 normalization** (vektor dibagi panjangnya) agar jarak euclidean setara cosine similarity
   - Ekstraksi dilindungi `Lock` (thread-safe) dan model di-cache agar tidak dimuat berulang.
4. **Fallback (opsional, tidak untuk riset)**: jika TensorFlow gagal dimuat, opsi `--allow-fallback` membangun indeks sementara berbasis **color histogram** — ditandai `feature_type` khusus di manifest dan ditolak untuk benchmark.

---

## 🔹 FASE 3 — Indexing FAISS (`app/services/faiss_engine.py`)

1. Matriks vektor `(N, dim)` digabung (`np.vstack`) bersama daftar **ID gambar** dari database.
2. Indeks dibangun: `faiss.IndexIDMap(faiss.IndexFlatL2(dim))` — pencarian **exact L2** dengan pemetaan ID.
3. Persistensi ke `backend/storage/faiss_db/`:
   - `resnet.index` / `mobilenet.index` — indeks FAISS biner
   - `vectors.npz` — cadangan vektor + ID (untuk rebuild otomatis jika file `.index` rusak/tidak tersedia)
4. Pada runtime, indeks dimuat **lazy** dan di-cache di memori (`FaissEngine.indexes`); jika load gagal, otomatis rebuild dari `vectors.npz` (fallback loader).

---

## 🔹 FASE 4 — Runtime: Pencarian & Evaluasi

### 4a. Alur Pencarian via Upload (`POST /api/search-upload`)

Digunakan frontend **SearchPage** saat pengguna mengunggah citra:

```
User upload gambar (React)
        │  FormData: file, model, top_k
        ▼
POST /api/search-upload  (search.py)
        │
        ├─ 1. Validasi ukuran (≤20 MB), format (PNG/JPG/WEBP/BMP/TIFF/PGM),
        │     verifikasi integritas gambar (PIL verify, anti DecompressionBomb)
        │
        ├─ 2. validate_model_index(): cek manifest + pastikan indeks FAISS model terpilih bisa dimuat
        │
        ├─ 3. Konversi aman ke RGB PNG → simpan ke file TEMPORER (tidak disimpan permanen)
        │
        ├─ 4. find_neighbors():
        │       extractor.extract(temp_path, model)   → vektor query ternormalisasi
        │       faiss_engine.search(model, vector, top_k)
        │             → jarak L2 + ID tetangga terdekat + latensi (ms)
        │
        ├─ 5. Resolusi hasil: tiap ID di-lookup ke SQLite → nama file, kelas, URL gambar (/static/...)
        │
        ├─ 6. Log ke tabel evaluation_logs (model, latency, top_k)
        │
        ├─ 7. Preview query di-encode base64 data-URL (thumbnail ≤1024px)
        │
        └─ 8. File temporer DIHAPUS (finally block) → query bersifat ephemeral
        ▼
Respons JSON: { query_image_url, model, latency_ms, results[] }
        ▼
ImageResultCard menampilkan top-K hasil + jarak; ComparisonChart membandingkan performa model
```

### 4b. Alur Pencarian via Dataset (`POST /api/search`)

Sama seperti di atas, tetapi query diambil dari tabel `medical_images` berdasarkan `query_image_id` (split = `query`). Kegunaannya: pengujian yang **dapat direproduksi** dengan citra dataset. Ketepatan top-1 (kesamaan kelas query vs hasil pertama) dicatat ke `evaluation_logs.correct`.

### 4c. Alur Benchmark Evaluasi (`POST /api/evaluate`)

```
POST /api/evaluate { model: "resnet50"|"mobilenetv3"|"both", top_k }
        │
        ├─ Ambil SEMUA citra split "query" dari DB
        ├─ Untuk setiap query dan setiap model:
        │     1. Ekstrak vektor fitur
        │     2. Search top-K di FAISS
        │     3. Prediksi kelas = VOTING MAJORITAS label dari K tetangga (Counter.most_common)
        │     4. Catat: label aktual, prediksi, latensi → tambah ke EvaluationLog
        ├─ Hitung: confusion matrix, akurasi, rata-rata latensi
        ├─ Ekspor hasil → backend/storage/evaluation_results/
        │     evaluation_<model>_<timestamp>.csv / .json
        └─ Kembalikan reports[] (matrix, accuracy, class_predictions, link file ekspor)
```

### 4d. Alur Dashboard (`GET /api/dashboard-stats`, `/api/dataset-summary`)

- `dashboard-stats`: jumlah total/referensi/query citra + agregasi log 500 terakhir per model (jumlah pencarian, rata-rata latensi, top-1 akurasi).
- `dataset-summary`: daftar citra query, kelas, dan URL gambar.
- **DashboardPage** merender angka-angka ini + memicu evaluasi untuk menghasilkan confusion matrix per model.

---

## 🧱 Alur Data & Komponen

```
┌──────────────────────────── FRONTEND (React + Vite) ────────────────────────────┐
│  SearchPage  ──upload / pilih query──▶ cbirApi.js ──fetch──▶ Backend            │
│  DashboardPage ──minta stats / evaluate──▶ cbirApi.js ──fetch──▶ Backend        │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │ HTTP (VITE_API_URL, default :8000)
┌──────────────────────────── BACKEND (FastAPI) ─────────────────────────────────┐
│  CORS middleware → /api router (search, benchmark)                              │
│  Static mount: /static  → dataset/ ; /static/evaluations → hasil evaluasi       │
│                                                                                 │
│  feature_extractor.py ──TensorFlow/Keras──▶ vektor 2048-d / 576-d (L2-norm)     │
│  faiss_engine.py ──IndexFlatL2+IDMap──▶ tetangga terdekat + jarak               │
│  SQLAlchemy ──SQLite──▶ medical_images (metadata) & evaluation_logs (riwayat)   │
│  evaluator.py ──▶ confusion matrix + CSV/JSON export                            │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🗄️ Skema Database (SQLite)

**Tabel `medical_images`**
| Kolom | Tipe | Keterangan |
|---|---|---|
| id | INTEGER PK | Dipakai sebagai ID FAISS |
| image_name | String | Nama file tanpa ekstensi |
| image_path | String (unique) | Path relatif dari root proyek |
| class_label | String | Normal / Benign / Malignant |
| split | String | `reference` atau `query` |
| dataset | String | Default "Mini-MIAS" |
| created_at | DateTime | Timestamp |

**Tabel `evaluation_logs`**
| Kolom | Tipe | Keterangan |
|---|---|---|
| id | INTEGER PK | — |
| model_name | String | resnet50 / mobilenetv3 |
| query_image_id | Integer FK→medical_images.id | NULL untuk query upload |
| latency_ms | Float | Waktu pencarian FAISS saja |
| top_k | Integer | Jumlah tetangga |
| correct | Integer | 1 jika prediksi/hasil-top1 sesuai kelas query |
| created_at | DateTime | Timestamp |

---

## 🔌 Ringkasan API

| Method | Endpoint | Fungsi |
|---|---|---|
| POST | `/api/search` | Pencarian mirip dari citra dataset (by id) |
| POST | `/api/search-upload` | Pencarian mirip dari file upload (ephemeral) |
| POST | `/api/evaluate` | Benchmark batch: confusion matrix + latensi + ekspor |
| GET | `/api/dataset-summary` | Ringkasan dataset & daftar query |
| GET | `/api/dashboard-stats` | Statistik dashboard per model |
| GET | `/api/health` | Status dataset & ketersediaan indeks |
| GET | `/docs` | Swagger UI interaktif |

---

## 🚀 Urutan Menjalankan Sistem

```powershell
# 1. Siapkan dataset (konversi + split 80:20)
python backend/scripts/prepare_mias.py

# 2. Seeding DB + ekstraksi fitur + build indeks FAISS
python backend/scripts/seed_and_index.py --models resnet50 mobilenetv3

# 3. Jalankan backend FastAPI
python backend/run.py            # → http://localhost:8000 (docs di /docs)

# 4. Jalankan frontend React
cd frontend; npm install; npm run dev
```

Verifikasi kesiapan: `GET /api/health` → `dataset_ready: true` dan kedua indeks `true`.

---

## 🧠 Catatan Penting Desain

- **Feature extractor & FAISS dimuat lazy + di-cache** — startup server cepat, model hanya dimuat saat pertama dipakai.
- **Thread-safety**: prediksi TensorFlow dikunci dengan `Lock`; threading TensorFlow dibatasi via env `TF_NUM_INTRAOP_THREADS` / `TF_NUM_INTEROP_THREADS`.
- **L2 normalization** di kedua sisi (referensi saat indexing, query saat search) membuat `IndexFlatL2` berperilaku seperti cosine similarity.
- **Query upload tidak pernah disimpan** — hanya file sementara yang dihapus setelah respons.
- **Manifest `training_manifest.json`** mencegah benchmark berjalan di atas indeks fallback histogram (HTTP 409).
- **Recovery otomatis indeks**: jika file `.index` rusak, `vectors.npz` dipakai untuk rebuild di memori.
