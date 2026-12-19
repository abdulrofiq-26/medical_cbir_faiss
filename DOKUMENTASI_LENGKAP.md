# Dokumentasi Lengkap Proyek — MedFind (Medical CBIR FAISS / MammoCBIR)

> **Catatan Ruang Lingkup:** Dokumen ini disusun berdasarkan pembacaan menyeluruh terhadap seluruh kode sumber, konfigurasi, skrip, database SQLite, indeks FAISS, file CSV metadata, artefak evaluasi, referensi desain, serta riwayat Git di repositori `medical_cbir_faiss`. Seluruh angka, nama file, skema, dan perilaku endpoint diambil langsung dari kondisi aktual proyek per commit `8ef46c7`.
>
> **Peringatan Akademik:** Perangkat lunak ini ditujukan **hanya untuk penelitian akademik dan benchmark**, bukan untuk diagnosis klinis.

---

## Daftar Isi

1. [Ringkasan Eksekutif](#1-ringkasan-eksekutif)
2. [Struktur Direktori & Inventaris File](#2-struktur-direktori--inventaris-file)
3. [Arsitektur Sistem & Alur Kerja End-to-End](#3-arsitektur-sistem--alur-kerja-end-to-end)
4. [Dataset Mini-MIAS & Metadata](#4-dataset-mini-mias--metadata)
5. [Pipeline Pra-pemrosesan Citra (P0–P4)](#5-pipeline-pra-pemrosesan-citra-p0p4)
6. [Ekstraksi Fitur CNN & Normalisasi Vektor](#6-ekstraksi-fitur-cnn--normalisasi-vektor)
7. [Mesin Indeks & Pencarian FAISS](#7-mesin-indeks--pencarian-faiss)
8. [Database SQLite & Skema ORM](#8-database-sqlite--skema-orm)
9. [Backend FastAPI & Spesifikasi Lengkap API](#9-backend-fastapi--spesifikasi-lengkap-api)
10. [Skrip Offline, Audit, & Utilitas](#10-skrip-offline-audit--utilitas)
11. [Frontend React + Vite & Desain UI](#11-frontend-react--vite--desain-ui)
12. [Hasil Evaluasi & Benchmark Tersimpan](#12-hasil-evaluasi--benchmark-tersimpan)
13. [Deployment, Dependensi, & Cara Menjalankan](#13-deployment-dependensi--cara-menjalankan)
14. [Riwayat Evolusi Repositori (Git)](#14-riwayat-evolusi-repositori-git)
15. [Temuan Teknis, Ketidaksesuaian, & Keterbatasan Aktual](#15-temuan-teknis-ketidaksesuaian--keterbatasan-aktual)

---

## 1. Ringkasan Eksekutif

**MedFind** (di beberapa file backend disebut **MammoCBIR**) adalah sistem **Content-Based Image Retrieval (CBIR)** dan benchmark penelitian untuk citra mammogram **Mini-MIAS** yang membandingkan:

- **2 arsitektur CNN pretrained ImageNet** (TensorFlow/Keras, in-process, `include_top=False` + `GlobalAveragePooling2D` + normalisasi L2):
  - **ResNet-50** (`resnet50`) → vektor **2048 dimensi**
  - **MobileNetV3Small** (`mobilenetv3`) → vektor **576 dimensi**
- **5 mode pra-pemrosesan citra** (`P0`–`P4`):
  - `raw` (P0: Baseline tanpa modifikasi)
  - `cropping` (P1: Auto-cropping ROI payudara + penghapusan segitiga otot pektoral)
  - `clahe` (P2: Contrast Limited Adaptive Histogram Equalization)
  - `thresholding` (P3: Grayscale `THRESH_TRUNC` pada 90% intensitas maksimum)
  - `combined` (P4: Gabungan Cropping/Pectoral Removal → CLAHE → Thresholding + Masking ROI)
- **10 indeks pencarian vektor** (2 model × 5 mode) menggunakan **FAISS** `IndexIDMap(IndexFlatL2(dim))` dengan pencarian *exact L2* atas 256 citra referensi.
- **Evaluasi otomatis** pada 66 citra uji (*held-out query set*) menggunakan *majority voting* dari `top-K` tetangga terdekat (default UI: `top_ks = [3, 5, 10]`), menghasilkan confusion matrix 3 kelas (`Benign`, `Malignant`, `Normal`), metrik akurasi/presisi/TP/TN/FP/FN, latensi pencarian FAISS, serta ekspor CSV/JSON.

**Stack Teknologi Utama:**

| Layer | Teknologi |
|---|---|
| Backend API | FastAPI (`>=0.110,<1.0`), Uvicorn (`>=0.27,<1.0`), Pydantic v2 |
| ML / Feature Extraction | TensorFlow CPU (`tensorflow-cpu`), Keras Applications (`ResNet50`, `MobileNetV3Small`) |
| Image Processing | OpenCV Headless (`opencv-python-headless`), Pillow (`PIL`), NumPy |
| Vector Search | FAISS CPU (`faiss-cpu >=1.8,<2.0`) |
| Database | SQLite + SQLAlchemy 2.x |
| Metrics & Split | scikit-learn (`train_test_split`, `confusion_matrix`) |
| Hosting Wrapper Backend | Gradio `5.9.1` (di `backend/run.py` untuk Hugging Face Spaces) |
| Frontend | React `18.3.1`, Vite `6.0.5`, React Router DOM `6.28.0`, Recharts `2.15.0`, Lucide React `0.468.0` |
| Hosting Frontend | Vercel (`frontend/vercel.json`) |

---

## 2. Struktur Direktori & Inventaris File

```text
medical_cbir_faiss/
├── .git/                                # Repositori Git (7 commit)
├── .venv/                               # Virtual environment Python lokal (di-ignore Git)
├── .vscode/settings.json                # Konfigurasi ekstensi editor (CodeGPT)
├── .gitignore                           # Aturan ignore Git (mempertahankan backend/dataset & model DB/indeks)
├── archive.zip                          # Arsip lokal (~73,93 MB, di-ignore Git)
├── ALUR_KERJA.md                        # Dokumentasi alur kerja awal (pra-P0–P4)
├── README.md                            # Panduan ringkas proyek
├── eval_test.py                         # Skrip smoke test HTTP untuk POST /api/evaluate
├── mias_info.csv                        # Metadata asli Mini-MIAS (330 baris, 7 kolom)
├── mias_derived_info.csv                # Metadata turunan Mini-MIAS (330 baris, 11 kolom)
├── start.ps1                            # Launcher PowerShell otomatis backend + frontend (Windows)
│
├── MIAS/                                # 322 citra sumber Mini-MIAS (.png grayscale 1024x1024, 71,39 MB)
│
├── dataset/                             # Split hasil prepare_mias.py (322 RGB PNG, 99,68 MB, di-ignore Git)
│   ├── raw_mias/                        # Folder kosong (0 file)
│   ├── reference/                       # 256 citra (80% stratified): Benign(50), Malignant(41), Normal(165)
│   └── query_test/                      # 66 citra (20% stratified): Benign(13), Malignant(11), Normal(42)
│
├── backend/
│   ├── .gitattributes                   # Git LFS untuk *.index, *.db, *.png
│   ├── Dockerfile.txt                   # Resep Docker Python 3.10-slim (port 7860, libgomp1, libgl1)
│   ├── README.md                        # Metadata YAML + deskripsi Hugging Face Spaces (Gradio SDK 5.9.1)
│   ├── requirements.txt                 # Daftar dependensi Python backend
│   ├── run.py                           # Wrapper FastAPI + Gradio (/ui) untuk deployment port 7860
│   ├── app/
│   │   ├── __init__.py                  # Docstring package
│   │   ├── main.py                      # Entry point FastAPI, CORS, static mount, router, /api/health
│   │   ├── paths.py                     # Resolusi dinamis BACKEND_DIR, REPOSITORY_ROOT, DATASET_DIR, PROJECT_ROOT
│   │   ├── database.py                  # Koneksi SQLite (medical_cbir.db), SessionLocal, Base, get_db()
│   │   ├── models.py                    # Model SQLAlchemy: MedicalImage, EvaluationLog
│   │   ├── schemas.py                   # Skema Pydantic request/response
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── search.py                # POST /api/search, POST /api/search-upload, GET /api/dataset-summary
│   │   │   └── benchmark.py             # POST /api/evaluate (/api/benchmark), GET /api/dashboard-stats
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── image_preprocessor.py    # Pipeline P0–P4 (raw, cropping, clahe, thresholding, combined)
│   │       ├── feature_extractor.py     # FeatureExtractor singleton (ResNet-50 & MobileNetV3Small)
│   │       ├── faiss_engine.py          # FaissEngine singleton (build, load, search)
│   │       └── evaluator.py             # make_confusion, classification_metrics, export_results
│   ├── dataset/                         # Salinan identik dari dataset/ untuk deployment standalone (322 PNG)
│   │   ├── raw_mias/                    # Kosong
│   │   ├── reference/                   # 256 citra (Benign 50, Malignant 41, Normal 165)
│   │   └── query_test/                  # 66 citra (Benign 13, Malignant 11, Normal 42)
│   ├── scripts/
│   │   ├── prepare_mias.py              # Konversi RGB PNG + stratified split 80:20
│   │   ├── seed_and_index.py            # Seeding tabel medical_images + ekstraksi fitur + build indeks FAISS
│   │   ├── _audit_preprocessing_pipeline.py   # Audit statistik tiap tahap P4 & orientasi kiri/kanan dataset
│   │   ├── _audit_live_search_upload.py       # Uji live HTTP POST /api/search-upload untuk mdb023.png
│   │   ├── _compare_clahe_combined.py         # Komparasi piksel CLAHE vs Combined pada 322 citra
│   │   ├── _inspect_crop_rois.py              # Inspeksi bounding box ROI Otsu & kasus menyentuh tepi atas
│   │   ├── _make_mdb023_crop_preview.py       # Generator preview crop mdb023.png
│   │   ├── _make_preprocessing_montage.py     # Generator montage 8 sampel × 5 mode (mdb023 + 3 kiri + 4 kanan)
│   │   ├── _validate_preprocessing.py         # Validasi edge-case & sanity check 322 citra
│   │   └── _mdb023_crop_preview.png           # Output gambar preview crop mdb023 (262,9 KB)
│   └── storage/
│       ├── medical_cbir.db              # Database SQLite aktif (446,5 KB)
│       ├── clahe_vs_combined_pixel_metrics.csv # Hasil komparasi piksel 322 citra (17,2 KB)
│       ├── preprocessing_montage_mdb023.png    # Gambar montage P0–P4 (981,9 KB)
│       ├── backend_8000.log             # Log stdout Uvicorn lokal (1 baris GET /api/health)
│       ├── backend_8000_error.log       # Log stderr startup Uvicorn lokal (4 baris)
│       ├── faiss_db/                    # 13 file .index + 1 file vectors.npz (19,38 MB)
│       └── evaluation_results/          # 118 file (59 CSV + 59 JSON, ~0,03 MB)
│
├── frontend/
│   ├── .env                             # VITE_API_URL=http://localhost:8000
│   ├── .env.example                     # Template env frontend
│   ├── index.html                       # Shell HTML, title "MedFind · CBIR", font Inter & JetBrains Mono
│   ├── package.json                     # Dependensi & script Vite (dev/build/preview)
│   ├── package-lock.json
│   ├── vite.config.js                   # Server host 0.0.0.0:5173 + proxy /api & /static
│   ├── vercel.json                      # SPA rewrite semua path ke /index.html
│   ├── dist/                            # Hasil build produksi (di-ignore Git)
│   ├── node_modules/                    # Dependensi npm (di-ignore Git)
│   ├── dashboard-page-check.png         # Screenshot verifikasi QA (di-ignore Git)
│   ├── dashboard-page-verified.png      # Screenshot verifikasi QA (di-ignore Git)
│   ├── search-page-check.png            # Screenshot verifikasi QA (di-ignore Git)
│   ├── search-page-verified.png         # Screenshot verifikasi QA (di-ignore Git)
│   └── src/
│       ├── main.jsx                     # React root + BrowserRouter
│       ├── App.jsx                      # Layout Navbar + Routes (/ dan /dashboard)
│       ├── styles.css                   # Stylesheet penuh (2.205 baris, 37,7 KB)
│       ├── api/cbirApi.js               # Wrapper fetch HTTP ke backend API
│       ├── components/
│       │   ├── Navbar.jsx               # Topbar navigasi Search & Benchmark
│       │   ├── ImageResultCard.jsx      # Kartu hasil tetangga terdekat (rank, badge kelas, jarak L2)
│       │   └── ComparisonChart.jsx      # Bar chart Recharts (Top-1 Accuracy vs Latency)
│       └── pages/
│           ├── SearchPage.jsx           # Halaman utama pencarian (Mini-MIAS / Upload + preview P0–P4 + TriageCard)
│           └── DashboardPage.jsx        # Halaman benchmark (evaluasi P0–P4, tabel metrik, confusion matrix, ekspor)
│
└── stitch_reference/                    # Referensi desain UI dari Stitch (tidak di-import ke runtime)
    ├── clinical_diagnostic_precision/DESIGN.md
    ├── model_benchmark/ (code.html, screen.png)
    └── similarity_search_station/ (code.html, screen.png)
```

---

## 3. Arsitektur Sistem & Alur Kerja End-to-End

### 3.1 Empat Fase Operasional

```mermaid
flowchart LR
    subgraph F1["Fase 1: Persiapan Dataset"]
        A["MIAS/*.png + mias_info.csv"] --> B["prepare_mias.py"]
        B --> C["dataset/reference/ (256 PNG)"]
        B --> D["dataset/query_test/ (66 PNG)"]
    end

    subgraph F2["Fase 2: Seeding & Ekstraksi Fitur Offline"]
        C --> E["seed_and_index.py"]
        D --> E
        E --> F["SQLite: medical_images (322 rows)"]
        E --> G["image_preprocessor.py (P0-P4)"]
        G --> H["feature_extractor.py (ResNet50 / MobileNetV3Small)"]
    end

    subgraph F3["Fase 3: Indexing FAISS"]
        H --> I["faiss_engine.py build()"]
        I --> J["backend/storage/faiss_db/*.index (10 mode index)"]
    end

    subgraph F4["Fase 4: Runtime API & UI"]
        K["React + Vite Frontend"] <-->|"HTTP /api/* & /static/*"| L["FastAPI Backend"]
        L --> G
        L --> H
        L --> I
        L --> F
        L --> M["evaluator.py -> CSV/JSON"]
    end
```

### 3.2 Alur Pencarian (`POST /api/search` & `POST /api/search-upload`)

```mermaid
sequenceDiagram
    participant U as Pengguna (React SearchPage)
    participant API as FastAPI (search.py)
    participant PP as image_preprocessor.py
    participant FE as feature_extractor.py
    participant FX as faiss_engine.py
    participant DB as SQLite (medical_cbir.db)

    alt Sumber: Mini-MIAS
        U->>API: POST /api/search {query_image_id, model, top_k, preprocess_mode}
        API->>DB: Ambil MedicalImage (harus split == "query")
    else Sumber: Upload Lokal
        U->>API: POST /api/search-upload (FormData: file, model, top_k, preprocess_mode)
        API->>API: Validasi ukuran <=20 MB, MIME/ekstensi, PIL.verify()
        API->>API: Simpan RGB PNG ke NamedTemporaryFile
    end

    API->>FX: validate_model_index() (cek manifest + load .index)
    API->>FE: extractor.extract(path, model, preprocess_mode)
    FE->>PP: preprocess_path(path, preprocess_mode)
    PP-->>FE: RGB uint8 array
    FE->>FE: Resize 224x224 bilinear -> preprocess_input -> GAP -> L2 norm
    FE-->>API: Vektor float32 ternormalisasi
    API->>FX: search(model, vector, top_k, preprocess_mode)
    FX-->>API: [(image_id, l2_distance), ...], latency_ms (hanya waktu search FAISS)
    API->>DB: Lookup metadata tiap ID & simpan EvaluationLog
    API->>PP: Buat preview base64 PNG (thumbnail max 1024x1024)
    Note over API: Jika upload: hapus file temporer di blok finally
    API-->>U: JSON {results, latency_ms, preprocessed_query_base64, ...}
```

### 3.3 Alur Benchmark (`POST /api/evaluate` / `POST /api/benchmark`)

1. Menentukan daftar `models` (`["resnet50", "mobilenetv3"]` jika `"both"`), daftar `modes` (semua 5 mode jika `compare_all_modes=True` atau `preprocess_mode="all"`), dan `top_ks` (diurutkan dan dideduplikasi, validasi rentang `1..50`).
2. Mengambil seluruh 66 citra `split == "query"` dari `medical_images` dan daftar unik `labels` terurut alfabetis (`["Benign", "Malignant", "Normal"]`).
3. Untuk setiap kombinasi `(model_name, mode)`:
   - Muat indeks FAISS `{model_name}_{mode}.index` ke cache memori.
   - Ekstrak vektor fitur untuk ke-66 citra query **sekali saja** (tidak diulang untuk setiap nilai `top_k`).
   - Untuk setiap `top_k` dalam `top_ks`:
     - Jalankan pencarian `faiss_engine.search(...)`.
     - Ambil `class_label` dari `top_k` tetangga dan lakukan **majority voting** menggunakan `Counter(neighbor_labels).most_common(1)[0][0]`.
     - Catat setiap query ke `evaluation_logs` (`correct = int(prediction == query.class_label)`).
     - Hitung confusion matrix (`sklearn.metrics.confusion_matrix`), akurasi, TP/TN/FP/FN, presisi makro, dan rata-rata latensi.
     - Ekspor ke `backend/storage/evaluation_results/evaluation_{model}_{mode}_top{k}_{timestamp}.csv` dan `.json`.
4. Commit seluruh log ke SQLite dan kembalikan `{"reports": reports}`.

---

## 4. Dataset Mini-MIAS & Metadata

### 4.1 Sumber Citra (`MIAS/`)

- Jumlah file: **322 file** (`.png`), total ukuran **71,39 MB**.
- Format sampel (`mdb001.png`): grayscale mode `L`, resolusi **1024 × 1024**.
- `prepare_mias.py` mengonversi tiap citra menjadi **RGB 3-channel PNG** (`image.convert("RGB")`), menghasilkan total **99,68 MB** di `dataset/` (serta salinan identik **99,68 MB** di `backend/dataset/`).

### 4.2 File Metadata CSV

1. **`mias_info.csv`** (330 baris, 322 `REFNUM` unik — beberapa citra memiliki lebih dari satu anotasi lesi):
   - Kolom: `REFNUM`, `BG`, `CLASS`, `SEVERITY`, `X`, `Y`, `RADIUS`.
   - Distribusi `SEVERITY`: `''` (Normal) = 207, `B` (Benign) = 69, `M` (Malignant) = 54.
   - Distribusi `CLASS`: `NORM` = 207, `CALC` = 30, `CIRC` = 25, `ARCH` = 19, `SPIC` = 19, `MISC` = 15, `ASYM` = 15.
   - Distribusi `BG` (jaringan latar): `D` (Dense-glandular) = 117, `F` (Fatty) = 109, `G` (Fatty-glandular) = 104.

2. **`mias_derived_info.csv`** (330 baris, 322 `REFNUM` unik — fallback metadata dan referensi turunan):
   - Kolom tambahan: `DENSITY`, `BI-RADS`, `CLASS_FULL`, `CLASS_GROUP`.
   - Distribusi `SEVERITY`: `Normal` = 207, `Benign` = 69, `Malignant` = 54.
   - Distribusi `BI-RADS`: `BI-RADS 1` = 207, `BI-RADS 2` = 36, `BI-RADS 3` = 33, `BI-RADS 4` = 36, `BI-RADS 5` = 18.
   - Distribusi `CLASS_GROUP`: `Normal` = 207, `Masses` = 59, `Architectural Distortion & Asymmetry` = 34, `Calcification` = 30.

> **Catatan:** Kolom koordinat lesi `X`, `Y`, dan `RADIUS` sengaja diabaikan oleh `prepare_mias.py`.

### 4.3 Resolusi Label & Stratified Split 80:20

- Pemetaan label di `prepare_mias.py`:
  - `B` / `BENIGN` → `Benign`
  - `M` / `MALIGNANT` → `Malignant`
  - `NORM` / `NORMAL` → `Normal`
- Untuk citra dengan banyak baris lesi, prioritas label tingkat gambar adalah:
  `Malignant` > `Benign` > `Normal`.
- Pembagian dilakukan per kelas dengan `sklearn.model_selection.train_test_split(..., train_size=0.8, random_state=42, shuffle=True)`:

| Kelas | Reference (80%) | Query Test (20%) | Total Citra |
|---|---:|---:|---:|
| `Benign` | 50 | 13 | 63 |
| `Malignant` | 41 | 11 | 52 |
| `Normal` | 165 | 42 | 207 |
| **Total** | **256** | **66** | **322** |

Distribusi ini sangat tidak seimbang (*imbalanced*): kelas `Normal` mencakup **64,3%** dari dataset (42/66 query dan 165/256 referensi). Hal ini berpengaruh besar terhadap metrik *accuracy* pada *majority voting*, terutama saat `top_k` membesar.

### 4.4 Dualitas Folder `dataset/` vs `backend/dataset/`

- Hasil pengecekan mengonfirmasi bahwa seluruh **322 path relatif PNG** di `dataset/` dan `backend/dataset/` identik.
- `.gitignore` mengabaikan `MIAS/`, `archive.zip`, dan root `dataset/`, tetapi **menyimpan `backend/dataset/`** agar folder `backend/` dapat di-deploy secara mandiri ke Hugging Face Spaces.
- `backend/app/paths.py` memprioritaskan `backend/dataset/` jika folder tersebut ada; jika tidak, fallback ke root `dataset/`.

---

## 5. Pipeline Pra-pemrosesan Citra (P0–P4)

Diimplementasikan di `backend/app/services/image_preprocessor.py`. Konstanta mode:
`PREPROCESS_MODES = ("raw", "cropping", "clahe", "thresholding", "combined")`.

Semua mode mengembalikan array NumPy `uint8` 3-channel RGB *contiguous* pada resolusi sumber (sebelum nantinya di-resize ke 224×224 oleh `FeatureExtractor`).

### 5.1 Deskripsi Tahapan

| Mode | Label UI | Operasi yang Dijalankan |
|---|---|---|
| `raw` | P0: Raw / Baseline | Tidak ada transformasi; citra RGB apa adanya. |
| `cropping` | P1: Auto-Cropping | `_crop_focus_with_masks(rgb)`: segmentasi payudara + crop bounding box + masking kontur + penghapusan segitiga otot pektoral. |
| `clahe` | P2: CLAHE | `_apply_clahe(rgb, mask=None)`: konversi grayscale → CLAHE → konversi kembali ke RGB. |
| `thresholding` | P3: Thresholding | `_apply_threshold_mask(rgb, method="trunc")`: *truncation* intensitas di atas 90% nilai maksimum. |
| `combined` | P4: Combined | Berurutan: `_crop_focus_with_masks` → `_apply_clahe(..., breast_mask)` → `_apply_threshold_mask` → `cv2.bitwise_and(..., mask=breast_mask)`. |

### 5.2 Detail Algoritma Internal

1. **Deteksi Kontur Payudara (`_largest_breast_contour`):**
   - Konversi ke grayscale → Gaussian blur kernel `(5, 5)`, `sigma=0`.
   - Threshold biner otomatis Otsu (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`).
   - Cari kontur eksternal (`cv2.RETR_EXTERNAL`, `cv2.CHAIN_APPROX_SIMPLE`).
   - Filter kontur dengan luas ≥ **2%** luas citra (`height * width * 0.02`), lalu pilih kontur terluas. Jika tidak ditemukan, kembalikan `None` dan pakai citra penuh.

2. **Deteksi Sisi Dinding Dada (`_detect_chest_wall_side`):**
   - Jika kontur ditemukan dan pusat horizontal bounding box `center_x` menyimpang > **1,5%** lebar citra dari tengah (`width / 2`), sisi dinding dada ditentukan sebagai `"right"` jika `center_x > width / 2`, selain itu `"left"`.
   - Fallback untuk citra simetris/tengah (atau tanpa kontur): bandingkan rata-rata intensitas pita tepi kanan dan kiri selebar `max(1, width // 8)`.

3. **Penghapusan Segitiga Otot Pektoral (`_pectoral_mask`):**
   - Membuat mask biner `255`, lalu menutup segitiga siku-siku di sudut atas sisi dinding dada dengan nilai `0`.
   - Ukuran segitiga: lebar = `round(0.22 * box_width)` (22%), tinggi = `round(0.18 * box_height)` (18%).
   - Pada `_crop_focus_with_masks`, `breast_mask = roi_mask AND pectoral_mask`, sehingga latar belakang di luar kontur dan segitiga otot pektoral sama-sama di-nolkan.

4. **CLAHE (`_apply_clahe`):**
   - Parameter tetap: `clipLimit=2.0`, `tileGridSize=(8, 8)`.
   - Jika `mask` diberikan (pada mode `combined`), piksel di luar `breast_mask` kembali di-nolkan dengan `cv2.bitwise_and`.
   - Hasil dikonversi kembali ke 3-channel RGB (`GRAY2RGB`).

5. **Thresholding (`_apply_threshold_mask`):**
   - Default `method="trunc"` (`cv2.THRESH_TRUNC`): ambang = `round(0.90 * max_intensity)`. Nilai piksel di atas ambang dipotong ke nilai ambang, **bukan diubah menjadi mask putih biner**, sehingga tekstur grayscale jaringan tetap terjaga.
   - Mode opsional `method="tozero"` (`cv2.THRESH_TOZERO`) tersedia di fungsi tetapi tidak diekspos ke API/UI; hanya dipakai pada skrip validasi `_validate_preprocessing.py`.
   - Jika citra seluruhnya hitam (`max_intensity == 0`), dikembalikan citra hitam RGB tanpa error.

### 5.3 Hasil Komparasi Kuantitatif CLAHE vs Combined

Dari artefak `backend/storage/clahe_vs_combined_pixel_metrics.csv` (dibuat oleh `_compare_clahe_combined.py` pada ROI payudara & mask yang identik untuk seluruh 322 citra, total **102.945.844** piksel payudara valid):

- **Mean per-image MAD** (skala 8-bit grayscale): `0.347225` (min: `0.000146`, max: `4.643511`)
- **Mean per-image piksel berubah**: `4.258586%` (min: `0.005604%`, max: `40.975227%`)
- **Pooled pixel-weighted MAD**: `0.311711`
- **Pooled pixel-weighted piksel berubah**: `3.801020%`
- **5 Citra dengan perubahan terbesar:**

| Citra | MAD | Piksel Berubah | Valid Breast Pixels |
|---|---:|---:|---:|
| `mdb179` | 4.6435 | 40.9752% | 154,364 |
| `mdb288` | 2.3307 | 26.8176% | 118,042 |
| `mdb171` | 2.1104 | 23.0028% | 304,724 |
| `mdb180` | 2.1784 | 22.3119% | 179,362 |
| `mdb240` | 1.7099 | 19.3933% | 384,479 |

> Artinya, perbedaan antara `clahe` (pada ROI cropped) dan `combined` (dengan `THRESH_TRUNC` 90%) pada rata-rata citra hanya memengaruhi ~4,26% piksel terang, meski pada kasus tertentu seperti `mdb179` bisa mencapai ~41%.

---

## 6. Ekstraksi Fitur CNN & Normalisasi Vektor

Diimplementasikan di `backend/app/services/feature_extractor.py` sebagai singleton `extractor = FeatureExtractor()`.

- **Pemuatan lazy & caching:** model dimuat hanya saat pertama kali dipanggil dan disimpan di `self._models`.
- **Kontrol threading TensorFlow:** membaca env `TF_NUM_INTRAOP_THREADS` (default `"2"`) dan `TF_NUM_INTEROP_THREADS` (default `"2"`), mengabaikan `RuntimeError` jika runtime TF sudah terinisialisasi.
- **Arsitektur model:**
  - `resnet50`: `ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))` + `GlobalAveragePooling2D` → **2048-D** (`float32`).
  - `mobilenetv3`: `MobileNetV3Small(weights="imagenet", include_top=False, pooling=None, input_shape=(224, 224, 3), include_preprocessing=False)` + `GlobalAveragePooling2D` → **576-D** (`float32`).
- **Langkah pra-inferensi per citra (`extract`):**
  1. Jalankan `preprocess_path(image_path, preprocess_mode)`.
  2. Resize dengan Pillow ke `(224, 224)` menggunakan `Image.Resampling.BILINEAR`.
  3. Konversi ke `float32` dengan shape `(1, 224, 224, 3)`.
  4. Terapkan fungsi `preprocess_input` spesifik model (`resnet50.preprocess_input` atau `mobilenet_v3.preprocess_input`).
  5. Jalankan `predict(..., verbose=0)` di dalam `threading.Lock()` (`self._prediction_lock`) untuk keamanan multi-thread.
  6. **Normalisasi L2:** jika `norm != 0`, `vector /= norm`.
- **Makna Matematis Jarak:** Karena baik vektor referensi maupun query sama-sama dinormalisasi L2 ($\|u\|_2 = \|v\|_2 = 1$), kuadrat jarak Euclidean yang dikembalikan oleh FAISS `IndexFlatL2` memenuhi:
  $$\|u - v\|_2^2 = 2 - 2\cos(\theta)$$
  sehingga pengurutan jarak terkecil ekuivalen dengan pengurutan *cosine similarity* terbesar.
- **Fallback Histogram (`seed_and_index.py`):** Jika opsi `--allow-fallback` diberikan dan TensorFlow gagal dimuat, skrip membangun deskriptor sementara berbasis histogram warna RGB (`bins = dimensions // 3`) dan menulis `training_manifest.json` dengan `{"feature_type":"color_histogram_fallback_not_for_research"}`. File ini tidak ada saat ini karena indeks dibangun dengan CNN ImageNet asli.

---

## 7. Mesin Indeks & Pencarian FAISS

Diimplementasikan di `backend/app/services/faiss_engine.py` sebagai singleton `engine = FaissEngine()`.

- **Format indeks:** `faiss.IndexIDMap(faiss.IndexFlatL2(dim))` — *exact brute-force L2 search* dengan pemetaan langsung ke kolom `medical_images.id` di SQLite.
- **Normalisasi ulang saat build:** `FaissEngine.build()` menormalisasi ulang setiap baris vektor dengan `np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)` sebelum `add_with_ids`.
- **Aturan nama file (`index_key`):** `{model_name}_{preprocess_mode}.index`. Untuk mode `raw`, jika file baru tidak ada, loader menyediakan kompatibilitas mundur ke nama lama (`resnet.index`, `resnet50.index`, `mobilenet.index`).
- **Pengukuran latensi:** `perf_counter()` hanya membungkus baris `index.search(...)` sehingga `latency_ms` **murni waktu pencarian FAISS**, tidak termasuk waktu baca disk, pra-pemrosesan citra, atau inferensi CNN.
- **Caching memori:** indeks yang telah dibaca disimpan di `self.indexes[key]`.

### Inventaris Aktual `backend/storage/faiss_db/` (14 file, 19,38 MB)

| Nama File | Tipe | `ntotal` | Dimensi (`d`) | Ukuran (byte) | Keterangan |
|---|---|---:|---:|---:|---|
| `resnet50_raw.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Aktif (P0) |
| `resnet50_cropping.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Aktif (P1, rebuild 16 Des) |
| `resnet50_clahe.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Aktif (P2) |
| `resnet50_thresholding.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Aktif (P3, rebuild 16 Des) |
| `resnet50_combined.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Aktif (P4, rebuild 16 Des) |
| `resnet.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Legacy (2 Des) |
| `resnet50.index` | `IndexIDMap` | 256 | 2048 | 2,099,290 | Legacy (2 Des) |
| `mobilenetv3_raw.index` | `IndexIDMap` | 256 | 576 | 591,962 | Aktif (P0) |
| `mobilenetv3_cropping.index` | `IndexIDMap` | 256 | 576 | 591,962 | Aktif (P1, rebuild 16 Des) |
| `mobilenetv3_clahe.index` | `IndexIDMap` | 256 | 576 | 591,962 | Aktif (P2) |
| `mobilenetv3_thresholding.index` | `IndexIDMap` | 256 | 576 | 591,962 | Aktif (P3, rebuild 16 Des) |
| `mobilenetv3_combined.index` | `IndexIDMap` | 256 | 576 | 591,962 | Aktif (P4, rebuild 16 Des) |
| `mobilenet.index` | `IndexIDMap` | 256 | 576 | 591,962 | Legacy (2 Des) |
| `vectors.npz` | NumPy archive | 256 | 2048 / 576 | 2,070,317 | Berisi `ids (256, int64)`, `resnet50_vectors (256, 2048, float32)`, `mobilenetv3_vectors (256, 576, float32)` |

---

## 8. Database SQLite & Skema ORM

Lokasi file: `backend/storage/medical_cbir.db` (446.464 byte). Dikonfigurasi di `backend/app/database.py` dengan `check_same_thread=False`.

### 8.1 DDL Aktual

```sql
CREATE TABLE medical_images (
    id INTEGER NOT NULL,
    image_name VARCHAR(128) NOT NULL,
    image_path VARCHAR(512) NOT NULL,
    class_label VARCHAR(64) NOT NULL,
    split VARCHAR(16) NOT NULL,
    dataset VARCHAR(32) NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE (image_path)
);

CREATE TABLE evaluation_logs (
    id INTEGER NOT NULL,
    model_name VARCHAR(32) NOT NULL,
    query_image_id INTEGER,
    latency_ms FLOAT NOT NULL,
    top_k INTEGER NOT NULL,
    correct INTEGER NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    FOREIGN KEY(query_image_id) REFERENCES medical_images (id)
);
```

### 8.2 Isi Aktual Database

- **`medical_images`: 322 baris**
  - `reference`: Benign (50), Malignant (41), Normal (165)
  - `query`: Benign (13), Malignant (11), Normal (42)
- **`evaluation_logs`: 3.906 baris** (rentang waktu `2026-12-01 16:28:10` s.d. `2026-12-17 02:32:54`):
  - Berdasarkan sumber: **3.890** dataset (`query_image_id IS NOT NULL`), **16** upload (`query_image_id IS NULL`).
  - Breakdown agregat:

| Model | `top_k` | Jumlah Log | Rata-rata Latensi (ms) | Rata-rata `correct` |
|---|---:|---:|---:|---:|
| `mobilenetv3` | 3 | 132 | 2.4142 | 0.5455 |
| `mobilenetv3` | 5 | 1,602 | 9.8991 | 0.5125 |
| `mobilenetv3` | 8 | 1 | 84.7554 | 0.0000 |
| `mobilenetv3` | 10 | 132 | 2.8169 | 0.6288 |
| `mobilenetv3` | 20 | 1 | 2.9138 | 0.0000 |
| `resnet50` | 1 | 3 | 25.9516 | 0.0000 |
| `resnet50` | 3 | 266 | 2.4260 | 0.4248 |
| `resnet50` | 5 | 1,533 | 9.6992 | 0.5532 |
| `resnet50` | 8 | 36 | 35.3377 | 0.0556 |
| `resnet50` | 10 | 198 | 4.7094 | 0.5707 |
| `resnet50` | 20 | 2 | 4.0938 | 0.0000 |

---

## 9. Backend FastAPI & Spesifikasi Lengkap API

### 9.1 Inisialisasi & Mount Statis (`backend/app/main.py`)

- Judul: `"Medical CBIR Research Benchmark"`, versi `"1.0.0"`.
- CORS: `allow_origins=["*"]`, `allow_credentials=True`, `allow_methods=["*"]`, `allow_headers=["*"]`.
- Static mounts:
  - `/static/evaluations` → `backend/storage/evaluation_results/`
  - `/static` → `DATASET_DIR` (`backend/dataset/` jika tersedia, selain itu `dataset/`), `check_dir=False`.
- Event `startup`: memanggil `Base.metadata.create_all(bind=engine)`.
- `backend/run.py` menambahkan wrapper Gradio `Blocks` yang di-mount pada `/ui`, serta endpoint `GET /` cadangan jika belum ada, dan menjalankan Uvicorn di `0.0.0.0:7860` (kompatibel Hugging Face Spaces).

### 9.2 Daftar Lengkap Endpoint

| Method | Path | Modul | Fungsi |
|---|---|---|---|
| `GET` | `/` | `main.py` | Metadata ringkas layanan (`name`, `status`, `docs`, `health`, `frontend`) |
| `GET` | `/api/health` | `main.py` | Status ketersediaan folder dataset & 10 indeks FAISS (`resnet50`/`mobilenetv3` × P0–P4) |
| `GET` | `/api/dataset-summary` | `routers/search.py` | Ringkasan jumlah citra, daftar kelas, dan daftar 66 citra query |
| `POST` | `/api/search` | `routers/search.py` | Pencarian kemiripan berbasis `query_image_id` dari split `query` |
| `POST` | `/api/search-upload` | `routers/search.py` | Pencarian *ephemeral* dari file unggahan lokal (maks 20 MB, dihapus setelah respons) |
| `POST` | `/api/evaluate` | `routers/benchmark.py` | Benchmark batch (confusion matrix, akurasi, presisi, latensi, ekspor CSV/JSON) |
| `POST` | `/api/benchmark` | `routers/benchmark.py` | Alias identik dari `POST /api/evaluate` |
| `GET` | `/api/dashboard-stats` | `routers/benchmark.py` | Jumlah citra & agregasi 500 baris `evaluation_logs` terbaru per model |
| `GET` | `/docs` | FastAPI built-in | Swagger UI interaktif |
| `GET` | `/ui` | `run.py` | Panel verifikasi runtime Gradio (hanya aktif jika dijalankan lewat `run.py`) |

### 9.3 Skema Request & Response Utama (`backend/app/schemas.py`)

#### `POST /api/search`
Request (`SearchRequest`):
```json
{
  "query_image_id": 1,
  "model": "resnet50",
  "top_k": 8,
  "preprocess_mode": "raw"
}
```
- Validasi: `model` ∈ `{"resnet50", "mobilenetv3"}`, `top_k` ∈ `[1, 50]`, `preprocess_mode` ∈ `{"raw", "cropping", "clahe", "thresholding", "combined"}`.
- Response (`SearchResponse`): `query_image_id`, `query_image_url`, `model`, `preprocess_mode`, `preprocessed_query_base64` (data URL PNG, thumbnail ≤1024px), `latency_ms`, `results[]` (`id`, `image_name`, `image_url`, `class_label`, `distance`).
- Logging: `correct = 1` jika kelas `results[0]` sama dengan `query.class_label` (akurasi Top-1).
- Kode error: `404` (query tidak ditemukan atau bukan split `query`), `409` (manifest bukan `imagenet_cnn`), `422` (validasi), `503` (indeks/TF gagal dimuat atau manifest rusak).

#### `POST /api/search-upload`
- Input: `multipart/form-data` (`file`, `model`, `top_k`, `preprocess_mode`).
- Validasi file: tidak kosong (`400`), ukuran ≤ `20 * 1024 * 1024` byte (`413`), verifikasi integritas `PIL.Image.verify()` dengan `LOAD_TRUNCATED_IMAGES = False` (`415`, termasuk perlindungan `DecompressionBombError`), ekstensi yang diizinkan `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`, `.pgm`, `.ppm`, `.pbm` atau MIME dalam `ALLOWED_UPLOAD_TYPES` (`415`).
- Penyimpanan: disimpan sementara via `NamedTemporaryFile(suffix=".png", delete=False)` dan **selalu dihapus** di blok `finally`.
- Response JSON (tanpa `response_model`): `query_image_url` (data URL base64 citra asli RGB), `preprocessed_query_base64` (data URL base64 citra terproses), `preprocess_mode`, `query_image_name`, `model`, `latency_ms`, `results[]`, `ephemeral_query: true`.
- Logging: `query_image_id=None`, `correct=0`.

#### `POST /api/evaluate` (dan alias `POST /api/benchmark`)
Request (`EvaluateRequest`):
```json
{
  "model": "both",
  "top_k": 5,
  "preprocess_mode": "raw",
  "compare_all_modes": false,
  "top_ks": [3, 5, 10]
}
```
- Validasi: `model` ∈ `{"resnet50", "mobilenetv3", "both"}`, `top_k` ∈ `[1, 50]`, `preprocess_mode` ∈ `{"raw", "cropping", "clahe", "thresholding", "combined", "all"}`, setiap nilai di `top_ks` ∈ `[1, 50]`.
- Response: `{"reports": [...]}` di mana tiap elemen memuat: `model`, `preprocess_mode`, `top_k`, `labels`, `matrix`, `accuracy`, `evaluated`, `average_latency_ms`, `tp`, `tn`, `fp`, `fn`, `precision`, `class_predictions[]` (`image_name`, `image_url`, `actual`, `predicted`), `csv_url`, `json_url`.
- Error: `400` (tidak ada query), `422` (`top_ks` di luar 1..50), `503` (indeks/TF gagal; transaksi di-rollback).

#### `GET /api/dashboard-stats`
Mengambil maksimal **500** baris terbaru `evaluation_logs` (`ORDER BY created_at DESC LIMIT 500`), lalu mengembalikan untuk `resnet50` dan `mobilenetv3`:
`searches`, `average_latency_ms`, `top1_accuracy` (`sum(log.correct) / len(items)`).

#### `GET /api/health`
Contoh struktur respons:
```json
{
  "status": "ok",
  "dataset_ready": true,
  "indexes": {
    "resnet50": {
      "raw": true, "cropping": true, "clahe": true, "thresholding": true, "combined": true
    },
    "mobilenetv3": {
      "raw": true, "cropping": true, "clahe": true, "thresholding": true, "combined": true
    }
  }
}
```

### 9.4 Formula Metrik di `backend/app/services/evaluator.py`

Pada fungsi `classification_metrics(matrix, accuracy)` untuk matriks $C$ berukuran $K \times K$ ($N = \sum_{i,j} C_{ij}$):

- `tp` = $\sum_{i} C_{ii}$ (total prediksi benar di diagonal)
- `fp` = $N - \text{tp}$ (total salah secara global / micro)
- `fn` = $N - \text{tp}$ (identik dengan `fp` pada klasifikasi single-label multiclass)
- `tn` = $\sum_{i=0}^{K-1} \max\!\left(N - \sum_j C_{ij} - \sum_j C_{ji} + C_{ii},\; 0\right)$ (penjumlahan TN one-vs-rest per kelas, sehingga nilainya dapat melebihi $N$, hingga $2N$ untuk 3 kelas; misalnya pada `tp=25, N=66`, `tn=91`)
- `precision` = rata-rata **macro** presisi kelas $C_{ii} / \sum_j C_{ji}$ untuk kelas yang memiliki penyebut > 0.

---

## 10. Skrip Offline, Audit, & Utilitas

| File | Fungsi |
|---|---|
| `backend/scripts/prepare_mias.py` | CLI (`--source`, `--info`, `--derived-info`, `--seed`, `--train-size`). Memvalidasi keberadaan metadata untuk setiap gambar, menentukan label gambar (Malignant > Benign > Normal), melakukan stratified split 80:20 (`random_state=42`), menghapus PNG lama lalu menulis RGB PNG ke `dataset/reference/` dan `dataset/query_test/`. |
| `backend/scripts/seed_and_index.py` | CLI (`--models`, `--modes`, `--allow-fallback`). Mengosongkan & mengisi ulang tabel `medical_images` dari `dataset/`, mengekstrak vektor fitur seluruh referensi untuk tiap `(model, mode)`, membangun `.index` FAISS, dan mengelola `training_manifest.json`. |
| `backend/scripts/_validate_preprocessing.py` | Unit check & sanity test: citra hitam 8×8, pengujian `THRESH_TRUNC` (90%) vs `THRESH_TOZERO` pada probe array, lalu menjalankan `cropping`, `thresholding`, `combined` pada seluruh 322 citra di `backend/dataset/` untuk mengecek shape, dtype, rasio crop terkecil, mask kosong, dan rasio piksel nonzero. |
| `backend/scripts/_audit_preprocessing_pipeline.py` | Mencetak statistik (`shape`, `dtype`, `min`, `max`, `mean`, `%>0`, `%==255`) tiap tahap pipeline P4 pada `mdb023.png` beserta uji round-trip PNG base64; juga menghitung orientasi `left`/`right`/`interior` seluruh dataset berdasarkan bounding box Otsu. |
| `backend/scripts/_audit_live_search_upload.py` | Mengirim HTTP `POST /api/search-upload` nyata ke `CBIR_API_URL` (default `http://localhost:8000`) menggunakan `mdb023.png`, `model=resnet50`, `top_k=1`, `preprocess_mode=combined`, lalu mencetak statistik `preprocessed_query_base64`. |
| `backend/scripts/_compare_clahe_combined.py` | Membandingkan output `clahe` vs `combined` (pada ROI crop & `breast_mask` yang identik) di seluruh 322 citra, menghitung MAD dan persentase piksel berubah (per-image & pooled), dan menyimpan ke `backend/storage/clahe_vs_combined_pixel_metrics.csv`. |
| `backend/scripts/_inspect_crop_rois.py` | Memeriksa statistik kontur ROI Otsu di 322 citra (persentil `y` dan `height`, kasus yang menyentuh tepi atas `y <= 2`, dan posisi `mdb023.png`). |
| `backend/scripts/_make_mdb023_crop_preview.py` | Menyimpan preview hasil `cropping` dari `mdb023.png` ke `backend/scripts/_mdb023_crop_preview.png`. |
| `backend/scripts/_make_preprocessing_montage.py` | Menghasilkan montage `backend/storage/preprocessing_montage_mdb023.png` (8 baris: `mdb023` + 3 sampel kiri + 4 sampel kanan dengan seed `23023`; 5 kolom: Original, Crop, CLAHE, Threshold, Combined) lengkap dengan label persentase area otot pektoral yang terpotong. |
| `eval_test.py` (root) | Skrip pengujian HTTP singkat menggunakan `urllib.request` ke `http://127.0.0.1:<port>/api/evaluate` (default port `8001`, `mobilenetv3`, `top_k=5`, timeout 600s). |
| `start.ps1` (root) | Skrip launcher PowerShell Windows: mendeteksi `python` (menghindari alias `WindowsApps` terlebih dahulu) dan `npm`, set env thread TF (`2`/`2`, `TF_CPP_MIN_LOG_LEVEL=2`), mengecek/menginstall dependensi backend & `frontend/node_modules`, menyalakan Uvicorn di port `8000` dan Vite di port `5173`, lalu membuka browser. |

---

## 11. Frontend React + Vite & Desain UI

### 11.1 Konfigurasi & Routing

- **`frontend/package.json`:** `react 18.3.1`, `react-dom 18.3.1`, `react-router-dom 6.28.0`, `recharts 2.15.0`, `lucide-react 0.468.0`, `vite 6.0.5`, `@vitejs/plugin-react 4.3.4`.
- **`frontend/vite.config.js`:** server listen di `0.0.0.0:5173`, proxy `/api` dan `/static` ke `process.env.VITE_API_URL || 'http://127.0.0.1:8000'`.
- **`frontend/.env` & `.env.example`:** `VITE_API_URL=http://localhost:8000`.
- **`frontend/vercel.json`:** rewrite `/(.*)` → `/index.html` untuk SPA routing.
- **`frontend/src/App.jsx`:** merender `<Navbar />` tetap di atas dengan 2 route:
  - `/` → `<SearchPage />`
  - `/dashboard` → `<DashboardPage />`
- **`frontend/src/api/cbirApi.js`:** menyediakan `API_BASE_URL`, `imageUrl()`, `searchUploadedImage()`, `getDatasetSummary()`, `getDashboardStats()`, `getHealth()`, `searchSimilar()`, dan `evaluateDataset()`.

### 11.2 Halaman & Komponen

1. **`Navbar.jsx`:** Brand `MedFind` dengan ikon `Activity`, navigasi tab `Search` (`/`) dan `Benchmark` (`/dashboard`).
2. **`SearchPage.jsx`:**
   - Banner peringatan setup jika backend tidak terjangkau, dataset belum siap, atau indeks belum tersedia (via `GET /api/health`).
   - Tab sumber citra: **Mini-MIAS** (dropdown 66 citra query) atau **Upload** (drag-and-drop / file picker, validasi ekstensi & batas 20 MB, preview object URL kecuali PGM/PPM/PBM).
   - Kontrol: dropdown Model (`ResNet-50 · 2048-D`, `MobileNetV3Small · 576-D`), dropdown Preprocessing Mode (`P0`–`P4`), slider `Top-K` (`1`–`20`, default `8`).
   - Panel status kaki sidebar menampilkan jumlah referensi dan status `index missing` jika `indexStatus[model]?.[preprocessMode] === false`.
   - **Query Comparison Viewport (2 panel berdampingan):** *Original Query* vs *Preprocessed Query · `{mode}`* (diambil dari `result.preprocessed_query_base64`).
   - **`TriageCard` (muncul setelah hasil tersedia):** menampilkan ringkasan proporsi kelas `Malignant`, `Benign`, `Normal` dan rata-rata jarak L2 beserta bar konsensus tersegmentasi.
   - Grid hasil menggunakan **`ImageResultCard.jsx`**, menampilkan thumbnail lazy-load, nomor urut `#01`..`#K`, badge kelas, nama citra, dan jarak L2 (3 desimal).
3. **`DashboardPage.jsx`:**
   - Kontrol header: dropdown model (`both`, `resnet50`, `mobilenetv3`), dropdown mode pra-pemrosesan (`P0`–`P4`), checkbox `Compare P0–P4` (`compare_all_modes`), tombol `Run benchmark` (selalu mengirim `top_ks: [3, 5, 10]`).
   - 4 kartu KPI: `DATASET IMAGES`, `ACCURACY`, `PRECISION`, `AVG LATENCY`.
   - **`ComparisonChart.jsx`:** grafik batang Recharts dual-Y-axis membandingkan `Top-1 accuracy (%)` (kiri, teal `#00685f`) dan `Latency (ms)` (kanan, slate `#213145`) antara ResNet-50 dan MobileNetV3.
   - Kartu ringkasan `Comparison` (ResNet-50, MobileNetV3Small, jumlah referensi/test).
   - Setelah benchmark dijalankan:
     - **Tabel `Evaluation Logs`:** kolom `Model`, `Preprocess`, `Top-K`, `TP`, `TN`, `FP`, `FN`, `Accuracy`, `Precision`, `Latency`, `Export CSV`.
     - **Grid Confusion Matrix:** kartu matriks `Actual \ Pred.`, akurasi chip, tombol download `CSV` & `JSON`, dan panel lipat `<details>` daftar prediksi per citra query dengan thumbnail dan highlight benar/salah.

### 11.3 Styling (`styles.css`) & Referensi Desain (`stitch_reference/`)

- `frontend/src/styles.css` (2.205 baris) berevolusi melalui beberapa lapisan:
  - Lapisan awal (baris 1–1416): tema teal/slate ringan menggunakan font `DM Sans`, `DM Mono`, `Manrope`.
  - Lapisan *Stitch clinical workspace theme* (mulai baris 1417): mengadaptasi sistem desain `stitch_reference/clinical_diagnostic_precision/DESIGN.md` (palet `#f8f9ff`, `#00685f`, `#006c49`, `#ba0035`, font `Inter` & `JetBrains Mono`, border hairline).
  - Lapisan akhir (baris 2090–2205): styling khusus `.triage-card`, `.query-comparison`, `.compare-mode-toggle`, dan penyesuaian responsif `@media (max-width: 700px)`.
- Folder `stitch_reference/` menyimpan dokumentasi desain (`DESIGN.md`) serta prototipe statis HTML/PNG (`model_benchmark`, `similarity_search_station`) sebagai acuan visual dan tidak ikut dibundel oleh Vite.

---

## 12. Hasil Evaluasi & Benchmark Tersimpan

Direktori `backend/storage/evaluation_results/` berisi **118 file** (59 pasangan `.csv` + `.json`), terdiri dari:
- 43 file *legacy* (sebelum skema `preprocess_mode`/`top_k` ditambahkan): 21 `resnet50`, 22 `mobilenetv3`
- 1 file `smoke` test (`n=2`, akurasi `1.0000`)
- 15 file skema baru (`raw` & `combined` × `top3`, `top5`, `top10`; untuk `resnet50/raw` terdapat 2 run tiap `top_k`)

> Catatan: belum ada file ekspor JSON/CSV tersimpan untuk mode `cropping` (P1), `clahe` (P2), maupun `thresholding` (P3) di folder `evaluation_results/`, meskipun kelima indeks FAISS per model sudah tersedia.

### 12.1 Tabel Hasil Terbaru (`n = 66` query, 256 referensi)

Urutan label confusion matrix: **`[Benign, Malignant, Normal]`** (baris = *actual*, kolom = *predicted*).

| Model | Mode | Top-K | Accuracy | Precision (Macro) | TP | TN | FP | FN | Avg Latency (ms) | Confusion Matrix |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mobilenetv3` | `raw` | 3 | **50.00%** | 31.46% | 33 | 99 | 33 | 33 | 2.29 | `[[2,2,9], [3,1,7], [7,5,30]]` |
| `mobilenetv3` | `raw` | 5 | **51.52%** | 30.92% | 34 | 100 | 32 | 32 | 2.59 | `[[1,2,10], [1,1,9], [8,2,32]]` |
| `mobilenetv3` | `raw` | 10 | **62.12%** | 32.03% | 41 | 107 | 25 | 25 | 2.90 | `[[0,0,13], [1,0,10], [1,0,41]]` |
| `mobilenetv3` | `combined` | 3 | **59.09%** | 40.71% | 39 | 105 | 27 | 27 | 2.54 | `[[2,1,10], [1,1,9], [2,4,36]]` |
| `mobilenetv3` | `combined` | 5 | **54.55%** | 24.63% | 36 | 102 | 30 | 30 | 4.40 | `[[0,1,12], [0,1,10], [1,6,35]]` |
| `mobilenetv3` | `combined` | 10 | **63.64%** | 32.31% | 42 | 108 | 24 | 24 | 2.74 | `[[0,1,12], [0,0,11], [0,0,42]]` |
| `resnet50` | `raw` | 3 | **57.58%** | **47.16%** | 38 | 104 | 28 | 28 | 3.23 | `[[3,2,8], [4,3,4], [9,1,32]]` |
| `resnet50` | `raw` | 5 | **56.06%** | 34.89% | 37 | 103 | 29 | 29 | 2.56 | `[[2,3,8], [2,1,8], [6,2,34]]` |
| `resnet50` | `raw` | 10 | **57.58%** | 26.46% | 38 | 104 | 28 | 28 | 3.00 | `[[1,0,12], [1,0,10], [4,1,37]]` |
| `resnet50` | `combined` | 3 | **34.85%** | 26.07% | 23 | 89 | 43 | 43 | 2.43 | `[[0,7,6], [1,5,5], [5,19,18]]` |
| `resnet50` | `combined` | 5 | **37.88%** | 24.95% | 25 | 91 | 41 | 41 | 2.44 | `[[0,7,6], [1,3,7], [5,15,22]]` |
| `resnet50` | `combined` | 10 | **56.06%** | 36.42% | 37 | 103 | 29 | 29 | 2.78 | `[[1,3,9], [0,1,10], [2,5,35]]` |

### 12.2 Observasi Utama dari Data Aktual

1. **Efek ketidakseimbangan kelas pada `top_k` besar:** pada `mobilenetv3/combined/top10`, akurasi mencapai 63,64% (`42/66`) **tetapi** seluruh prediksi Benign/Malignant hampir kolaps ke kelas mayoritas `Normal` (`42/42` Normal benar, `0/13` Benign, `0/11` Malignant — mendekati baseline *always-predict-Normal* yaitu `42/66 = 63,64%`).
2. **Dampak berlawanan `combined` (P4) pada kedua model:**
   - Pada **MobileNetV3Small**, `combined` meningkatkan akurasi di seluruh nilai `K` (+9,09% di K=3, +3,03% di K=5, +1,52% di K=10) dibanding `raw`.
   - Pada **ResNet-50**, `combined` menurunkan akurasi secara drastis di K=3 (57,58% → 34,85%) dan K=5 (56,06% → 37,88%) karena banyak citra `Normal` dan `Benign` tergeser prediksinya menjadi `Malignant` (19 dan 15 false positive `Malignant` dari kelas `Normal`).
3. **Presisi makro terbaik:** diraih oleh **`resnet50` + `raw` + `top-3`** (`47.16%`, akurasi `57.58%`).
4. **Latensi FAISS:** sangat cepat dan konsisten di rentang **~2,29–4,40 ms** per query untuk 256 vektor referensi.

---

## 13. Deployment, Dependensi, & Cara Menjalankan

### 13.1 Dependensi Backend (`backend/requirements.txt`)

- `fastapi>=0.110,<1.0`, `uvicorn[standard]>=0.27,<1.0`, `gradio==5.9.1`
- `sqlalchemy>=2.0,<3.0`, `pydantic>=2.6,<3.0`, `python-multipart>=0.0.9,<1.0`
- `Pillow>=10.0,<12.0`, `opencv-python-headless>=4.9,<4.12`, `numpy>=1.26,<3.0`
- `scikit-learn>=1.4,<2.0`, `faiss-cpu>=1.8,<2.0`
- `tensorflow-cpu>=2.16,<2.23; python_version >= "3.11"`
- `tensorflow-cpu==2.15.1; python_version < "3.11"`

### 13.2 Menjalankan Secara Lokal (Windows PowerShell)

**Cara otomatis (satu skrip):**
```powershell
.\start.ps1
```
Skrip akan memeriksa/menginstall dependensi, menjalankan FastAPI di `http://127.0.0.1:8000` dan Vite di `http://localhost:5173`.

**Cara manual (dari awal hingga siap pakai):**
```powershell
# 1. Install dependensi backend
python -m pip install -r backend/requirements.txt

# 2. Siapkan split RGB PNG dari MIAS/ (opsional jika dataset/ sudah ada)
python backend/scripts/prepare_mias.py

# 3. Seeding SQLite & build seluruh indeks FAISS P0-P4 (opsional jika .index sudah ada)
python backend/scripts/seed_and_index.py --models resnet50 mobilenetv3 --modes raw cropping clahe thresholding combined

# 4. Jalankan backend FastAPI
$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "2"
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# 5. Di terminal lain, jalankan frontend React
cd frontend
npm install
npm run dev
```

### 13.3 Konfigurasi Split Deployment

- **Backend (Hugging Face Spaces):**
  - `backend/README.md` mengatur front-matter Gradio SDK `5.9.1` dengan `app_file: run.py`.
  - `backend/Dockerfile.txt` menggunakan `python:3.10-slim`, menginstall `libgomp1` & `libgl1`, menyalin isi `backend/` ke `/app`, membuka akses `chmod -R 777 /app/storage`, dan mengekspos port `7860` (`uvicorn app.main:app --host 0.0.0.0 --port 7860`).
  - `backend/.gitattributes` melacak `*.index`, `*.db`, dan `*.png` via Git LFS.
- **Frontend (Vercel):**
  - `frontend/vercel.json` menyediakan SPA rewrite ke `/index.html`.
  - Set environment variable `VITE_API_URL` ke URL publik backend Hugging Face Spaces.

---

## 14. Riwayat Evolusi Repositori (Git)

| Commit | Pesan | Ringkasan Perubahan |
|---|---|---|
| `04126ec` | `commit pertama` | Inisialisasi awal proyek |
| `d4dd5b0` | `feat: add backend structure with FAISS engine and medical dataset` | Struktur backend, FAISS engine, dan dataset |
| `eda4c97` | `Prepare split deployment for Hugging Face Spaces and Vercel` | Penyiapan deployment terpisah HF Spaces & Vercel |
| `dc54c90` | `feat: initialize backend project structure and API documentation` | `backend/README.md` & wrapper `backend/run.py` |
| `af3f854` | `feat: initialize git repository and add backend run script` | Penyesuaian `backend/run.py` & `medical_cbir.db` |
| `fe5ab81` | `Update frontend with P0-P4 preprocessing selector, visual preview, and benchmark export` | Menambah `image_preprocessor.py`, 10 indeks P0–P4, pembaruan router/schema/evaluator, `ALUR_KERJA.md`, `start.ps1`, `eval_test.py`, dan UI P0–P4 |
| `8ef46c7` | `lagi` | Penyempurnaan `image_preprocessor.py` (mask pektoral, `THRESH_TRUNC`), 7 skrip audit/visualisasi di `backend/scripts/`, rebuild indeks `cropping`/`thresholding`/`combined`, serta ekspor `clahe_vs_combined_pixel_metrics.csv` & `preprocessing_montage_mdb023.png` |

---

## 15. Temuan Teknis, Ketidaksesuaian, & Keterbatasan Aktual

Daftar temuan penting hasil inspeksi langsung seluruh kode (berguna untuk pemeliharaan maupun penulisan laporan/skripsi):

1. **Bug nama field preview upload di `SearchPage.jsx`:** Baris 113 membaca `result?.query_preview_base64`, sedangkan `POST /api/search-upload` mengembalikan `query_image_url` (berisi data URL PNG base64). Akibatnya, browser jatuh ke object URL lokal (`activePreview`), sehingga untuk file unggahan format `.pgm/.ppm/.pbm`, panel *Original Query* tidak tampil.
2. **Kartu KPI `PRECISION` di `DashboardPage.jsx` selalu `—`:** Baris 26 membaca `metricModel?.precision`, padahal `GET /api/dashboard-stats` hanya mengembalikan `searches`, `average_latency_ms`, dan `top1_accuracy`.
3. **Teks hardcoded di `TriageCard` (`SearchPage.jsx`):** Baris 21–22 selalu menampilkan `"matches confirm malignant pathology"` dan persentase `"MALIGNANT"` bahkan ketika mayoritas hasil adalah `Normal` atau `Benign`.
4. **Pencampuran log di `evaluation_logs`:** Tabel tidak menyimpan kolom `preprocess_mode` maupun membedakan apakah log berasal dari `/api/search` (Top-1), `/api/search-upload` (selalu dicatat `correct=0` tanpa ground truth), atau `/api/evaluate` (majority voting `top_k`). Akibatnya, `top1_accuracy` dan `average_latency_ms` di `/api/dashboard-stats` mencampur ketiga jenis aktivitas dan semua mode P0–P4.
5. **Perbedaan definisi `TN` antara backend & fallback frontend:** `evaluator.py` menghitung `tn` sebagai penjumlahan TN one-vs-rest per kelas (bisa > `evaluated`, hingga `2N`), sedangkan fungsi `deriveCounts()` di `DashboardPage.jsx` menghitung `max(total - tp - fp - fn, 0)`. (Saat respons API menyertakan `item.tn`, UI memakai nilai backend.)
6. **Inkonsistensi asumsi warna di `image_preprocessor.py`:** `preprocess_array()` mengasumsikan input 3-channel berurutan **BGR** (`cv2.COLOR_BGR2RGB`), sementara `preprocess_path()` membuka citra via PIL dalam urutan **RGB** lalu memanggil `_preprocess_rgb()`. Penggunaan `preprocess_array` langsung dengan array RGB akan menukar kanal R dan B sebelum konversi grayscale.
7. **Pengecekan `training_manifest.json` tidak diterapkan di `benchmark.py`:** `routers/search.py` menolak indeks fallback histogram (`HTTP 409`), sedangkan `routers/benchmark.py` langsung memanggil `faiss_engine.load()` tanpa memeriksa manifest.
8. **Ketidaksesuaian `ALUR_KERJA.md` & `README.md` terhadap kode aktual:**
   - `ALUR_KERJA.md` menyebut sumber `MIAS/` berformat `.pgm` (aktualnya 322 `.png`), nama DB `app.db` (aktualnya `medical_cbir.db`), dan auto-rebuild indeks dari `vectors.npz` saat `.index` rusak (tidak ada kode pembacaan `vectors.npz` di `faiss_engine.py`).
   - `README.md` menyebut `CBIR_API_TARGET` dan pembatasan `allow_origins` untuk port `5173/5174`, padahal `vite.config.js` membaca `VITE_API_URL` dan `main.py` mengatur `allow_origins=["*"]` bersama `allow_credentials=True`.
   - `README.md` hanya mencantumkan 5 endpoint lama (belum mencatat `POST /api/search-upload` dan `POST /api/benchmark`).
9. **Ketidaksesuaian lokasi dataset antara skrip dan runtime:** `prepare_mias.py` dan `seed_and_index.py` menulis/membaca root `dataset/`, sementara `app/paths.py` memprioritaskan `backend/dataset/`. Jika dataset diperbarui di root tanpa disalin ke `backend/dataset/`, backend tetap melayani versi lama di `backend/dataset/`.
10. **Inkonsistensi folder dataset pada skrip audit:** `seed_and_index.py` membaca `dataset/` di root, sedangkan skrip audit (`_audit_preprocessing_pipeline.py`, `_compare_clahe_combined.py`, `_validate_preprocessing.py`, dll.) membaca langsung `backend/dataset/`.
11. **Belum ada ekspor benchmark untuk P1/P2/P3:** Di `backend/storage/evaluation_results/` hanya tersimpan hasil `raw` dan `combined` (serta file legacy), belum ada hasil evaluasi tersimpan untuk `cropping`, `clahe`, dan `thresholding`.
12. **Artefak debug/QA di repositori:** Beberapa file hasil audit (`_mdb023_crop_preview.png`, `preprocessing_montage_mdb023.png`, `clahe_vs_combined_pixel_metrics.csv`) ikut ter-commit pada `8ef46c7`, sementara file screenshot frontend (`*-check.png`, `*-verified.png`), `backend_8000*.log`, dan `archive.zip` hanya berada di lokal.
