# AGENTS.md — Memori Proyek, Protokol Kerja, & Log Serah Terima Agent AI

> **WAJIB DIBACA SEBELUM BEKERJA.**
> File ini adalah **sumber kebenaran operasional tunggal (*single source of truth*)** bagi semua agent AI yang bekerja pada repositori `medical_cbir_faiss` (**MedFind / MammoCBIR**). Tujuannya agar setiap agent **tidak keluar konteks (*out of context*)**, langsung mengetahui kondisi aktual proyek, apa yang sudah dikerjakan, dan apa yang harus dikerjakan berikutnya.
>
> Untuk referensi teknis mendalam (tabel metrik lengkap, DDL, diagram Mermaid, detail algoritma, dsb.), rujuk [DOKUMENTASI_LENGKAP.md](DOKUMENTASI_LENGKAP.md).

---

## 1. Protokol Wajib Agent AI (READ → WORK → UPDATE)

Setiap agent AI yang masuk ke repositori ini **WAJIB** mengikuti 3 langkah berikut tanpa pengecualian:

1. **SEBELUM mulai mengerjakan tugas (READ):**
   - Baca keseluruhan file `AGENTS.md` ini, terutama bagian **Status Proyek Terkini**, **Aturan & Batasan Penting**, **Backlog Prioritas**, dan **Log Pengerjaan Terakhir**.
   - Jangan mengandalkan `README.md` atau `ALUR_KERJA.md` sebagai acuan tunggal karena keduanya sudah tertinggal dari implementasi aktual (lihat Bagian 5).
   - Verifikasi perubahan terbaru dengan `git status` dan `git log -n 5 --oneline` jika perlu.

2. **SELAMA mengerjakan tugas (WORK):**
   - Patuhi seluruh aturan teknis pada Bagian 3 (jangan memodifikasi file dataset mentah, perhatikan dualitas `dataset/` vs `backend/dataset/`, gunakan nama field API yang sesuai, dll.).
   - Jika tugas mengubah kode, jalankan verifikasi/pengujian yang relevan (mis. skrip audit, `npm run build`, uji endpoint, atau cek sintaks Python) sebelum menyatakan selesai.
   - Jangan merusak/menghapus hasil evaluasi historis di `backend/storage/evaluation_results/` kecuali diminta eksplisit.

3. **SETELAH selesai mengerjakan tugas (UPDATE — WAJIB):**
   - **Perbarui Bagian 2 (Status Proyek Terkini)** jika ada perubahan kondisi (indeks baru, DB berubah, endpoint baru, hasil benchmark baru, dll.).
   - **Perbarui Bagian 5 (Backlog & Masalah Diketahui)**: ubah status item yang sudah selesai menjadi `[DONE]` atau tambahkan temuan/bug baru yang muncul.
   - **Tambahkan entri baru di Bagian 6 (Log Riwayat Pengerjaan Agent)** di **urutan paling atas (terbaru di atas)** menggunakan template pada Bagian 7. Catat secara ringkas namun lengkap:
     - Tanggal/waktu & nama/peran agent
     - Tugas/instruksi pengguna
     - Ringkasan perubahan yang dilakukan
     - Daftar file yang dibuat/diubah/dihapus
     - Perintah/verifikasi yang dijalankan & hasilnya (lulus/gagal + metrik jika ada)
     - Catatan/tindak lanjut wajib untuk agent berikutnya
   - Jika ada perubahan besar pada arsitektur, API, skema DB, atau hasil benchmark, selaraskan juga `DOKUMENTASI_LENGKAP.md`.

---

## 2. Status Proyek Terkini (Snapshot Aktual)

- **Nama Proyek:** MedFind / MammoCBIR (`medical_cbir_faiss`)
- **Tujuan:** Sistem *Content-Based Image Retrieval* (CBIR) & benchmark akademik untuk citra mammogram **Mini-MIAS** menggunakan CNN pretrained ImageNet (**ResNet-50** & **MobileNetV3Small**) + pencarian *exact L2* **FAISS**. **Bukan untuk diagnosis klinis.**
- **Commit Git Terakhir:** `8ef46c7` (`lagi`)
- **Terakhir Diperbarui oleh Agent:** `2026-12-20` (penyusunan `DOKUMENTASI_LENGKAP.md` & `AGENTS.md`)

### Kondisi Komponen Utama

| Komponen | Lokasi | Status Aktual |
|---|---|---|
| Dataset Sumber | `MIAS/` | **322 file `.png`** grayscale `L` 1024×1024 (71,39 MB), **bukan `.pgm`**. Di-ignore Git. |
| Metadata CSV | `mias_info.csv`, `mias_derived_info.csv` | 330 baris, 322 `REFNUM` unik (`Benign`/`Malignant`/`Normal`). Koordinat `X, Y, RADIUS` diabaikan. |
| Dataset Siap Pakai | `dataset/` & `backend/dataset/` | Identik (322 RGB PNG, 99,68 MB): `reference/` = **256** (`Benign 50`, `Malignant 41`, `Normal 165`), `query_test/` = **66** (`Benign 13`, `Malignant 11`, `Normal 42`). `backend/dataset/` di-track Git untuk deploy HF Spaces. |
| Preprocessing | `backend/app/services/image_preprocessor.py` | **5 mode P0–P4 aktif**: `raw`, `cropping` (Otsu kontur ≥2% + hapus segitiga pektoral 22%×18%), `clahe` (`clipLimit=2.0`, `tileGridSize=(8,8)`), `thresholding` (`THRESH_TRUNC` 90% max), `combined` (crop→CLAHE→threshold+mask). |
| Feature Extractor | `backend/app/services/feature_extractor.py` | Lazy-load + cache + `Lock` thread-safe. `resnet50` = **2048-D**, `mobilenetv3` (`MobileNetV3Small`, `include_preprocessing=False`) = **576-D**, resize 224×224 bilinear, L2 normalized. |
| Indeks FAISS | `backend/storage/faiss_db/` | **10 indeks aktif P0–P4** (`{model}_{mode}.index`, `IndexIDMap(IndexFlatL2)`, `ntotal=256`) + 3 indeks legacy (`resnet.index`, `resnet50.index`, `mobilenet.index`) + `vectors.npz`. **Tidak ada** `training_manifest.json` (berarti indeks CNN asli). |
| Database SQLite | `backend/storage/medical_cbir.db` | **Bukan `app.db`**. `medical_images` = **322** baris, `evaluation_logs` = **3.906** baris (3.890 dataset, 16 upload). |
| Hasil Evaluasi | `backend/storage/evaluation_results/` | 118 file (59 CSV + 59 JSON): 43 legacy, 1 smoke, 15 skema baru (`raw` & `combined` × `top3/5/10`). **Belum ada hasil tersimpan untuk `cropping` (P1), `clahe` (P2), `thresholding` (P3).** |
| Backend API | `backend/app/` | FastAPI v1.0.0. CORS `allow_origins=["*"]`. Static: `/static` → `DATASET_DIR`, `/static/evaluations` → `evaluation_results/`. Wrapper HF Spaces: `backend/run.py` (Gradio `/ui`, port `7860`). |
| Frontend UI | `frontend/src/` | React 18 + Vite 6 + React Router + Recharts. Route: `/` (`SearchPage`) dan `/dashboard` (`DashboardPage`). Tema mengacu `stitch_reference/clinical_diagnostic_precision/DESIGN.md`. Deploy target: Vercel (`vercel.json`). |
| Artefak Audit | `backend/storage/` & `backend/scripts/` | `clahe_vs_combined_pixel_metrics.csv` (322 citra: Mean MAD `0.3472`, Mean piksel berubah `4.2586%`), `preprocessing_montage_mdb023.png`, `_mdb023_crop_preview.png`. |

### Ringkasan Benchmark Terbaru (`n=66`, `evaluation_results/`)

- **Akurasi tertinggi:** `mobilenetv3` + `combined` + `top-10` = **63,64%** (catatan: kolaps ke kelas mayoritas `Normal` 42/42, Benign 0/13, Malignant 0/11).
- **Presisi makro tertinggi:** `resnet50` + `raw` + `top-3` = **47,16%** (akurasi **57,58%**).
- **Dampak `combined` (P4) vs `raw` (P0):**
  - `mobilenetv3`: **naik** di semua K (`50.00%→59.09%` K=3, `51.52%→54.55%` K=5, `62.12%→63.64%` K=10).
  - `resnet50`: **turun drastis** di K=3 (`57.58%→34.85%`) dan K=5 (`56.06%→37.88%`) akibat banyak `Normal`/`Benign` terprediksi `Malignant`.
- **Latensi FAISS:** ~**2,29–4,40 ms** (hanya waktu `index.search`, tidak termasuk preprocessing/inferensi CNN).

---

## 3. Arsitektur, Endpoint, & Aturan Teknis (Anti Out-of-Context)

### 3.1 Endpoint API Aktif

- `GET /` — Info dasar layanan
- `GET /api/health` — Status `dataset_ready` & ketersediaan 10 indeks (`resnet50`/`mobilenetv3` × P0–P4)
- `GET /api/dataset-summary` — Ringkasan dataset & daftar 66 citra query
- `POST /api/search` — Body JSON: `{ query_image_id, model, top_k, preprocess_mode }` → return `preprocessed_query_base64`, `results[]`, `latency_ms`
- `POST /api/search-upload` — `FormData`: `file` (≤20 MB), `model`, `top_k`, `preprocess_mode` → **ephemeral** (file temp dihapus di `finally`), return `query_image_url` (base64), `preprocessed_query_base64`, `query_image_name`, `ephemeral_query: true`
- `POST /api/evaluate` (alias: `POST /api/benchmark`) — Body JSON: `{ model ("resnet50"|"mobilenetv3"|"both"), top_k, preprocess_mode ("..."|"all"), compare_all_modes, top_ks }` → return `reports[]` + ekspor CSV/JSON
- `GET /api/dashboard-stats` — Statistik dataset & agregasi **500 baris terbaru** `evaluation_logs` (`searches`, `average_latency_ms`, `top1_accuracy` — **tidak ada `precision`**)
- `GET /docs` — Swagger UI | `GET /ui` — Gradio (hanya via `backend/run.py`)

### 3.2 Aturan & Jebakan Teknis yang Wajib Diperhatikan

1. **Dualitas folder dataset:** `backend/app/paths.py` memprioritaskan `backend/dataset/` sebelum root `dataset/`. Namun `prepare_mias.py` dan `seed_and_index.py` masih menargetkan root `dataset/`. Jika mengubah dataset/split, pastikan kedua folder tersinkronisasi.
2. **Urutan kanal warna di `image_preprocessor.py`:** `preprocess_array()` mengasumsikan input 3-channel **BGR** (`cv2.COLOR_BGR2RGB`), sedangkan `preprocess_path()` membuka gambar via PIL (**RGB**) lalu memanggil `_preprocess_rgb()`. Jangan kirim array RGB langsung ke `preprocess_array()`.
3. **Thresholding P3/P4 bukan mask biner:** `_apply_threshold_mask()` default memakai `cv2.THRESH_TRUNC` (90% max) agar tekstur grayscale tetap utuh. `tozero` hanya untuk eksperimen internal.
4. **Thread & environment TensorFlow (Windows):** selalu set `TF_NUM_INTRAOP_THREADS=2` dan `TF_NUM_INTEROP_THREADS=2` saat menjalankan backend atau indexing. Perhatikan `backend/requirements.txt`: Python `<3.11` memakai `tensorflow-cpu==2.15.1`, Python `>=3.11` memakai `tensorflow-cpu>=2.16,<2.23`.
5. **Env frontend:** `frontend/vite.config.js` dan `frontend/src/api/cbirApi.js` membaca **`VITE_API_URL`** (bukan `CBIR_API_TARGET`). Default: `http://localhost:8000` (atau `http://127.0.0.1:8000`).
6. **Perhitungan metrik `evaluator.py`:** `tp = sum(diag)`, `fp = fn = total - tp`, `tn = sum(one-vs-rest TN per class)` (nilainya bisa melebihi `total`, hingga `2*total`), `precision = macro average`. Jangan campur dengan rumus `total - tp - fp - fn`.
7. **Git LFS & ignore:** `*.index`, `*.db`, dan `*.png` di `backend/` dilacak Git LFS (`backend/.gitattributes`). Root `dataset/`, `MIAS/`, `archive.zip`, `evaluation_results/`, dan screenshot QA di-ignore Git.
8. **Skema `evaluation_logs`:** saat ini tidak memiliki kolom `preprocess_mode`; `/api/search-upload` menulis `correct=0`. Hati-hati jika menafsirkan `top1_accuracy` dari `/api/dashboard-stats`.

### 3.3 Perintah Referensi Cepat (PowerShell Windows)

```powershell
# Menjalankan backend + frontend sekaligus
.\start.ps1

# Backend manual
$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "2"
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# Frontend manual
cd frontend; npm run dev

# Build frontend untuk verifikasi
cd frontend; npm run build

# Validasi preprocessing P0-P4 di 322 citra
python backend/scripts/_validate_preprocessing.py

# Rebuild indeks FAISS (contoh hanya mode tertentu)
python backend/scripts/seed_and_index.py --models resnet50 mobilenetv3 --modes raw cropping clahe thresholding combined

# Smoke test endpoint live upload
python backend/scripts/_audit_live_search_upload.py
```

---

## 4. Riwayat Pengerjaan Proyek (Baseline Historis Git)

| Urutan / Commit | Ringkasan Pekerjaan yang Sudah Selesai |
|---|---|
| `04126ec` (`commit pertama`) | Inisialisasi awal repositori proyek. |
| `d4dd5b0` | Menambahkan struktur backend FastAPI dengan mesin FAISS, database SQLite, dan dataset Mini-MIAS siap pakai. |
| `eda4c97` | Menyiapkan konfigurasi *split deployment*: backend untuk Hugging Face Spaces & frontend untuk Vercel (`vercel.json`). |
| `dc54c90` | Menambahkan metadata & dokumentasi `backend/README.md` serta wrapper Gradio `backend/run.py`. |
| `af3f854` | Penyesuaian `backend/run.py` dan pembaruan `backend/storage/medical_cbir.db`. |
| `fe5ab81` | Implementasi penuh fitur eksperimen **P0–P4**: menambah `image_preprocessor.py`, 10 indeks FAISS `{model}_{mode}.index`, pembaruan router/schema/evaluator (`top_ks`, `compare_all_modes`, ekspor CSV/JSON dengan TP/TN/FP/FN/Precision), `ALUR_KERJA.md`, `start.ps1`, `eval_test.py`, dan UI React P0–P4 (preview query ganda, tabel evaluasi, toggle *Compare P0–P4*). |
| `8ef46c7` (`lagi`) | Penyempurnaan `image_preprocessor.py` (mask segitiga pektoral 22%×18%, `THRESH_TRUNC` 90%, deteksi sisi dinding dada berbasis bounding box Otsu + fallback pita tepi), rebuild indeks `cropping`/`thresholding`/`combined` untuk kedua model, pembuatan 7 skrip audit/visualisasi di `backend/scripts/`, ekspor `clahe_vs_combined_pixel_metrics.csv` & `preprocessing_montage_mdb023.png`, serta `_mdb023_crop_preview.png`. |

---

## 5. Backlog Prioritas & Masalah yang Diketahui

Gunakan status: `[OPEN]` belum dikerjakan, `[IN_PROGRESS]` sedang dikerjakan, `[DONE]` selesai.

| ID | Prioritas | Status | Area | Deskripsi Masalah / Pekerjaan |
|---|---|---|---|---|
| `B-01` | Tinggi | `[OPEN]` | Frontend (`SearchPage.jsx`) | Baris 113 membaca `result?.query_preview_base64`, padahal `/api/search-upload` mengembalikan `query_image_url` (data URL PNG base64). Akibatnya upload `.pgm/.ppm/.pbm` gagal menampilkan preview asli. |
| `B-02` | Tinggi | `[OPEN]` | Frontend (`SearchPage.jsx`) | `TriageCard` (baris 21–22) melakukan hardcode teks `"matches confirm malignant pathology"` dan `"MALIGNANT"` bahkan saat mayoritas hasil adalah `Normal` atau `Benign`. |
| `B-03` | Tinggi | `[OPEN]` | Backend + Frontend | `DashboardPage.jsx` membaca `metricModel?.precision`, tetapi `GET /api/dashboard-stats` tidak mengembalikan field `precision` (kartu KPI `PRECISION` selalu `—`). |
| `B-04` | Tinggi | `[OPEN]` | Backend (`models.py`, `search.py`, `benchmark.py`) | Tabel `evaluation_logs` belum menyimpan kolom `preprocess_mode` maupun jenis sumber (`dataset_search`, `upload`, `evaluate`), dan `/api/search-upload` selalu menyimpan `correct=0`, sehingga statistik dashboard tercampur. |
| `B-05` | Sedang | `[OPEN]` | Eksperimen / Benchmark | Belum ada file hasil evaluasi JSON/CSV tersimpan untuk mode **P1 (`cropping`)**, **P2 (`clahe`)**, dan **P3 (`thresholding`)** di `backend/storage/evaluation_results/`. Jalankan `POST /api/evaluate` dengan `compare_all_modes: true` untuk melengkapi perbandingan penuh P0–P4. |
| `B-06` | Sedang | `[OPEN]` | Backend (`routers/benchmark.py`) | `evaluate()` belum memanggil validasi `training_manifest.json` seperti `validate_model_index()` di `routers/search.py` (berisiko mengevaluasi indeks fallback histogram jika ada). |
| `B-07` | Sedang | `[OPEN]` | Backend (`evaluator.py` vs `DashboardPage.jsx`) | Definisi `TN` berbeda antara `evaluator.py` (sum one-vs-rest per kelas, bisa `> evaluated`) dan fallback `deriveCounts()` di `DashboardPage.jsx` (`max(total - tp - fp - fn, 0)`). Perlu diseragamkan dan diberi keterangan jelas (micro vs macro vs one-vs-rest) untuk laporan riset. |
| `B-08` | Sedang | `[OPEN]` | Backend (`image_preprocessor.py`) | `preprocess_array()` mengasumsikan input BGR, sementara `preprocess_path()` memproses RGB via `_preprocess_rgb()`. Perjelas parameter/docstring atau samakan kontrak warna. |
| `B-09` | Sedang | `[OPEN]` | Skrip & Paths | `prepare_mias.py` dan `seed_and_index.py` mengarah ke root `dataset/`, sementara `app/paths.py` dan skrip audit memprioritaskan `backend/dataset/`. Perlu disatukan/disinkronkan otomatis. |
| `B-10` | Rendah | `[OPEN]` | Backend (`faiss_engine.py`) | Tidak ada mekanisme auto-rebuild dari `vectors.npz` ketika file `.index` rusak (sebelumnya diklaim di `ALUR_KERJA.md`). Juga pastikan `vectors.npz` diperbarui atau dihapus jika tidak dipakai lagi. |
| `B-11` | Rendah | `[OPEN]` | Dokumentasi | Sinkronkan `README.md` & `ALUR_KERJA.md` dengan kondisi aktual (`.png` bukan `.pgm`, `medical_cbir.db` bukan `app.db`, `VITE_API_URL`, `allow_origins=["*"]`, daftar endpoint terbaru). |
| `B-12` | Rendah | `[OPEN]` | Riset / Evaluasi | Pertimbangkan metrik ramah *class imbalance* (F1-macro, Balanced Accuracy, Recall per kelas—terutama `Malignant`, Precision@K, mAP) karena kelas `Normal` mendominasi 64,3% dataset. |
| `B-13` | Rendah | `[OPEN]` | Investigasi Model | Analisis mengapa mode `combined` (P4) menurunkan akurasi `resnet50` drastis di `top-3` (`57.58%→34.85%`) & `top-5` (`56.06%→37.88%`) namun meningkatkan `mobilenetv3` di semua `K`. |
| `B-14` | Rendah | `[OPEN]` | Keamanan / CORS | `backend/app/main.py` memakai `allow_origins=["*"]` bersama `allow_credentials=True`; sebaiknya dibatasi ke origin frontend saat produksi. |

---

## 6. Log Riwayat Pengerjaan Agent (Terbaru di Atas)

> **Instruksi:** Setiap agent AI **wajib menambahkan entri baru di bagian paling atas daftar di bawah ini** (di atas entri sebelumnya) segera setelah menyelesaikan tugas.

### [2026-12-20 02:27 WIB] — Pembuatan `AGENTS.md` (Handoff & Memori Agent)
- **Agent / Peran:** Antigravity (Documentation & Context Architecture)
- **Permintaan Pengguna:** Membuat satu file panduan/memori agent berdasarkan `DOKUMENTASI_LENGKAP.md` agar semua agent AI memahami keseluruhan proyek, riwayat pengerjaan, dan wajib mencatat hasil kerja terakhirnya.
- **Yang Dikerjakan:**
  - Menyusun `AGENTS.md` di root proyek berisi protokol wajib `READ → WORK → UPDATE`, snapshot status aktual proyek, aturan/jebakan teknis anti out-of-context, riwayat commit Git, backlog terstruktur (`B-01` s.d. `B-14`), log pengerjaan, dan template entri baru.
- **File Dibuat / Diubah:**
  - `AGENTS.md` (dibuat)
- **Verifikasi yang Dijalankan:**
  - Disinkronkan langsung dengan fakta terverifikasi di `DOKUMENTASI_LENGKAP.md` (commit `8ef46c7`). Tidak ada perubahan kode runtime.
- **Status & Tindak Lanjut untuk Agent Berikutnya:**
  - Tidak ada perubahan kode aplikasi yang tertunda. Backlog prioritas tinggi yang siap dikerjakan berikutnya: `B-01`, `B-02`, `B-03`, `B-04`, dan menjalankan benchmark lengkap P0–P4 (`B-05`).

### [2026-12-20 02:20 WIB] — Audit Menyeluruh & Pembuatan `DOKUMENTASI_LENGKAP.md`
- **Agent / Peran:** Antigravity (Codebase Audit & Technical Documentation)
- **Permintaan Pengguna:** Membaca keseluruhan isi proyek dan membuat satu file `.md` yang menjelaskan keseluruhan proyek secara detail.
- **Yang Dikerjakan:**
  - Memetakan struktur direktori lengkap (`MIAS/`, `dataset/`, `backend/`, `frontend/`, `stitch_reference/`).
  - Membaca seluruh file kode sumber backend (`app/`, `scripts/`, `run.py`, `requirements.txt`, `Dockerfile.txt`), frontend (`src/`, `vite.config.js`, `package.json`, `vercel.json`, `styles.css`), konfigurasi root (`start.ps1`, `eval_test.py`, `.gitignore`), serta `DESIGN.md`.
  - Menginspeksi isi aktual SQLite (`medical_cbir.db`), metadata indeks FAISS (13 `.index` + `vectors.npz`), `mias_info.csv`, `mias_derived_info.csv`, `clahe_vs_combined_pixel_metrics.csv`, dan 59 file JSON evaluasi.
  - Memeriksa riwayat 7 commit Git (`04126ec`–`8ef46c7`) dan mencatat 12 temuan teknis/ketidaksesuaian dokumentasi lama.
  - Menulis dokumentasi lengkap berbahasa Indonesia ke `DOKUMENTASI_LENGKAP.md`.
- **File Dibuat / Diubah:**
  - `DOKUMENTASI_LENGKAP.md` (dibuat)
- **Verifikasi yang Dijalankan:**
  - Pemeriksaan konsistensi jumlah data: dataset `256 + 66 = 322` (identik di `dataset/` dan `backend/dataset/`), `evaluation_logs = 3.906` (`3.890` dataset + `16` upload), `evaluation_results = 59` pasangan CSV+JSON, 12 baris tabel evaluasi terbaru cocok 100% dengan JSON sumber.
- **Status & Tindak Lanjut untuk Agent Berikutnya:**
  - Selesai. Semua temuan telah dipindahkan ke tabel Backlog Bagian 5 di file ini (`B-01` s.d. `B-14`).

---

## 7. Template Entri Log (Salin & Isi di Bagian 6 Paling Atas)

```markdown
### [YYYY-MM-DD HH:MM WIB] — <Judul Singkat Pekerjaan>
- **Agent / Peran:** <Nama agent / model / peran>
- **Permintaan Pengguna:** <Ringkasan instruksi user>
- **ID Backlog Terkait:** <mis. B-01, B-03, atau "Tugas baru">
- **Yang Dikerjakan:**
  - <Poin 1: perubahan spesifik & alasannya>
  - <Poin 2: ...>
- **File Dibuat / Diubah / Dihapus:**
  - `<path/file>` (dibuat / diubah / dihapus)
- **Verifikasi yang Dijalankan:**
  - `<perintah test/build/audit>` → <hasil: LULUS / GAGAL + angka/ringkasan>
- **Status & Tindak Lanjut untuk Agent Berikutnya:**
  - <Apa yang sudah beres, apa yang masih belum/blocked, dan rekomendasi langkah berikutnya>
```
