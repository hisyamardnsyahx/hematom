# AGENTS.md — Panduan Kerja & Invarian Teknis Proyek Hematom

Dokumen ini menjadi kontrak teknis dan klinis bagi seluruh agent dan developer yang bekerja di repositori `D:\HEMATON`.

## Misi Proyek

**Hematom** adalah aplikasi web (mendukung **online/jaringan maupun lokal/offline**) untuk RSUD kabupaten di Indonesia yang membantu dokter IGD (dokter umum) dan dokter bedah umum mengevaluasi CT kepala non-kontras pada kasus stroke perdarahan (ICH) dan cedera kepala (EDH, SDH, IVH), sebelum memutuskan operasi di tempat, rujuk ke bedah saraf di RS pengampu, atau konservatif.

## Arsitektur & Struktur Direktori

- `backend/` — Server Python FastAPI, ingestion DICOM/NIfTI, penjaga pintu (gatekeeper), segmentasi (ONNX / Ground Truth / HU Baseline), rekonstruksi mesh `.glb` (Marching Cubes), modul klinis deterministik, verifikator angka, dan ekspor PDF/MP4.
- `frontend/` — SPA React 19 + TypeScript + Tailwind CSS v4 + Three.js + `mp4-muxer`, di-build ke `frontend/dist/` dan disajikan langsung oleh FastAPI.
- `scripts/` — Skrip benchmark dataset terbuka (`benchmark_ct_ich.py`) dan generator fixture demo lokal (`generate_demo_fixtures.py`).
- `tests/` — Suite pengujian otomatis `pytest` (gatekeeper, rumus pengukuran, ICH score & checklist, verifikator angka, end-to-end API).
- `data/` — Dataset sampel & fixture demo lokal (tidak di-commit ke git).
- `outputs/` — Hasil pemrosesan scan, mesh `.glb`, paket volume, laporan PDF, dan hasil benchmark (tidak di-commit ke git).
- `models/` — Bobot model segmentasi `.onnx` / `.pth` (tidak di-commit ke git).

## Invarian Non-Negosiasi

1. **Kompatibel Online & Lokal di RSUD**:
   - Seluruh aset statis ter-bundle mandiri di `frontend/dist/` sehingga aplikasi berjalan cepat baik saat di-host online/jaringan RS maupun secara lokal tanpa internet.
   - Narasi LLM dapat memakai endpoint online OpenAI-compatible (`HEMATOM_LLM_API_URL` + `HEMATOM_LLM_API_KEY`), Ollama lokal (`OLLAMA_URL`), maupun fallback SBAR deterministik.
2. **Matematika Medis Deterministik**:
   - Seluruh pengukuran volume voxel (`mL`), rumus `ABC/2`, selisih `%`, ketebalan maksimum (`mm`), *midline shift* (`mm`), flag IVH, ICH Score (`0–6`), dan checklist indikasi bedah wajib dihitung di `backend/clinical/` secara deterministik.
   - LLM **tidak pernah** menghitung atau menaksir angka medis.
3. **Verifikator Angka Ketat (`backend/clinical/verifier.py`)**:
   - Setiap narasi rujukan (baik dari LLM online, Ollama lokal, maupun template SBAR) wajib lolos `verify_narrative_numbers()`. Jika ada angka klinis yang meleset dari hasil hitungan terkunci atau angka wajib hilang, draft wajib ditolak dan diulang (maksimal 3 percobaan, dengan fallback SBAR deterministik yang dijamin lulus).
4. **Penafian Keselamatan Klinis**:
   - Setiap halaman UI, laporan PDF, dan narasi rujukan wajib menampilkan label tegas:
     **"ALAT BANTU UKUR & RINGKASAN — BUKAN ALAT DIAGNOSIS. Keputusan tindakan medis sepenuhnya berada pada dokter."**
5. **Kontrak Koordinat & Satuan Fisik**:
   - Volume internal disimpan berorientasi `(Z, Y, X)` dalam Hounsfield Unit (`float32` / `int16`).
   - Spacing fisik `(sz, sy, sx)` selalu dalam satuan milimeter (`mm`), volume selalu dalam mililiter (`mL = mm³ / 1000.0`).
   - Semua mesh `.glb` dalam satu scan (`skull`, `ventricles`, `iph`, `edh`, `sdh`, `ivh`, `uncertainty`) wajib memakai satu titik pusat `origin_center_mm` bersama dengan pemetaan sumbu Three.js:
     - `Three.X = (col * sx) - center_x` (Kiri/Kanan)
     - `Three.Y = (slice * sz) - center_y` (Inferior/Superior — sumbu potong Axial)
     - `Three.Z = (row * sy) - center_z` (Anterior/Posterior)
   - Dengan demikian seluruh struktur sejajar akurat hingga milimeter dan sinkron 1:1 dengan slider irisan MPR 2D.
6. **Kepatuhan Akses Dataset**:
   - Jangan pernah melewati otentikasi atau DUA PhysioNet secara tidak sah. Jika dataset PhysioNet belum diunduh lokal dengan kredensial resmi pengguna, gunakan sumber terbuka publik tanpa otentikasi (`mbhseg/mbhseg25` BHSD di HuggingFace) atau generator sintetis yang ditandai jujur.

## Perintah Standar

- Pasang dependensi Python: `uv sync --extra dev`
- Pasang dependensi & build frontend: `pnpm --dir frontend install && pnpm --dir frontend build`
- Buat fixture demo lokal: `uv run python run.py generate-demo`
- Jalankan Uji Malam Ini (5 pasien + wireframe): `uv run python run.py benchmark`
- Jalankan semua tes: `uv run pytest -v`
- Jalankan server web (port 5000): `uv run python run.py serve`
