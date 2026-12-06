# PLAN.md — Peta Jalan Pengembangan Hematom

## Ringkasan Masalah & Nilai Tambah

CT scan mulai didistribusikan ke 514 kabupaten/kota, namun radiolog dan dokter saraf sering tidak berada di tempat saat kasus stroke perdarahan atau trauma kepala datang di IGD. Dokter IGD dan dokter bedah umum saat ini menaksir volume perdarahan secara manual menggunakan penggaris pada layar (`ABC/2`) dan mengirim foto layar via WhatsApp ke dokter bedah saraf di RS pengampu.

**Hematom** menyediakan alat ukur dan ringkasan klinis 3D yang berjalan **online maupun lokal** di RSUD kabupaten, berbahasa Indonesia, dengan output berupa paket rujukan siap kirim (PDF + video 3D 10 detik) dalam hitungan detik.

---

## Peta Jalan Bertahap

### Fase 0 — Uji Malam Ini (Benchmark Awal & Wireframe 3D)
- **Target**: Memvalidasi selisih antara volume voxel ground-truth dan rumus `ABC/2` pada 5 pasien CT perdarahan otak publik, serta memverifikasi ekstraksi permukaan 3D Marching Cubes.
- **Keluaran**:
  - Skrip `scripts/benchmark_ct_ich.py` (mendukung data lokal PhysioNet CT-ICH, streaming sampel publik BHSD `mbhseg/mbhseg25` via `remotezip`, dan fallback sintetis terkalibrasi).
  - Laporan `outputs/benchmarks/ct_ich_5patients.md` & `.csv`.
  - Render wireframe 3D `outputs/benchmarks/sample_wireframe.png` + `sample_clot.glb`.

### Fase 1 — Ingestion DICOM/NIfTI & Penjaga Pintu (Gatekeeper)
- **Target**: Membaca folder/ZIP DICOM PACS dan NIfTI dengan konversi HU akurat dan spacing fisik riil dari `ImagePositionPatient`, lalu menolak otomatis scan non-CT, CT bukan kepala (misal CT perut), atau irisan terlalu tebal (`> 7,0 mm`).
- **Keluaran**: `backend/ingestion/dicom_loader.py`, `nifti_loader.py`, `gatekeeper.py`, dan `tests/test_gatekeeper.py`.

### Fase 2 — Rumus Klinis Terkunci, ICH Score & Checklist Pedoman
- **Target**: Implementasi deterministik volume per subtipe (IPH, EDH, SDH, IVH), `ABC/2` (metode Kothari 1996) lengkap dengan koordinat garis ukur `A`/`B`, ketebalan maksimum, *midline shift*, deteksi IVH, lokasi supratentorial/infratentorial, ICH Score (Hemphill 2001, `0–6`), dan checklist indikasi bedah (AHA/ASA 2022 & Brain Trauma Foundation).
- **Keluaran**: `backend/clinical/measurements.py`, `ich_score.py`, `guidelines.py`, `tests/test_measurements.py`, `tests/test_ich_and_guidelines.py`.

### Fase 3 — Segmentasi AI, Peta "Ragu" & Rekonstruksi Mesh `.glb`
- **Target**:
  - 3-channel CT windowing (`Brain 40/80`, `Subdural 80/200`, `Bone 600/2800`).
  - Engine segmentasi 3 mode: `ground_truth` (mask anotasi), `onnx` (2.5D U-Net + MC-Dropout), dan `hu_baseline` (deteksi HU intrakranial + peta ragu tepi `38–54 HU`) sehingga aplikasi langsung berjalan pada hari pertama.
  - Ekstraksi anatomi tengkorak (`HU > 320`) & ventrikel CSF (`-5..18 HU`), konversi Marching Cubes + smoothing Taubin menjadi file `.glb` terpusat + `volume_pack.bin.gz` untuk MPR browser 60 FPS.
- **Keluaran**: `backend/segmentation/*`, `backend/reconstruction/*`.

### Fase 4 — Narasi SBAR, Verifikator Angka Ketat & Paket Rujukan Cepat
- **Target**:
  - Generator narasi Bahasa Indonesia fleksibel (API LLM online bila dikonfigurasi, Ollama lokal bila tersedia, atau SBAR deterministik).
  - Verifikator angka ketat (`backend/clinical/verifier.py`) yang menolak dan mengulang otomatis jika ada angka berbeda dari hitungan terkunci.
  - Ekspor PDF klinis (`reportlab`, `< 0,5 detik`) dan video 3D berputar 360° 10 detik (WebCodecs `mp4-muxer` di browser `≤ 3 detik` + fallback `imageio-ffmpeg` di server).
- **Keluaran**: `backend/clinical/narrative.py`, `verifier.py`, `backend/export/pdf_report.py`, `video_fallback.py`, `backend/app.py`.

### Fase 5 — Frontend Adegan Demo & Produksi
- **Target**: Antarmuka IGD RSUD berbahasa Indonesia dengan 3 irisan MPR tersinkron (kiri), tengkorak transparan + gumpalan merah menyala + kabut kuning + *stencil clipping plane* (kanan), input GCS/umur, checklist menyala, dan tombol **"Kirim ke Bedah Saraf"**.
- **Keluaran**: `frontend/` ter-bundle penuh di `frontend/dist/` dengan nol dependensi CDN.

### Fase 6 — Pelatihan & Validasi Klinis Lanjutan (Pasca-MVP)
- **Target**:
  - Melatih `backend/segmentation/train.py` (PyTorch + MONAI di RTX 4050) pada **BHSD (192 volume)**, **PhysioNet CT-ICH (75–82 pasien setelah DUA)**, **INSTANCE 2022**, dan **HemSeg-200**, lalu mengekspor ke `models/hematom_unet.onnx`.
  - Uji prospektif terbatas dengan RSUD & RS pengampu untuk kalibrasi ambang klinis dan populasi Indonesia.

---

## Risiko, Keterbatasan & Mitigasi ("Lubang" yang Harus Diperhatikan)

| Risiko / Lubang | Dampak | Mitigasi Teknis & Klinis |
| :--- | :--- | :--- |
| **Data latih publik sedikit & bukan populasi Indonesia** | Risiko bias morfologi, variasi protokol CT lokal RSUD, atau artefak gerak. | Tampilkan peta "ragu" (kabut kuning) di tepi segmentasi; dukung kalibrasi ulang bobot ONNX pada data lokal; wajib tinjau dokter pada irisan MPR 2D. |
| **Keputusan operasi berisiko tinggi** | Kesalahan pengukuran dapat memicu operasi yang tidak tepat atau keterlambatan rujukan. | Penafian tegas **"BUKAN ALAT DIAGNOSIS"** di seluruh layar, PDF, dan narasi; tampilkan hasil voxel berdampingan dengan garis ukur `ABC/2` agar dokter bisa memverifikasi visual langsung. |
| **Angka ambang pedoman (15 mL, 30 mL, 10 mm, 5 mm)** | Variasi antar pedoman internasional dan PNPK Kemenkes / pedoman kolegium bedah saraf lokal. | Setiap item checklist menampilkan sumber rujukan (AHA/ASA 2022, Brain Trauma Foundation) dan penanda status verifikasi pedoman lokal RS/PNPK. |
| **Izin edar perangkat lunak medis (SaMD / AKD Kemenkes)** | Aplikasi belum boleh dipasarkan atau dipakai sebagai alat diagnosis mandiri tanpa uji klinis & regulasi. | Posisikan tahap awal sebagai prototipe riset / alat bantu hitung & dokumentasi terstruktur untuk uji validasi bersama klinisi sebelum pengurusan izin edar. |
| **Kompresi DICOM PACS lama** | Beberapa alat CT RSUD menyimpan transfer syntax JPEG2000 / RLE. | Gunakan `pydicom` + `SimpleITK` fallback pada loader untuk kompatibilitas transfer syntax DICOM yang luas. |
