<div align="center">

# Hematom

**Non-Contrast Head CT 3D Hemorrhage Measurement & Clinical Referral Workstation for District Hospitals (RSUD)**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](backend/app.py)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Three.js](https://img.shields.io/badge/Three.js-0.171-000000?logo=threedotjs&logoColor=white)](frontend/src/components/Viewer3D.tsx)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.19+-005CED?logo=onnx&logoColor=white)](backend/segmentation/predict.py)

</div>

---

> [!CAUTION]
> **CLINICAL SAFETY NOTICE — NOT A DIAGNOSTIC DEVICE**
> **ALAT BANTU UKUR & RINGKASAN — BUKAN ALAT DIAGNOSIS. Keputusan tindakan medis sepenuhnya berada pada dokter.**
> Hematom is an engineering measurement, 3D visualization, and structured referral summary aid. It has **not** undergone prospective clinical validation or medical device regulatory clearance (SaMD / AKD Kemenkes). All clinical decisions (local craniotomy, neurosurgical referral, or conservative management) remain **solely** under the responsibility of the attending physician.

---

## Overview

**Hematom** supports non-contrast head CT review and referral preparation for emergency physicians and general surgeons at Indonesian district hospitals (*RSUD kabupaten*). It runs on a hospital network or on a standalone workstation.

1. Validates incoming DICOM folders or NIfTI scans against head CT protocol rules (**Gatekeeper**).
2. Segments intracranial hemorrhage (**IPH, EDH, SDH, IVH**) with an uncertainty margin halo (*Tepi Ragu*).
3. Computes deterministic voxel volumes (`mL`), automated Kothari `ABC/2` caliper lines (`A`/`B`), `%` discrepancy, maximum thickness (`mm`), midline shift (`mm`), **Hemphill ICH Score (`0–6`)**, and surgical indication checklists.
4. Generates a verified Indonesian **SBAR clinical referral narrative** whose numeric values are strictly cross-checked against locked calculations.
5. Exports a ready-to-send **PDF clinical report** plus a **10-second 360° 3D turntable MP4 video**.

## UI Preview

![Hematom CT review workstation before a scan is loaded](docs/screenshots/workstation.png)

---

## System Architecture

```mermaid
flowchart LR
    A["DICOM Folder / NIfTI / ZIP"] --> B["Gatekeeper Validation<br/>(CT · Head · Slice <= 7.0 mm)"]
    B -->|Rejected| R["HTTP 422 Protocol Report"]
    B -->|Accepted| C["Segmentation Router<br/>(Ground Truth / ONNX 256x256 / HU Baseline)"]
    C --> D["3D Reconstruction<br/>(Isotropic Resampling + Marching Cubes .glb)"]
    C --> E["Deterministic Clinical Engine<br/>(Voxel mL · ABC/2 · Midline Shift · ICH Score · Guidelines)"]
    E --> F["SBAR Generator + Strict Numeric Verifier<br/>(Online OpenAI LLM / Local Ollama / SBAR Fallback)"]
    D --> G["React + Three.js Workstation<br/>(2D MPR + 3D Atlas Explorer + Light/Dark Mode)"]
    F --> G
    G --> H["Referral Package<br/>(ReportLab PDF + WebCodecs/FFmpeg 10s MP4)"]
```

---

## Key Features

- **Automatic CT Protocol Gatekeeper** ([gatekeeper.py](backend/ingestion/gatekeeper.py))
  - Rejects non-CT modalities (e.g., MR), non-cranial CT scans (abdomen/thorax via DICOM metadata tags and Hounsfield Unit anatomy inspection), and overly thick slice series (`> 7.0 mm`).
- **Synchronized 3-Plane 2D MPR Viewer** ([MprViewer.tsx](frontend/src/components/MprViewer.tsx))
  - Displays Axial, Coronal, and Sagittal views on a DICOM grayscale pure-black stage with *Brain* (`40/80`), *Subdural* (`80/200`), and *Bone* (`600/2800`) presets, hemorrhage overlays, yellow boundary-uncertainty fog, automated `ABC/2` calipers, and midline-shift indicators.
- **Interactive 3D Anatomical Workstation** ([Viewer3D.tsx](frontend/src/components/Viewer3D.tsx), [BrainPartsDrawer.tsx](frontend/src/components/BrainPartsDrawer.tsx))
  - Renders the CT-derived skull, CSF ventricles, hemorrhage segmentation, and uncertainty shells in a shared physical coordinate system. The **Z-Anatomy / BodyParts3D** reference atlas is fitted to the estimated intracranial bounds for orientation.
  - Supports anatomical and lobe colors, hemisphere visibility, wireframe, clipping, and a searchable list for hiding or isolating individual structures.
  - Supports light and dark themes.
- **Trained Multi-Window 2D U-Net (`ONNX Runtime`)** ([predict.py](backend/segmentation/predict.py), [colab_train_bhsd.py](scripts/colab_train_bhsd.py))
  - Uses three CT windows per slice (`Brain`, `Subdural`, `Bone`), batched inference, intracranial cavity masking, and entropy-based uncertainty.
- **Deterministic Clinical Math & Strict Numeric Guardrail** ([measurements.py](backend/clinical/measurements.py), [verifier.py](backend/clinical/verifier.py))
  - LLMs never calculate clinical figures. Every generated SBAR draft is parsed and verified against locked backend metrics; mismatched drafts are automatically rejected and regenerated (up to 3 retries with deterministic SBAR fallback).
- **Instant Referral Package** ([pdf_report.py](backend/export/pdf_report.py), [video_fallback.py](backend/export/video_fallback.py))
  - Generates an A4 Indonesian PDF summary report + 10-second 360° 3D MP4 video (client-side WebCodecs `mp4-muxer` with server `imageio-ffmpeg` fallback).

---

## AI Segmentation Training & Holdout Validation

The segmentation model ([unet.py](backend/segmentation/unet.py)) was trained on Google Colab (`Tesla T4`) using the full public **BHSD / MBHSeg 2025** head CT dataset (`mbhseg/mbhseg25`, `192` CT volumes with `471` radiologist voxel annotations remapped to canonical classes `IPH`, `EDH`, `SDH`, `IVH`). Five local evaluation patients were strictly held out from training.

| Metric / Split | Value | Notes |
| :--- | :---: | :--- |
| Dataset (`mbhseg/mbhseg25`) | `192` CTs (`0` skipped) | `163` train (`3,735` slices) / `29` val (`918` slices) |
| Training Schedule | `35` epochs (`256 x 256`) | Weighted CE + Multi-Class Soft Dice + FG Dice (`Tesla T4`) |
| **Best Validation FG Dice** | **`0.7303`** | Epoch `32` (`IPH 0.7577` · `SDH 0.6213` · `IVH 0.5822` · `EDH 0.0000`) |
| ONNX Export Parity | `3.81e-6` max abs diff | Single-file `models/hematom_unet.onnx` (`7.71 MB`) |

<details>
<summary>ONNX inference on five cases from the BHSD validation split</summary>

| Holdout Patient ID | Ground Truth (mL) | ONNX Pred (mL) | Foreground Dice | Inference Time |
| :--- | :---: | :---: | :---: | :---: |
| `ID_029ebbea_ID_563afa0901` | `28.48` | `33.75` | **`0.8281`** | `4.26 s` |
| `ID_02f779fb_ID_c4d7f33559` | `37.91` | `42.38` | **`0.8716`** | `4.84 s` |
| `ID_041e6601_ID_1fa1d20bba` *(open-skull/craniectomy)* | `29.02` | `31.85` | **`0.7230`** | `5.19 s` |
| `ID_0492041f_ID_b4fcf2f799` | `12.30` | `14.50` | **`0.8173`** | `5.57 s` |
| `ID_0b10cbee_ID_f91d6a7cd2` *(small 2.2 mL lesion)* | `2.20` | `0.96` | `0.0000` | `4.62 s` |

> The validation split informed checkpoint selection. EDH Dice was `0.0000`, and the model missed the annotated lesion in the `2.20 mL` case. These results describe performance on BHSD. Independent external and prospective clinical validation remain pending.

</details>

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API & Clinical Core** | Python `3.12`, FastAPI, Pydantic v2, `uvicorn`, `httpx` |
| **Medical Imaging & Geometry** | `pydicom`, `nibabel`, `SimpleITK`, `NumPy`, `SciPy`, `scikit-image`, `trimesh`, `fast-simplification` |
| **AI Inference & Training** | ONNX Runtime (`CPUExecutionProvider`), PyTorch, MONAI (training extra) |
| **Report & Media Export** | `ReportLab` (PDF), `imageio-ffmpeg` (server MP4 fallback), `mp4-muxer` + WebCodecs (browser MP4) |
| **Frontend UI & 3D Engine** | React `19`, TypeScript `5.7` (`strict`), Tailwind CSS v4, Vite `6`, `Three.js 0.171` (GLTF + Draco), `lucide-react` |

---

## Getting Started

### Prerequisites
- **Python `3.11` / `3.12`** with [`uv`](https://docs.astral.sh/uv/)
- **Node.js `20+`** with `pnpm` *(required only to build `frontend/dist/`; FastAPI serves the static bundle directly)*

### 1. Install Dependencies & Build Frontend
```bash
uv sync --extra dev
pnpm --dir frontend install
pnpm --dir frontend run typecheck
pnpm --dir frontend build
```

### 2. Optional Environment Configuration
Use [`.env.example`](.env.example) as a reference for setting process environment variables before starting the server. It lists host and port, CORS origins, and optional OpenAI-compatible or Ollama settings.

### 3. Train or Supply AI Model (Optional)
- If `models/hematom_unet.onnx` is present, `predict.py` uses ONNX Runtime automatically (`/api/health` reports `"segmentation_engine": "onnx"`). Without it, the HU physics baseline runs as fallback (`"hu_baseline"`).
- Train via Google Colab GPU: run [scripts/colab_train_bhsd.py](scripts/colab_train_bhsd.py) using `google-colab-cli` and download `hematom_unet.onnx` into `models/`.
- Train on local GPU:
  ```bash
  uv sync --extra train
  uv run python run.py train --data-dir path/to/dataset --epochs 30
  ```

### 4. Generate Demo Fixtures & Start Server
```bash
uv run python run.py generate-demo
uv run python run.py serve
```
Open [the local workstation](http://127.0.0.1:5000). From another machine on the LAN, use the server's LAN address and configured port.

### 5. Run Test Suite & Benchmarks
```bash
uv run pytest -v
uv run python run.py benchmark
```

---

## API Overview

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Engine status (`onnx` / `hu_baseline`), LLM readiness, clinical disclaimer |
| `POST` | `/api/upload` | Upload DICOM files/ZIP or NIfTI + run gatekeeper, segmentation & 3D mesh generation |
| `GET` | `/api/demo/bhsd-cases` | List available local BHSD evaluation cases |
| `POST` | `/api/demo/load/{preset}` | Load `ich_head`, `abdomen_reject` (422 gatekeeper demo), or `bhsd/{patient_id}` |
| `GET` | `/api/scans/{scan_id}/volume` | Stream gzip-packed HU + segmentation + uncertainty volume for 2D MPR |
| `GET` | `/api/scans/{scan_id}/mesh/{layer}` | Fetch `.glb` mesh (`skull`, `brain`, `ventricles`, `iph`, `edh`, `sdh`, `ivh`, `uncertainty`) |
| `POST` | `/api/scans/{scan_id}/clinical` | Recalculate ICH Score, surgical checklist, and verified SBAR narrative |
| `POST` | `/api/scans/{scan_id}/export/pdf` | Generate clinical referral PDF report |
| `POST` | `/api/scans/{scan_id}/export/video` | Server-side 10-second 360° MP4 fallback |

---

## Project Structure

```text
├── AGENTS.md                        # Clinical invariants, coordinate contract & engineering rules
├── PLAN.md                          # Phased roadmap & risk mitigation register
├── run.py                           # CLI entrypoint (serve, benchmark, generate-demo, train)
├── pyproject.toml                   # Python dependencies, pytest & ruff config
├── .env.example                     # Optional runtime & LLM configuration template
├── backend/
│   ├── app.py                       # FastAPI server + static SPA hosting
│   ├── config.py                    # Paths, CORS, CT windows, thresholds & LLM env vars
│   ├── clinical/                    # Voxel volume, ABC/2, MLS, ICH Score, guidelines, SBAR verifier
│   ├── ingestion/                   # DICOM/NIfTI loaders & head-CT protocol gatekeeper
│   ├── reconstruction/              # Cavity/skull/ventricle extraction & Marching Cubes GLB builder
│   ├── segmentation/                # CT windowing, HU baseline, 2.5D U-Net, ONNX predictor & trainer
│   └── export/                      # ReportLab PDF generator & FFmpeg 3D turntable fallback
├── frontend/
│   ├── public/assets/               # Bundled Z-Anatomy brain.glb atlas & Draco WASM decoder
│   └── src/
│       ├── components/              # MprViewer, Viewer3D, BrainPartsDrawer, ClinicalPanel, GatekeeperModal
│       └── utils/                   # Three.js brainAtlas helpers & volumePack decoder
├── scripts/                         # Benchmark, Colab T4 trainer, and DICOM demo generator
└── tests/                           # Gatekeeper, clinical math, numeric verifier, ONNX & E2E API tests
```

---

## Attributions & Dataset Licensing

- **3D Anatomical Brain Atlas**: **Z-Anatomy / BodyParts3D** — © Z-Anatomy Contributors & Database Center for Life Science (DBCLS), licensed under **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** (`frontend/public/assets/atlas/brain.glb`, packaged via [`itayinbarr/brainproject`](https://github.com/itayinbarr/brainproject) under Apache-2.0). Patient pathology clots, ventricles, and skull are reconstructed directly from each patient's CT scan.
- **Training Dataset**: **BHSD / MBHSeg 2025** ([`mbhseg/mbhseg25`](https://huggingface.co/datasets/mbhseg/mbhseg25) on HuggingFace).
- **PhysioNet CT-ICH Compatibility**: Supported locally once downloaded by an authorized user under PhysioNet's official Data Use Agreement (DUA); no authentication bypass is implemented.
