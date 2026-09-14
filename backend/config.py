"""Konfigurasi global aplikasi Hematom."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
MESH_DIR = OUTPUT_DIR / "meshes"
VOLUME_DIR = OUTPUT_DIR / "volumes"
REPORT_DIR = OUTPUT_DIR / "reports"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
BENCHMARK_DIR = OUTPUT_DIR / "benchmarks"
MODEL_DIR = BASE_DIR / "models"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

for _d in (
    DATA_DIR,
    OUTPUT_DIR,
    UPLOAD_DIR,
    MESH_DIR,
    VOLUME_DIR,
    REPORT_DIR,
    ANALYSIS_DIR,
    BENCHMARK_DIR,
    MODEL_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Label segmentasi perdarahan intrakranial (4 kelas + latar belakang)
LABEL_NAMES: dict[int, str] = {
    0: "Latar Belakang",
    1: "Intraparenkim (IPH)",
    2: "Epidural (EDH)",
    3: "Subdural (SDH)",
    4: "Intraventrikel (IVH)",
}

LABEL_KEYS: dict[int, str] = {
    1: "iph",
    2: "edh",
    3: "sdh",
    4: "ivh",
}

LABEL_COLORS_HEX: dict[int, str] = {
    1: "#ef4444",
    2: "#f97316",
    3: "#ec4899",
    4: "#38bdf8",
}

LABEL_COLORS_RGBA: dict[int, tuple[int, int, int, int]] = {
    1: (239, 68, 68, 235),
    2: (249, 115, 22, 235),
    3: (236, 72, 153, 235),
    4: (56, 189, 248, 235),
}

# Preset window CT (Window Level, Window Width) dalam Hounsfield Unit
CT_WINDOWS: dict[str, tuple[float, float]] = {
    "brain": (40.0, 80.0),
    "subdural": (80.0, 200.0),
    "bone": (600.0, 2800.0),
}

# Batas Penjaga Pintu (Gatekeeper)
MAX_SLICE_THICKNESS_MM = 7.0
MIN_SLICES = 8
MAX_HEAD_WIDTH_MM = 250.0
MAX_HEAD_HEIGHT_MM = 260.0
MIN_HEAD_WIDTH_MM = 85.0

# Model, CORS & LLM opsional (API online OpenAI-compatible atau Ollama lokal)
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("HEMATOM_CORS_ORIGINS", "*").split(",")
    if origin.strip()
] or ["*"]
ONNX_MODEL_PATH = MODEL_DIR / "hematom_unet.onnx"
LLM_API_URL = os.environ.get("HEMATOM_LLM_API_URL", "").strip()
LLM_API_KEY = os.environ.get("HEMATOM_LLM_API_KEY", "").strip()
LLM_MODEL = os.environ.get("HEMATOM_LLM_MODEL", "gpt-4o-mini")
OLLAMA_URL = os.environ.get("HEMATOM_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("HEMATOM_OLLAMA_MODEL", "qwen2.5:3b")

CLINICAL_DISCLAIMER = (
    "ALAT BANTU UKUR & RINGKASAN — BUKAN ALAT DIAGNOSIS. "
    "Keputusan tindakan medis sepenuhnya berada pada dokter yang merawat."
)
