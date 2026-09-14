"""Utilitas penyimpanan lokal hasil analisis dan manajemen scan Hematom."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from backend.config import ANALYSIS_DIR, MESH_DIR, REPORT_DIR, UPLOAD_DIR, VOLUME_DIR


def generate_scan_id() -> str:
    return uuid.uuid4().hex[:8]


def get_scan_paths(scan_id: str) -> dict[str, Path]:
    return {
        "upload_dir": UPLOAD_DIR / scan_id,
        "mesh_dir": MESH_DIR / scan_id,
        "volume_path": VOLUME_DIR / f"{scan_id}.bin.gz",
        "analysis_path": ANALYSIS_DIR / f"{scan_id}.json",
        "report_dir": REPORT_DIR / scan_id,
    }


def save_analysis(scan_id: str, data: dict[str, Any]) -> Path:
    path = ANALYSIS_DIR / f"{scan_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_analysis(scan_id: str) -> dict[str, Any] | None:
    path = ANALYSIS_DIR / f"{scan_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_scans() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not ANALYSIS_DIR.exists():
        return items
    for p in sorted(ANALYSIS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "scan_id": d.get("scan_id", p.stem),
                    "filename": d.get("filename", "scan"),
                    "timestamp": d.get("timestamp", ""),
                    "volume_voxel_ml": d.get("measurements", {}).get("volume_voxel_ml", 0.0),
                    "discrepancy_pct": d.get("measurements", {}).get("discrepancy_pct", 0.0),
                    "ich_score": d.get("clinical", {}).get("ich_score", {}).get("total_score"),
                }
            )
        except Exception:
            continue
    return items
