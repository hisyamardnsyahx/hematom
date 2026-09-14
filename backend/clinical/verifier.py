"""Verifikator angka ketat untuk mencegah halusinasi numerik dalam narasi rujukan."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from backend.clinical.ich_score import IchScoreResult
from backend.clinical.measurements import ClinicalMeasurements


class VerificationMismatch(BaseModel):
    field: str
    found_text: str
    found_value: float
    expected_value: float | list[float]
    reason: str


class VerificationResult(BaseModel):
    passed: bool
    checked_count: int
    mismatches: list[VerificationMismatch] = []
    missing_fields: list[str] = []
    canonical_numbers: dict[str, Any] = {}


def _normalize_decimal(raw: str) -> float:
    return float(raw.strip().replace(",", "."))


def build_canonical_numbers(
    measurements: ClinicalMeasurements,
    ich_score: IchScoreResult,
) -> dict[str, Any]:
    """Kumpulkan angka kanonik terkunci sebagai satu-satunya sumber kebenaran narasi."""
    return {
        "volume_voxel_ml": round(measurements.volume_voxel_ml, 1),
        "volume_voxel_ml_exact": round(measurements.volume_voxel_ml, 2),
        "volume_abc2_ml": round(measurements.abc2.volume_abc2_ml, 1),
        "volume_abc2_ml_exact": round(measurements.abc2.volume_abc2_ml, 2),
        "discrepancy_pct": round(measurements.discrepancy_pct, 1),
        "midline_shift_mm": round(measurements.midline_shift.shift_mm, 1),
        "max_thickness_mm": round(measurements.max_thickness_mm, 1),
        "a_cm": round(measurements.abc2.a_cm, 1),
        "b_cm": round(measurements.abc2.b_cm, 1),
        "c_cm": round(measurements.abc2.c_cm, 1),
        "iph_ml": round(measurements.subtype_volumes_ml.get("iph", 0.0), 1),
        "edh_ml": round(measurements.subtype_volumes_ml.get("edh", 0.0), 1),
        "sdh_ml": round(measurements.subtype_volumes_ml.get("sdh", 0.0), 1),
        "ivh_ml": round(measurements.subtype_volumes_ml.get("ivh", 0.0), 1),
        "ich_score": int(ich_score.total_score),
        "gcs": int(ich_score.gcs),
        "age": int(ich_score.age),
        "mortality_30d_pct": int(ich_score.mortality_30d_pct),
    }


def _close(a: float, b: float, tol: float = 0.16) -> bool:
    return abs(a - b) <= tol


def verify_narrative_numbers(text: str, canonical: dict[str, Any]) -> VerificationResult:
    """Periksa semua angka medis di teks narasi terhadap angka hitungan terkunci."""
    norm_text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    mismatches: list[VerificationMismatch] = []
    missing_fields: list[str] = []
    checked_count = 0

    # 1. Cek pasangan berlabel wajib yang harus ada & tepat
    labeled_checks: list[tuple[str, str, float, float]] = [
        ("volume_voxel_ml", r"volume\s*(?:voxel|3d)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:ml|cc)", float(canonical["volume_voxel_ml"]), 0.16),
        ("volume_abc2_ml", r"abc\s*/\s*2\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:ml|cc)", float(canonical["volume_abc2_ml"]), 0.16),
        ("discrepancy_pct", r"selisih\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%", float(canonical["discrepancy_pct"]), 0.6),
        ("midline_shift_mm", r"(?:midline\s*shift|pergeseran\s*garis\s*tengah)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*mm", float(canonical["midline_shift_mm"]), 0.16),
        ("ich_score", r"ich\s*score\s*[:=]?\s*(\d+)(?:\s*/\s*6)?", float(canonical["ich_score"]), 0.01),
        ("gcs", r"gcs\s*[:=]?\s*(\d+)", float(canonical["gcs"]), 0.01),
        ("age", r"(?:umur|usia)\s*[:=]?\s*(\d+)\s*(?:tahun|thn|th)", float(canonical["age"]), 0.01),
    ]

    for field, pattern, expected, tol in labeled_checks:
        matches = list(re.finditer(pattern, norm_text, flags=re.IGNORECASE))
        if not matches:
            missing_fields.append(field)
            continue
        for m in matches:
            checked_count += 1
            val = _normalize_decimal(m.group(1))
            if not _close(val, expected, tol=tol):
                mismatches.append(
                    VerificationMismatch(
                        field=field,
                        found_text=m.group(0),
                        found_value=val,
                        expected_value=expected,
                        reason=f"Nilai {field} di narasi ({val}) berbeda dari hitungan terkunci ({expected}).",
                    )
                )

    # 2. Cek seluruh angka bersatuan ml/cc/mm/% agar tidak ada angka asing/halusinasi di kalimat bebas
    allowed_ml = sorted(
        {
            float(canonical["volume_voxel_ml"]),
            float(canonical["volume_voxel_ml_exact"]),
            float(canonical["volume_abc2_ml"]),
            float(canonical["volume_abc2_ml_exact"]),
            float(canonical["iph_ml"]),
            float(canonical["edh_ml"]),
            float(canonical["sdh_ml"]),
            float(canonical["ivh_ml"]),
            15.0,
            30.0,
        }
    )
    allowed_mm = sorted(
        {
            float(canonical["midline_shift_mm"]),
            float(canonical["max_thickness_mm"]),
            5.0,
            10.0,
            15.0,
        }
    )
    allowed_pct = sorted(
        {
            float(canonical["discrepancy_pct"]),
            round(float(canonical["discrepancy_pct"])),
            float(canonical["mortality_30d_pct"]),
            20.0,
        }
    )

    unit_patterns: list[tuple[str, str, list[float], float]] = [
        ("satuan_ml", r"(\d+(?:\.\d+)?)\s*(?:ml|cc)\b", allowed_ml, 0.16),
        ("satuan_mm", r"(\d+(?:\.\d+)?)\s*mm\b", allowed_mm, 0.16),
        ("satuan_persen", r"(\d+(?:\.\d+)?)\s*%", allowed_pct, 0.6),
    ]

    for kind, pat, allowed, tol in unit_patterns:
        for m in re.finditer(pat, norm_text, flags=re.IGNORECASE):
            val = _normalize_decimal(m.group(1))
            checked_count += 1
            if not any(_close(val, ref, tol=tol) for ref in allowed):
                mismatches.append(
                    VerificationMismatch(
                        field=kind,
                        found_text=m.group(0),
                        found_value=val,
                        expected_value=allowed,
                        reason=f"Angka '{m.group(0)}' tidak cocok dengan daftar nilai klinis terkunci.",
                    )
                )

    passed = len(mismatches) == 0 and len(missing_fields) == 0
    return VerificationResult(
        passed=passed,
        checked_count=checked_count,
        mismatches=mismatches,
        missing_fields=missing_fields,
        canonical_numbers=canonical,
    )
