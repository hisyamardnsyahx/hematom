"""Penjaga Pintu (Gatekeeper) untuk menolak non-CT, bukan CT kepala, atau irisan terlalu tebal."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from backend.config import (
    MAX_HEAD_HEIGHT_MM,
    MAX_HEAD_WIDTH_MM,
    MAX_SLICE_THICKNESS_MM,
    MIN_HEAD_WIDTH_MM,
    MIN_SLICES,
)
from backend.ingestion.models import GatekeeperResult, LoadedVolume

NON_HEAD_KEYWORDS = (
    "ABDOMEN",
    "ABD",
    "PERUT",
    "PELVIS",
    "CHEST",
    "THORAX",
    "TORAKS",
    "LUNG",
    "PARU",
    "LIVER",
    "HEPAR",
    "KIDNEY",
    "RENAL",
    "SPINE",
    "LUMBAR",
    "VERTEBRA",
    "EXTREMITY",
    "KNEE",
    "SHOULDER",
    "ANKLE",
    "WRIST",
    "FEMUR",
    "HEART",
    "CARDIAC",
    "CORONARY",
)

HEAD_KEYWORDS = ("HEAD", "BRAIN", "CRANI", "SKULL", "KEPALA", "OTAK", "NEURO", "CEREBR")


def _extract_matched_keyword(text: str, keywords: tuple[str, ...]) -> str | None:
    upper = text.upper()
    for kw in keywords:
        if kw in upper:
            return kw
    return None


def validate_head_ct(vol: LoadedVolume) -> GatekeeperResult:
    """Validasi apakah volume layak diproses sebagai CT kepala non-kontras."""
    hu = vol.hu_zyx
    sz, sy, sx = vol.spacing_zyx
    num_slices = int(hu.shape[0])
    meta = vol.metadata or {}

    # 1. Cek Modalitas DICOM
    modality = str(meta.get("Modality") or "").strip().upper()
    if modality and modality != "CT":
        return GatekeeperResult(
            accepted=False,
            code="NOT_CT",
            message=f"Bukan citra CT (modalitas terdeteksi: {modality}), ditolak.",
            details={"modality": modality},
        )

    # 2. Cek jumlah irisan & ketebalan irisan
    if num_slices < MIN_SLICES:
        return GatekeeperResult(
            accepted=False,
            code="TOO_FEW_SLICES",
            message=(
                f"Jumlah irisan terlalu sedikit ({num_slices} irisan < minimal {MIN_SLICES}), ditolak."
            ),
            details={"num_slices": num_slices},
        )

    slice_thickness_tag = meta.get("SliceThickness")
    effective_thickness = max(
        float(sz),
        float(slice_thickness_tag) if slice_thickness_tag is not None else 0.0,
    )
    if effective_thickness > MAX_SLICE_THICKNESS_MM:
        return GatekeeperResult(
            accepted=False,
            code="SLICE_TOO_THICK",
            message=(
                f"Irisan terlalu tebal ({effective_thickness:.1f} mm > batas "
                f"{MAX_SLICE_THICKNESS_MM:.1f} mm), ditolak."
            ),
            details={"slice_thickness_mm": round(effective_thickness, 2)},
        )

    # 3. Cek tag anatomi DICOM (BodyPartExamined / deskripsi studi)
    tag_blob = " ".join(
        str(meta.get(k) or "")
        for k in ("BodyPartExamined", "StudyDescription", "SeriesDescription", "ProtocolName")
    ).strip()
    if tag_blob:
        non_head_kw = _extract_matched_keyword(tag_blob, NON_HEAD_KEYWORDS)
        head_kw = _extract_matched_keyword(tag_blob, HEAD_KEYWORDS)
        if non_head_kw and not head_kw:
            return GatekeeperResult(
                accepted=False,
                code="NOT_HEAD_CT",
                message="Bukan CT kepala, ditolak.",
                details={
                    "reason": "Tag DICOM menunjukkan area di luar kepala",
                    "matched_keyword": non_head_kw,
                    "body_part": meta.get("BodyPartExamined", ""),
                },
            )

    # 4. Cek profil intensitas HU (menolak MRI / non-CT yang lolos tanpa tag)
    p01, p50, p99 = np.percentile(hu, [1.0, 50.0, 99.5])
    if p99 < 180.0 or p01 > -150.0:
        return GatekeeperResult(
            accepted=False,
            code="NOT_CT_INTENSITY",
            message="Bukan CT kepala, ditolak.",
            details={
                "reason": "Rentang nilai piksel tidak sesuai Hounsfield Unit CT kepala",
                "p01": round(float(p01), 1),
                "p50": round(float(p50), 1),
                "p99": round(float(p99), 1),
            },
        )

    # 5. Cek anatomi berbasis HU pada irisan tengah (bekerja meski tag DICOM dihapus)
    z_start = max(0, num_slices // 4)
    z_end = min(num_slices, max(z_start + 1, (3 * num_slices) // 4))

    widths_mm: list[float] = []
    heights_mm: list[float] = []
    bone_ratios: list[float] = []
    air_ratios: list[float] = []
    brain_ratios: list[float] = []

    for z in range(z_start, z_end):
        sl = hu[z]
        body = sl > -300.0
        if body.sum() < 40:
            continue

        labeled, n_comp = ndimage.label(body)
        if n_comp > 1:
            sizes = ndimage.sum(body, labeled, range(1, n_comp + 1))
            largest = int(np.argmax(sizes)) + 1
            body = labeled == largest

        ys, xs = np.where(body)
        w_mm = float(xs.max() - xs.min() + 1) * sx
        h_mm = float(ys.max() - ys.min() + 1) * sy
        widths_mm.append(w_mm)
        heights_mm.append(h_mm)

        filled = ndimage.binary_fill_holes(body)
        filled_area = max(int(filled.sum()), 1)

        bone_mask = (sl > 320.0) & filled
        internal_air = (sl < -450.0) & filled
        brain_parenchyma = (sl >= 10.0) & (sl <= 85.0) & filled

        bone_ratios.append(float(bone_mask.sum()) / filled_area)
        air_ratios.append(float(internal_air.sum()) / filled_area)
        brain_ratios.append(float(brain_parenchyma.sum()) / filled_area)

    if not widths_mm:
        return GatekeeperResult(
            accepted=False,
            code="EMPTY_VOLUME",
            message="Bukan CT kepala (tidak ada objek anatomi terdeteksi), ditolak.",
        )

    med_w = float(np.median(widths_mm))
    med_h = float(np.median(heights_mm))
    med_bone = float(np.median(bone_ratios))
    med_air = float(np.median(air_ratios))
    med_brain = float(np.median(brain_ratios))

    # Abdomen/Toraks umumnya jauh lebih lebar atau memiliki rongga paru/gas usus luas
    if med_w > MAX_HEAD_WIDTH_MM or med_h > MAX_HEAD_HEIGHT_MM or med_w < MIN_HEAD_WIDTH_MM:
        return GatekeeperResult(
            accepted=False,
            code="NOT_HEAD_CT",
            message="Bukan CT kepala, ditolak.",
            details={
                "reason": "Dimensi anatomi tubuh tidak sesuai proporsi kepala",
                "median_width_mm": round(med_w, 1),
                "median_height_mm": round(med_h, 1),
            },
        )

    if med_air > 0.14:
        return GatekeeperResult(
            accepted=False,
            code="NOT_HEAD_CT",
            message="Bukan CT kepala, ditolak.",
            details={
                "reason": "Fraksi rongga udara internal terlalu tinggi (menyerupai toraks/abdomen)",
                "median_air_fraction": round(med_air, 3),
            },
        )

    if med_bone < 0.025 or med_brain < 0.15:
        return GatekeeperResult(
            accepted=False,
            code="NOT_HEAD_CT",
            message="Bukan CT kepala, ditolak.",
            details={
                "reason": "Struktur cincin tulang tengkorak & parenkim otak tidak terdeteksi memadai",
                "median_bone_fraction": round(med_bone, 3),
                "median_brain_fraction": round(med_brain, 3),
            },
        )

    return GatekeeperResult(
        accepted=True,
        code="OK",
        message="CT kepala non-kontras terverifikasi.",
        details={
            "num_slices": num_slices,
            "slice_thickness_mm": round(effective_thickness, 2),
            "median_width_mm": round(med_w, 1),
            "median_height_mm": round(med_h, 1),
            "median_bone_fraction": round(med_bone, 3),
        },
    )
