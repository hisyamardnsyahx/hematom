"""Pembuat laporan rujukan PDF Bahasa Indonesia menggunakan ReportLab (< 0,5 detik)."""

from __future__ import annotations

import base64
import gzip
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.config import CLINICAL_DISCLAIMER, LABEL_COLORS_RGBA


def _load_volume_pack_arrays(volume_pack_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with gzip.open(volume_pack_path, "rb") as f:
        raw = f.read()
    hdr_len = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    nz, ny, nx = meta["shape"]
    n_vox = nz * ny * nx
    offset = 4 + hdr_len
    hu = np.frombuffer(raw, dtype="<i2", count=n_vox, offset=offset).reshape((nz, ny, nx))
    offset += n_vox * 2
    mask = np.frombuffer(raw, dtype=np.uint8, count=n_vox, offset=offset).reshape((nz, ny, nx))
    offset += n_vox
    unc = np.frombuffer(raw, dtype=np.uint8, count=n_vox, offset=offset).reshape((nz, ny, nx))
    return hu, mask, unc


def _render_slice_png_bytes(
    hu_2d: np.ndarray,
    mask_2d: np.ndarray,
    unc_2d: np.ndarray,
    *,
    a_line: list[list[float]] | None = None,
    b_line: list[list[float]] | None = None,
) -> bytes:
    # Brain window WL=40, WW=80
    gray = np.clip((hu_2d.astype(np.float32) - 0.0) / 80.0, 0.0, 1.0)
    rgb = np.stack([gray * 255, gray * 255, gray * 255], axis=-1).astype(np.float32)

    # Kabut kuning tepi ragu
    u = unc_2d > 0
    if u.any():
        rgb[u] = rgb[u] * 0.45 + np.array([250.0, 204.0, 21.0]) * 0.55

    # Overlay 4 kelas perdarahan
    for lid, (r, g, b, _) in LABEL_COLORS_RGBA.items():
        m = mask_2d == lid
        if m.any():
            rgb[m] = rgb[m] * 0.35 + np.array([r, g, b], dtype=np.float32) * 0.65

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((220, 220), Image.Resampling.BILINEAR)
    if a_line and len(a_line) == 2 and b_line and len(b_line) == 2:
        draw = ImageDraw.Draw(img)
        sx = 220.0 / max(hu_2d.shape[1], 1)
        sy = 220.0 / max(hu_2d.shape[0], 1)
        draw.line([(a_line[0][0] * sx, a_line[0][1] * sy), (a_line[1][0] * sx, a_line[1][1] * sy)], fill=(56, 189, 248), width=2)
        draw.line([(b_line[0][0] * sx, b_line[0][1] * sy), (b_line[1][0] * sx, b_line[1][1] * sy)], fill=(250, 204, 21), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_referral_pdf(
    analysis: dict[str, Any],
    volume_pack_path: Path,
    out_pdf_path: Path,
    *,
    snapshot_3d_base64: str | None = None,
) -> Path:
    """Bangun laporan PDF rujukan RSUD dengan tabel metrik, checklist, narasi & 3 irisan MPR."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("HemTitle", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#0f172a"), spaceAfter=2)
    sub_st = ParagraphStyle("HemSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=6)
    sec_st = ParagraphStyle("HemSec", parent=styles["Heading2"], fontSize=10.5, textColor=colors.HexColor("#0f172a"), spaceBefore=7, spaceAfter=3)
    body_st = ParagraphStyle("HemBody", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=colors.HexColor("#1e293b"))
    warn_st = ParagraphStyle("HemWarn", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#991b1b"))

    meas = analysis.get("measurements", {})
    abc2 = meas.get("abc2", {})
    mls = meas.get("midline_shift", {})
    subtypes = meas.get("subtype_volumes_ml", {})
    clin = analysis.get("clinical", {})
    ich = clin.get("ich_score", {})
    guidelines = clin.get("guidelines", [])
    nar = clin.get("narrative", {})

    story = []
    story.append(Paragraph("HEMATOM — PAKET RUJUKAN PERDARAHAN OTAK 3D (RSUD KABUPATEN)", title_st))
    story.append(
        Paragraph(
            f"ID Scan: <b>{analysis.get('scan_id')}</b> · Berkas: {analysis.get('filename')} · "
            f"Waktu: {analysis.get('timestamp')} · Pasien: <b>{clin.get('patient_ref', 'Pasien IGD')}</b>",
            sub_st,
        )
    )

    # Kotak Penafian Wajib
    warn_tbl = Table([[Paragraph(f"<b>PERINGATAN KLINIS:</b> {CLINICAL_DISCLAIMER}", warn_st)]], colWidths=[182 * mm])
    warn_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#dc2626")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(warn_tbl)
    story.append(Spacer(1, 5))

    # Ringkasan Klinis & Keputusan Dokter
    story.append(Paragraph("1. Ringkasan Skor Klinis & Keputusan Dokter", sec_st))
    clin_rows = [
        ["Parameter", "Nilai", "Parameter", "Nilai"],
        [
            "Umur Pasien",
            f"{ich.get('age', '-')} tahun",
            "ICH Score (Hemphill)",
            f"{ich.get('total_score', '-')} / 6 (Mortalitas 30h: {ich.get('mortality_30d_pct', '-')}%)",
        ],
        [
            "GCS Saat Masuk",
            f"{ich.get('gcs', '-')}",
            "Lokasi Kompartemen",
            "Infratentorial" if ich.get("is_infratentorial") else "Supratentorial",
        ],
        [
            "Keputusan Dokter",
            clin.get("decision", "Belum dipilih"),
            "Mode Segmentasi",
            analysis.get("segmentation_mode", "-"),
        ],
    ]
    clin_tbl = Table(clin_rows, colWidths=[36 * mm, 55 * mm, 38 * mm, 53 * mm])
    clin_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(clin_tbl)

    # Pengukuran Terkunci
    story.append(Paragraph("2. Pengukuran Kuantitatif Terkunci (Voxel vs ABC/2)", sec_st))
    meas_rows = [
        ["Metrik", "Nilai Terukur", "Rincian", "Keterangan"],
        [
            "Volume Voxel 3D",
            f"{meas.get('volume_voxel_ml', 0):.1f} mL",
            f"IPH {subtypes.get('iph', 0):.1f} · EDH {subtypes.get('edh', 0):.1f} · SDH {subtypes.get('sdh', 0):.1f} · IVH {subtypes.get('ivh', 0):.1f}",
            "Hitung langsung per voxel mask 3D",
        ],
        [
            "Volume Rumus ABC/2",
            f"{abc2.get('volume_abc2_ml', 0):.1f} mL",
            f"A={abc2.get('a_cm', 0):.1f} × B={abc2.get('b_cm', 0):.1f} × C={abc2.get('c_cm', 0):.1f} cm",
            f"Selisih terhadap voxel: {meas.get('discrepancy_pct', 0):.1f}%",
        ],
        [
            "Efek Massa & Ventrikel",
            f"MLS {mls.get('shift_mm', 0):.1f} mm ({mls.get('direction', '-')})",
            f"Tebal maks: {meas.get('max_thickness_mm', 0):.1f} mm",
            f"IVH: {'Positif' if meas.get('has_ivh') else 'Negatif'}",
        ],
    ]
    meas_tbl = Table(meas_rows, colWidths=[36 * mm, 36 * mm, 64 * mm, 46 * mm])
    meas_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meas_tbl)

    # Checklist Indikasi
    story.append(Paragraph("3. Checklist Indikasi Bedah (AHA/ASA 2022 & Brain Trauma Foundation)", sec_st))
    g_rows = [["Kriteria", "Status", "Terukur", "Sumber Pedoman"]]
    for item in guidelines:
        st_lbl = {"triggered": "MENYALA", "warning": "PERHATIAN", "not_triggered": "Tidak"}.get(
            item.get("status", "not_triggered"), "-"
        )
        g_rows.append(
            [
                Paragraph(item.get("title", ""), body_st),
                st_lbl,
                Paragraph(item.get("measured_text", ""), body_st),
                Paragraph(item.get("source", ""), body_st),
            ]
        )
    g_tbl = Table(g_rows, colWidths=[64 * mm, 22 * mm, 48 * mm, 48 * mm])
    g_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]
    for r_idx, item in enumerate(guidelines, start=1):
        if item.get("status") == "triggered":
            g_style.append(("BACKGROUND", (1, r_idx), (1, r_idx), colors.HexColor("#fee2e2")))
            g_style.append(("TEXTCOLOR", (1, r_idx), (1, r_idx), colors.HexColor("#991b1b")))
            g_style.append(("FONTNAME", (1, r_idx), (1, r_idx), "Helvetica-Bold"))
        elif item.get("status") == "warning":
            g_style.append(("BACKGROUND", (1, r_idx), (1, r_idx), colors.HexColor("#fef3c7")))
            g_style.append(("TEXTCOLOR", (1, r_idx), (1, r_idx), colors.HexColor("#92400e")))
    g_tbl.setStyle(TableStyle(g_style))
    story.append(g_tbl)

    # Narasi SBAR Terverifikasi
    ver = nar.get("verification", {})
    story.append(
        Paragraph(
            f"4. Narasi Rujukan SBAR "
            f"(Terverifikasi: {ver.get('checked_count', 0)} angka cocok 100%, "
            f"percobaan ke-{nar.get('attempts_count', 1)})",
            sec_st,
        )
    )
    nar_html = (nar.get("final_text") or "").replace("\n", "<br/>")
    nar_tbl = Table([[Paragraph(nar_html, body_st)]], colWidths=[182 * mm])
    nar_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f0fdf4")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#16a34a")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(nar_tbl)

    # Panel Citra 2D MPR + 3D Snapshot
    if volume_pack_path.exists():
        story.append(Paragraph("5. Tinjauan Irisan CT Tersinkron & Rekonstruksi 3D", sec_st))
        hu, mask, unc = _load_volume_pack_arrays(volume_pack_path)
        z_idx = int(np.clip(abc2.get("z_max_index", hu.shape[0] // 2), 0, hu.shape[0] - 1))
        y_idx = hu.shape[1] // 2
        x_idx = hu.shape[2] // 2
        if (mask > 0).any():
            _, ys, xs = np.where(mask > 0)
            y_idx = int(np.median(ys))
            x_idx = int(np.median(xs))

        ax_png = _render_slice_png_bytes(hu[z_idx], mask[z_idx], unc[z_idx], a_line=abc2.get("a_line"), b_line=abc2.get("b_line"))
        cor_png = _render_slice_png_bytes(hu[::-1, y_idx, :], mask[::-1, y_idx, :], unc[::-1, y_idx, :])
        sag_png = _render_slice_png_bytes(hu[::-1, :, x_idx], mask[::-1, :, x_idx], unc[::-1, :, x_idx])

        img_cells = [
            RLImage(io.BytesIO(ax_png), width=42 * mm, height=42 * mm),
            RLImage(io.BytesIO(cor_png), width=42 * mm, height=42 * mm),
            RLImage(io.BytesIO(sag_png), width=42 * mm, height=42 * mm),
        ]
        captions = ["Axial (garis A/B)", "Coronal", "Sagittal"]

        if snapshot_3d_base64 and "," in snapshot_3d_base64:
            snapshot_3d_base64 = snapshot_3d_base64.split(",", 1)[1]
        if snapshot_3d_base64:
            try:
                snap_bytes = base64.b64decode(snapshot_3d_base64)
                img_cells.append(RLImage(io.BytesIO(snap_bytes), width=46 * mm, height=42 * mm))
                captions.append("Model 3D Tengkorak")
            except Exception:
                pass

        col_w = [182 * mm / len(img_cells)] * len(img_cells)
        img_tbl = Table([img_cells, captions], colWidths=col_w)
        img_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTSIZE", (0, 1), (-1, 1), 7.5),
                    ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                ]
            )
        )
        story.append(img_tbl)

    doc.build(story)
    return out_pdf_path
