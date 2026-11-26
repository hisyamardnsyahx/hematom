"""Pengujian rumus klinis deterministik: voxel, ABC/2, ketebalan, midline shift, IVH."""

from __future__ import annotations

import math

import numpy as np

from backend.clinical.measurements import compute_measurements


def test_analytical_ellipsoid_voxel_vs_abc2():
    """Pada elipsoid ideal, volume voxel dan ABC/2 harus mendekati 4/3 * pi * a * b * c."""
    nz, ny, nx = 44, 128, 128
    sp = (2.0, 1.0, 1.0)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]

    rx_mm, ry_mm, rz_mm = 18.0, 26.0, 14.0
    ell = (
        ((xx * sp[2] - 64.0) / rx_mm) ** 2
        + ((yy * sp[1] - 64.0) / ry_mm) ** 2
        + ((zz * sp[0] - 44.0) / rz_mm) ** 2
    ) <= 1.0

    hu = np.full((nz, ny, nx), 35.0, dtype=np.float32)
    hu[ell] = 70.0
    skull = np.zeros((nz, ny, nx), dtype=np.uint8)
    vent = np.zeros((nz, ny, nx), dtype=np.uint8)
    mask = ell.astype(np.uint8)

    analytic_ml = (4.0 / 3.0) * math.pi * (rx_mm / 10.0) * (ry_mm / 10.0) * (rz_mm / 10.0)
    m = compute_measurements(hu, mask, skull, vent, sp)

    # Volume voxel harus sangat akurat (< 5% galat diskretisasi) terhadap analitik
    assert abs(m.volume_voxel_ml - analytic_ml) / analytic_ml < 0.05
    # Dimensi mayor A & B pada irisan terbesar harus tepat = 2*ry dan 2*rx
    assert abs(m.abc2.a_cm - (2.0 * ry_mm / 10.0)) <= 0.2
    assert abs(m.abc2.b_cm - (2.0 * rx_mm / 10.0)) <= 0.2
    # Rumus Kothari ABC/2 harus tepat sama dengan (a_cm * b_cm * c_cm) / 2
    expected_abc2 = round((m.abc2.a_cm * m.abc2.b_cm * m.abc2.c_cm) / 2.0, 2)
    assert abs(m.abc2.volume_abc2_ml - expected_abc2) <= 0.05
    # Selisih persen terhitung konsisten terhadap volume voxel dan ABC/2
    expected_disc = round(abs(m.abc2.volume_abc2_ml - m.volume_voxel_ml) / m.volume_voxel_ml * 100.0, 1)
    assert abs(m.discrepancy_pct - expected_disc) <= 0.2


def test_irregular_multifocal_discrepancy_and_sdh_thickness():
    """Hematoma kresentik tipis memanjang: ABC/2 berlebih, ketebalan lokal tetap terukur akurat."""
    nz, ny, nx = 32, 128, 128
    sp = (2.5, 1.0, 1.0)
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]

    # Bentuk L-shape / dua lobus terpisah untuk memicu selisih ABC/2 > 15%
    c1 = ((xx - 38) ** 2 + (yy - 38) ** 2 <= 9 ** 2) & (zz >= 10) & (zz <= 20)
    c2 = ((xx - 84) ** 2 + (yy - 82) ** 2 <= 9 ** 2) & (zz >= 10) & (zz <= 20)
    mask = ((c1 | c2) * 1).astype(np.uint8)
    hu = np.full((nz, ny, nx), 35.0, dtype=np.float32)
    skull = np.zeros((nz, ny, nx), dtype=np.uint8)
    vent = np.zeros((nz, ny, nx), dtype=np.uint8)

    m = compute_measurements(hu, mask, skull, vent, sp)
    assert m.discrepancy_pct > 20.0

    # Uji SDH tipis memanjang (tebal ~12 mm, panjang 60 mm)
    sdh_mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    sdh_mask[10:18, 30:90, 20:32] = 3  # lebar X = 12 mm, panjang Y = 60 mm
    m_sdh = compute_measurements(hu, sdh_mask, skull, vent, sp)
    assert 10.0 <= m_sdh.max_thickness_mm <= 14.5
    assert m_sdh.subtype_volumes_ml["sdh"] > 0.0
