"""Perhitungan kuantitatif deterministik: volume voxel, ABC/2, midline shift, dan lokasi."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel
from scipy import ndimage
from scipy.spatial import ConvexHull

from backend.config import LABEL_KEYS


class Abc2Measurement(BaseModel):
    """Hasil pengukuran elipsoid Kothari ABC/2 beserta koordinat garis ukur 2D."""

    a_cm: float
    b_cm: float
    c_cm: float
    volume_abc2_ml: float
    z_max_index: int
    effective_slices: float
    a_line: list[list[float]] = []  # [[x1, y1], [x2, y2]] dalam koordinat piksel irisan z_max
    b_line: list[list[float]] = []  # [[x1, y1], [x2, y2]] dalam koordinat piksel irisan z_max


class MidlineShiftMeasurement(BaseModel):
    """Hasil pengukuran pergeseran garis tengah (midline shift)."""

    shift_mm: float
    direction: Literal["kiri", "kanan", "simetris"]
    z_index: int
    ideal_x: float
    shifted_x: float
    y_min: float
    y_max: float


class ClinicalMeasurements(BaseModel):
    """Seluruh metrik CT perdarahan otak yang terkunci dan deterministik."""

    volume_voxel_ml: float
    subtype_volumes_ml: dict[str, float]
    abc2: Abc2Measurement
    discrepancy_pct: float
    max_thickness_mm: float
    midline_shift: MidlineShiftMeasurement
    has_ivh: bool
    location_compartment: Literal["supratentorial", "infratentorial"]
    dominant_subtype: str


def _compute_abc2(
    clot_mask_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> Abc2Measurement:
    """Hitung ABC/2 dengan aturan irisan efektif Kothari (1996)."""
    sz, sy, sx = spacing_zyx
    areas = clot_mask_zyx.reshape(clot_mask_zyx.shape[0], -1).sum(axis=1)
    max_area = int(areas.max()) if areas.size > 0 else 0

    if max_area == 0:
        return Abc2Measurement(
            a_cm=0.0,
            b_cm=0.0,
            c_cm=0.0,
            volume_abc2_ml=0.0,
            z_max_index=int(clot_mask_zyx.shape[0] // 2),
            effective_slices=0.0,
        )

    z_max = int(np.argmax(areas))
    slice_2d = clot_mask_zyx[z_max] > 0
    ys, xs = np.where(slice_2d)

    # Titik fisik dalam mm pada bidang (Y, X)
    pts_mm = np.column_stack([xs * sx, ys * sy]).astype(np.float64)

    if len(pts_mm) >= 3:
        try:
            hull = ConvexHull(pts_mm)
            hull_pts = pts_mm[hull.vertices]
        except Exception:
            hull_pts = pts_mm
    else:
        hull_pts = pts_mm

    if len(hull_pts) >= 2:
        diff = hull_pts[:, None, :] - hull_pts[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        i_max, j_max = np.unravel_index(int(np.argmax(dist_sq)), dist_sq.shape)
        p1_mm = hull_pts[i_max]
        p2_mm = hull_pts[j_max]
        a_mm = float(np.sqrt(dist_sq[i_max, j_max]))
    else:
        p1_mm = pts_mm[0]
        p2_mm = pts_mm[0]
        a_mm = float(max(sx, sy))

    if a_mm < 1e-6:
        a_mm = float(max(sx, sy))
        u_a = np.array([1.0, 0.0], dtype=np.float64)
    else:
        u_a = (p2_mm - p1_mm) / a_mm

    u_perp = np.array([-u_a[1], u_a[0]], dtype=np.float64)
    proj = pts_mm @ u_perp
    proj_min = float(proj.min())
    proj_max = float(proj.max())
    b_mm = max(proj_max - proj_min, float(min(sx, sy)))

    # Garis B melewati titik tengah A untuk visualisasi kaliper yang bersih
    mid_mm = (p1_mm + p2_mm) / 2.0
    mid_proj = float(mid_mm @ u_perp)
    b1_mm = mid_mm + (proj_min - mid_proj) * u_perp
    b2_mm = mid_mm + (proj_max - mid_proj) * u_perp

    # Pembobotan irisan C menurut Kothari: >=75% luas maks = 1.0; 25-75% = 0.5; <25% = 0
    effective_slices = 0.0
    for area in areas:
        if area <= 0:
            continue
        ratio = float(area) / float(max_area)
        if ratio >= 0.75:
            effective_slices += 1.0
        elif ratio >= 0.25:
            effective_slices += 0.5
    if effective_slices == 0.0:
        effective_slices = 1.0

    a_cm = a_mm / 10.0
    b_cm = b_mm / 10.0
    c_cm = (effective_slices * sz) / 10.0
    vol_abc2 = (a_cm * b_cm * c_cm) / 2.0

    return Abc2Measurement(
        a_cm=round(a_cm, 2),
        b_cm=round(b_cm, 2),
        c_cm=round(c_cm, 2),
        volume_abc2_ml=round(vol_abc2, 2),
        z_max_index=z_max,
        effective_slices=round(effective_slices, 1),
        a_line=[
            [round(float(p1_mm[0] / sx), 1), round(float(p1_mm[1] / sy), 1)],
            [round(float(p2_mm[0] / sx), 1), round(float(p2_mm[1] / sy), 1)],
        ],
        b_line=[
            [round(float(b1_mm[0] / sx), 1), round(float(b1_mm[1] / sy), 1)],
            [round(float(b2_mm[0] / sx), 1), round(float(b2_mm[1] / sy), 1)],
        ],
    )


def _compute_max_thickness_mm(
    mask_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> float:
    """Hitung ketebalan aksial maksimum hematoma menggunakan distance transform (mm)."""
    _, sy, sx = spacing_zyx
    # Prioritaskan gumpalan non-IVH bila ada; bila hanya IVH gunakan seluruh mask
    non_ivh = (mask_zyx > 0) & (mask_zyx != 4)
    target = non_ivh if non_ivh.any() else (mask_zyx > 0)
    if not target.any():
        return 0.0

    max_radius_mm = 0.0
    for z in range(target.shape[0]):
        sl = target[z]
        if not sl.any():
            continue
        edt = ndimage.distance_transform_edt(sl, sampling=(sy, sx))
        val = float(edt.max())
        if val > max_radius_mm:
            max_radius_mm = val

    return round(2.0 * max_radius_mm, 1)


def _compute_midline_shift(
    hu_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    ventricle_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    z_fallback: int,
) -> MidlineShiftMeasurement:
    """Estimasi pergeseran garis tengah (mm) berdasarkan asimetri ventrikel terhadap sumbu tengkorak."""
    _, _, sx = spacing_zyx
    num_z, height, width = hu_zyx.shape

    vent_areas = ventricle_zyx.reshape(num_z, -1).sum(axis=1)
    if vent_areas.max() >= 15:
        z_ref = int(np.argmax(vent_areas))
    else:
        z_ref = int(np.clip(z_fallback, 0, num_z - 1))

    skull_slice = skull_zyx[z_ref] > 0
    if skull_slice.sum() >= 20:
        s_ys, s_xs = np.where(skull_slice)
        ideal_x = float(s_xs.min() + s_xs.max()) / 2.0
        y_min = float(s_ys.min())
        y_max = float(s_ys.max())
    else:
        ideal_x = float(width) / 2.0
        y_min = float(height * 0.15)
        y_max = float(height * 0.85)

    vent_slice = ventricle_zyx[z_ref] > 0
    clot_slice = mask_zyx[z_ref] > 0
    shifted_x = ideal_x

    if vent_slice.sum() >= 10:
        v_ys, v_xs = np.where(vent_slice)
        vent_cx = float(v_xs.mean())
        # Jika kedua ventrikel masih tampak namun tergeser asimetris, ambil pusat massa ventrikel.
        # Bila salah satu ventrikel kolaps tertekan clot, batas medial lebih representatif daripada sisi terluar.
        if clot_slice.any():
            _, c_xs = np.where(clot_slice)
            clot_cx = float(c_xs.mean())
            # Jarak pergeseran septum berada antara ideal_x dan pusat massa ventrikel tersisa
            raw_shift_px = vent_cx - ideal_x
            # Tekan pergeseran menjauhi clot jika ventrikel kontralateral tersisa jauh dari garis tengah
            if (clot_cx < ideal_x and raw_shift_px > 0) or (clot_cx > ideal_x and raw_shift_px < 0):
                # Gunakan faktor kalibrasi 0.55 agar tetap realistis bila satu sisi ventrikel kolaps
                shifted_x = ideal_x + raw_shift_px * 0.55
            else:
                shifted_x = ideal_x + raw_shift_px * 0.35
        else:
            shifted_x = vent_cx

    delta_px = shifted_x - ideal_x
    shift_mm = round(abs(delta_px) * sx, 1)

    if shift_mm < 1.0:
        direction: Literal["kiri", "kanan", "simetris"] = "simetris"
    elif delta_px > 0:
        # Orientasi radiologi: sisi kanan gambar (X besar) = kiri pasien
        direction = "kiri"
    else:
        direction = "kanan"

    return MidlineShiftMeasurement(
        shift_mm=shift_mm,
        direction=direction,
        z_index=z_ref,
        ideal_x=round(ideal_x, 1),
        shifted_x=round(shifted_x, 1),
        y_min=round(y_min, 1),
        y_max=round(y_max, 1),
    )


def compute_measurements(
    hu_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    ventricle_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> ClinicalMeasurements:
    """Hitung seluruh ukuran klinis secara deterministik dari mask dan volume HU."""
    sz, sy, sx = spacing_zyx
    voxel_vol_ml = (sz * sy * sx) / 1000.0

    subtype_volumes: dict[str, float] = {}
    for label_id, key in LABEL_KEYS.items():
        count = int((mask_zyx == label_id).sum())
        subtype_volumes[key] = round(count * voxel_vol_ml, 2)

    total_binary = mask_zyx > 0
    total_voxel_ml = round(int(total_binary.sum()) * voxel_vol_ml, 2)

    abc2 = _compute_abc2(total_binary, spacing_zyx)
    if total_voxel_ml > 0:
        discrepancy_pct = round(
            abs(abc2.volume_abc2_ml - total_voxel_ml) / total_voxel_ml * 100.0,
            1,
        )
    else:
        discrepancy_pct = 0.0

    max_thickness_mm = _compute_max_thickness_mm(mask_zyx, spacing_zyx)
    midline = _compute_midline_shift(
        hu_zyx=hu_zyx,
        mask_zyx=mask_zyx,
        skull_zyx=skull_zyx,
        ventricle_zyx=ventricle_zyx,
        spacing_zyx=spacing_zyx,
        z_fallback=abc2.z_max_index,
    )

    # Deteksi IVH dari kelas label 4 atau tumpang tindih dengan kavitas ventrikel
    ivh_vol = subtype_volumes.get("ivh", 0.0)
    overlap_voxels = int((total_binary & (ventricle_zyx > 0)).sum())
    has_ivh = ivh_vol >= 0.2 or (overlap_voxels * voxel_vol_ml) >= 0.3

    # Penentuan letak relatif terhadap tentorium (33% terbawah ruang intrakranial -> infratentorial)
    location: Literal["supratentorial", "infratentorial"] = "supratentorial"
    if total_binary.any():
        clot_zs = np.where(total_binary)[0]
        clot_z_mean = float(clot_zs.mean())
        if skull_zyx.any():
            skull_zs = np.where(skull_zyx > 0)[0]
            z_min, z_max = int(skull_zs.min()), int(skull_zs.max())
        else:
            z_min, z_max = 0, hu_zyx.shape[0] - 1
        rel_z = (clot_z_mean - z_min) / max(z_max - z_min, 1)
        if rel_z < 0.33:
            location = "infratentorial"

    non_zero_subtypes = {k: v for k, v in subtype_volumes.items() if v > 0}
    dominant = max(non_zero_subtypes, key=non_zero_subtypes.get) if non_zero_subtypes else "none"

    return ClinicalMeasurements(
        volume_voxel_ml=total_voxel_ml,
        subtype_volumes_ml=subtype_volumes,
        abc2=abc2,
        discrepancy_pct=discrepancy_pct,
        max_thickness_mm=max_thickness_mm,
        midline_shift=midline,
        has_ivh=has_ivh,
        location_compartment=location,
        dominant_subtype=dominant,
    )
