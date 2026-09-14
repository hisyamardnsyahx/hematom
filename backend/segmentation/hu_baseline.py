"""Segmentasi berbasis fisika CT Hounsfield Unit + klasifikasi subtipe + peta ragu tepi."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def build_intracranial_mask(skull_zyx: np.ndarray, spacing_zyx: tuple[float, float, float]) -> np.ndarray:
    """Ekstrak ruang intrakranial di dalam tengkorak menggunakan fill-holes adaptif skala fisik."""
    _, sy, sx = spacing_zyx
    close_iters = max(2, min(8, int(round(2.5 / max(min(sy, sx), 0.3)))))
    intra = np.zeros_like(skull_zyx, dtype=bool)
    for z in range(skull_zyx.shape[0]):
        bone = skull_zyx[z] > 0
        if bone.sum() < 15:
            continue
        closed = ndimage.binary_closing(bone, iterations=close_iters)
        filled = ndimage.binary_fill_holes(closed)
        inside = filled & (~bone)
        intra[z] = inside

    # Erosi 2.5 mm dari tabula interna untuk mengurangi artefak partial-volume tulang
    if intra.any():
        dist = ndimage.distance_transform_edt(intra, sampling=spacing_zyx)
        intra = dist >= min(2.5, max(sy, sx) * 1.1)
    return intra


def build_boundary_uncertainty(
    hu_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    intracranial_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Buat peta ketidakpastian ('peta ragu', 0..255) di zona transisi tepi gumpalan darah."""
    binary = mask_zyx > 0
    if not binary.any():
        return np.zeros(mask_zyx.shape, dtype=np.uint8)

    # Zona halo sekitar margin gumpalan (4 mm keluar, 1.5 mm ke dalam)
    dist_out = ndimage.distance_transform_edt(~binary, sampling=spacing_zyx)
    dist_in = ndimage.distance_transform_edt(binary, sampling=spacing_zyx)

    rim_band = ((dist_out > 0.0) & (dist_out <= 4.2)) | ((dist_in > 0.0) & (dist_in <= 1.8))
    if intracranial_zyx.any():
        rim_band = rim_band & intracranial_zyx

    # Nilai HU di zona abu-abu antara parenkim otak (~35 HU) dan darah akut (~65+ HU)
    ambiguous_hu = (hu_zyx >= 37.0) & (hu_zyx <= 56.0)
    thin_outer_rim = (dist_out > 0.0) & (dist_out <= 2.2)

    uncertain = rim_band & (ambiguous_hu | thin_outer_rim)
    # Bersihkan bintik tunggal terisolasi
    uncertain = ndimage.binary_opening(uncertain, iterations=1)
    if not uncertain.any() and thin_outer_rim.any():
        uncertain = thin_outer_rim & (intracranial_zyx if intracranial_zyx.any() else True)

    out = np.zeros(mask_zyx.shape, dtype=np.uint8)
    # Beri bobot intensitas lebih kuat bila HU sangat ambigu di sekitar 45-50 HU
    confidence_gap = 1.0 - np.clip(np.abs(hu_zyx - 46.5) / 14.0, 0.0, 1.0)
    scores = (120.0 + 135.0 * confidence_gap).astype(np.uint8)
    out[uncertain] = scores[uncertain]
    return out


def segment_hu_baseline(
    hu_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    ventricle_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Deteksi perdarahan akut berbasis CT HU (52-95 HU) saat bobot ONNX belum tersedia."""
    sz, sy, sx = spacing_zyx
    voxel_vol_ml = (sz * sy * sx) / 1000.0

    intra = build_intracranial_mask(skull_zyx, spacing_zyx)
    if not intra.any():
        # Fallback bila tengkorak sangat tipis pada volume sintetis tertentu
        intra = (hu_zyx > -20.0) & (hu_zyx < 250.0)

    # Darah akut non-kontras berada di kisaran 50..95 HU
    candidates = intra & (hu_zyx >= 50.0) & (hu_zyx <= 95.0)
    # Tutup lubang mikro dalam gumpalan, lalu buka untuk buang noise 1 piksel
    candidates = ndimage.binary_closing(candidates, iterations=1)
    candidates = ndimage.binary_opening(candidates, iterations=1)

    mask_out = np.zeros(hu_zyx.shape, dtype=np.uint8)
    if not candidates.any():
        return mask_out, np.zeros(hu_zyx.shape, dtype=np.uint8)

    # Jarak terhadap ventrikel dan permukaan dalam tengkorak untuk klasifikasi subtipe
    vent_dilated = (
        ndimage.binary_dilation(ventricle_zyx > 0, iterations=1)
        if ventricle_zyx.any()
        else np.zeros_like(candidates)
    )
    dist_to_skull = (
        ndimage.distance_transform_edt(~(skull_zyx > 0), sampling=spacing_zyx)
        if skull_zyx.any()
        else np.full(hu_zyx.shape, 50.0, dtype=np.float32)
    )

    labeled, n_comp = ndimage.label(candidates)
    min_voxels = max(8, int(round(0.25 / max(voxel_vol_ml, 1e-5))))

    for comp_id in range(1, n_comp + 1):
        comp = labeled == comp_id
        v_count = int(comp.sum())
        if v_count < min_voxels:
            continue

        # Cek ekstensi atau lokasi intraventrikel (IVH)
        ivh_part = comp & vent_dilated
        non_ivh_part = comp & (~vent_dilated)

        if ivh_part.any():
            mask_out[ivh_part] = 4  # IVH

        if not non_ivh_part.any():
            continue

        # Cek apakah menempel di dinding dalam tengkorak (EDH vs SDH vs IPH)
        min_skull_dist = float(dist_to_skull[non_ivh_part].min())
        touching_ratio = float((dist_to_skull[non_ivh_part] <= 6.0).sum()) / float(non_ivh_part.sum())

        if min_skull_dist <= 4.5 and touching_ratio >= 0.45:
            # Cek rasio ketebalan terhadap panjang untuk membedakan bikonveks (EDH) vs kresentik (SDH)
            max_edt = float(ndimage.distance_transform_edt(non_ivh_part, sampling=spacing_zyx).max())
            zs, ys, xs = np.where(non_ivh_part)
            span_mm = max(
                float(ys.max() - ys.min() + 1) * sy,
                float(xs.max() - xs.min() + 1) * sx,
                1.0,
            )
            thickness_ratio = (2.0 * max_edt) / span_mm
            mask_out[non_ivh_part] = 2 if thickness_ratio >= 0.34 else 3
        else:
            mask_out[non_ivh_part] = 1  # IPH

    uncertainty = build_boundary_uncertainty(hu_zyx, mask_out, intra, spacing_zyx)
    return mask_out, uncertainty
