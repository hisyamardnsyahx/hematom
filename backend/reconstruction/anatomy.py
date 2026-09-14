"""Ekstraksi struktur anatomi CT kepala: tengkorak bersih, korteks otak nyata, dan ventrikel CSF."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _largest_connected_component(binary: np.ndarray) -> np.ndarray:
    if not binary.any():
        return binary
    labeled, n_comp = ndimage.label(binary)
    if n_comp <= 1:
        return binary
    sizes = ndimage.sum(binary, labeled, range(1, n_comp + 1))
    largest = int(np.argmax(sizes)) + 1
    return labeled == largest


def build_cranial_cavity(
    hu_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Isi rongga intrakranial tahan-celah (bekerja pada tulang utuh maupun defek/kraniotomi)."""
    _, sy, sx = spacing_zyx
    min_xy = max(min(sy, sx), 0.3)
    close_iters = max(2, min(8, int(round(2.5 / min_xy))))
    erode_px = max(2, min(18, int(round(7.0 / min_xy))))

    cavity = np.zeros_like(skull_zyx, dtype=bool)
    for z in range(skull_zyx.shape[0]):
        bone = skull_zyx[z] > 0
        if bone.sum() < 15:
            continue

        closed = ndimage.binary_closing(bone, iterations=close_iters)
        bone_cav = ndimage.binary_fill_holes(closed) & (~bone)

        # Fallback tahan-celah dari kontur jaringan lunak kepala bila tulang terbuka (mis. defek kraniotomi)
        if bone_cav.sum() < 2000:
            ys, xs = np.where(bone)
            y0, y1 = max(0, int(ys.min()) - 6), min(hu_zyx.shape[1], int(ys.max()) + 6)
            x0, x1 = max(0, int(xs.min()) - 6), min(hu_zyx.shape[2], int(xs.max()) + 6)
            roi = np.zeros_like(bone)
            roi[y0:y1, x0:x1] = True
            body_z = (hu_zyx[z] > -220.0) & roi
            filled = ndimage.binary_fill_holes(body_z)
            cavity[z] = ndimage.binary_erosion(filled, iterations=erode_px) & (~bone)
        else:
            cavity[z] = bone_cav

    return cavity


def extract_skull_mask(hu_zyx: np.ndarray, spacing_zyx: tuple[float, float, float]) -> np.ndarray:
    """Ekstrak tulang tengkorak (HU > 300) serta bersihkan artefak meja/penyangga CT."""
    _, sy, _ = spacing_zyx
    bone = hu_zyx > 300.0
    if not bone.any():
        return np.zeros(hu_zyx.shape, dtype=np.uint8)

    # 1. Buang artefak terpisah dari komponen tulang kepala terbesar
    bone = _largest_connected_component(bone)

    # 2. Potong meja scanner di belakang batas posterior parenkim otak
    cavity = build_cranial_cavity(hu_zyx, bone, spacing_zyx)
    brain_core = cavity & (hu_zyx >= 14.0) & (hu_zyx <= 95.0)
    if brain_core.any():
        brain_core = _largest_connected_component(brain_core)
        _, b_ys, _ = np.where(brain_core)
        posterior_pad_px = int(round(28.0 / max(sy, 0.2)))
        max_skull_y = int(b_ys.max()) + posterior_pad_px
        if max_skull_y < bone.shape[1]:
            bone[:, max_skull_y:, :] = False
            bone = _largest_connected_component(bone)

    return bone.astype(np.uint8)


def extract_brain_mask(
    hu_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Ekstrak permukaan korteks otak manusia (hemisfer, sulkus, serebelum) dari CT HU."""
    _, sy, sx = spacing_zyx
    cavity = build_cranial_cavity(hu_zyx, skull_zyx, spacing_zyx)
    if not cavity.any():
        return np.zeros(hu_zyx.shape, dtype=np.uint8)

    # Erosi tipis ~1.5 mm agar permukaan korteks terpisah rapi dari tabula interna
    erode_iters = max(1, min(4, int(round(1.5 / max(min(sy, sx), 0.3)))))
    for z in range(cavity.shape[0]):
        if cavity[z].any():
            cavity[z] = ndimage.binary_erosion(cavity[z], iterations=erode_iters)

    # Rentang HU parenkim otak + perdarahan (CSF sulkus < 16 HU membentuk lekukan korteks)
    brain = cavity & (hu_zyx >= 16.0) & (hu_zyx <= 105.0)
    if not brain.any():
        return np.zeros(hu_zyx.shape, dtype=np.uint8)

    brain = ndimage.binary_opening(brain, iterations=1)
    brain = ndimage.binary_closing(brain, iterations=1)
    brain = _largest_connected_component(brain)
    return brain.astype(np.uint8)


def extract_ventricle_mask(
    hu_zyx: np.ndarray,
    skull_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Ekstrak ruang ventrikel CSF sentral (-5 s.d. 20 HU) di dalam rongga intrakranial."""
    num_z, height, width = hu_zyx.shape
    vent = np.zeros(hu_zyx.shape, dtype=bool)

    z_low = int(num_z * 0.24)
    z_high = int(num_z * 0.78)
    cavity = build_cranial_cavity(hu_zyx, skull_zyx, spacing_zyx)

    for z in range(z_low, z_high):
        cav_z = cavity[z]
        if cav_z.sum() < 25:
            y0, y1 = int(height * 0.28), int(height * 0.72)
            x0, x1 = int(width * 0.28), int(width * 0.72)
            roi = np.zeros((height, width), dtype=bool)
            roi[y0:y1, x0:x1] = True
        else:
            ys, xs = np.where(cav_z)
            cy = float(ys.mean())
            cx = float(xs.mean())
            ry = float(ys.max() - ys.min()) * 0.25
            rx = float(xs.max() - xs.min()) * 0.22
            yy, xx = np.ogrid[:height, :width]
            roi = ((yy - cy) / max(ry, 5.0)) ** 2 + ((xx - cx) / max(rx, 5.0)) ** 2 <= 1.0
            roi &= cav_z

        csf = roi & (hu_zyx[z] >= -5.0) & (hu_zyx[z] <= 20.0)
        vent[z] = csf

    if not vent.any():
        return np.zeros(hu_zyx.shape, dtype=np.uint8)

    vent = ndimage.binary_opening(vent, iterations=1)
    labeled, n_comp = ndimage.label(vent)
    if n_comp > 2:
        sizes = ndimage.sum(vent, labeled, range(1, n_comp + 1))
        top2 = [int(i) + 1 for i in np.argsort(sizes)[-2:]]
        vent = np.isin(labeled, top2)

    return vent.astype(np.uint8)
