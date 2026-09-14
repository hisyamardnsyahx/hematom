"""Pembuat mesh 3D Marching Cubes isotropik halus (.glb & .obj) dan paket volume MPR."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

try:
    import fast_simplification
    HAS_FAST_SIMP = True
except ImportError:
    HAS_FAST_SIMP = False

from backend.config import LABEL_KEYS

# nama -> ((R, G, B, A), target_isotropic_mm, gaussian_sigma, iso_level, max_faces, taubin_iters)
MESH_SPECS: dict[str, tuple[tuple[int, int, int, int], float, float, float, int, int]] = {
    "skull": ((226, 232, 240, 48), 1.6, 0.95, 0.42, 28000, 6),
    "brain": ((216, 222, 233, 72), 1.6, 1.15, 0.46, 24000, 8),
    "ventricles": ((56, 189, 248, 150), 1.25, 0.8, 0.44, 14000, 8),
    "iph": ((239, 68, 68, 255), 1.25, 0.85, 0.46, 14000, 8),
    "edh": ((249, 115, 22, 255), 1.25, 0.85, 0.46, 14000, 8),
    "sdh": ((236, 72, 153, 255), 1.25, 0.85, 0.46, 14000, 8),
    "ivh": ((56, 189, 248, 255), 1.25, 0.8, 0.44, 12000, 8),
    "uncertainty": ((250, 204, 21, 96), 1.45, 0.95, 0.40, 10000, 5),
}


def extract_surface_mesh(
    binary_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    center_three_mm: np.ndarray,
    *,
    target_mm: float = 1.4,
    gaussian_sigma: float = 0.9,
    iso_level: float = 0.45,
    smooth_iterations: int = 8,
    target_max_faces: int = 20000,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Resampling isotropik + Gaussian smooth + Marching Cubes + Taubin smoothing untuk mesh organik."""
    if int((binary_zyx > 0).sum()) < 8:
        return None, None

    nz, ny, nx = binary_zyx.shape
    sz, sy, sx = spacing_zyx
    zs, ys, xs = np.where(binary_zyx > 0)

    pad_crop = 3
    z0, z1 = max(0, int(zs.min()) - pad_crop), min(nz, int(zs.max()) + pad_crop + 1)
    y0, y1 = max(0, int(ys.min()) - pad_crop), min(ny, int(ys.max()) + pad_crop + 1)
    x0, x1 = max(0, int(xs.min()) - pad_crop), min(nx, int(xs.max()) + pad_crop + 1)

    sub = (binary_zyx[z0:z1, y0:y1, x0:x1] > 0).astype(np.float32)

    # Resampling isotropik kubik agar irisan Z tebal (5 mm) tidak membentuk balok berundak
    raw_factors = (sz / target_mm, sy / target_mm, sx / target_mm)
    out_shape = [
        max(4, min(180, int(round(dim * f))))
        for dim, f in zip(sub.shape, raw_factors)
    ]
    actual_factors = tuple(o / max(d, 1) for o, d in zip(out_shape, sub.shape))
    eff_spacing = (
        sz / actual_factors[0],
        sy / actual_factors[1],
        sx / actual_factors[2],
    )

    zoomed = ndimage.zoom(sub, actual_factors, order=1, prefilter=False)
    if gaussian_sigma > 0:
        zoomed = ndimage.gaussian_filter(zoomed, sigma=gaussian_sigma)

    peak = float(zoomed.max())
    if peak < 0.08:
        return None, None
    level = min(iso_level, peak * 0.48)

    padded = np.pad(zoomed, pad_width=1, mode="constant", constant_values=0.0)
    try:
        verts_zyx, faces, _, _ = measure.marching_cubes(
            padded,
            level=level,
            spacing=eff_spacing,
        )
    except Exception:
        return None, None

    if len(verts_zyx) == 0 or len(faces) == 0:
        return None, None

    # Kompensasi padding 1 voxel + kembalikan origin kotak crop fisik
    verts_zyx -= np.array(eff_spacing, dtype=np.float64)
    verts_zyx += np.array([z0 * sz, y0 * sy, x0 * sx], dtype=np.float64)

    # Petakan (Z, Y, X) -> Three.js (X, Y=Z_slice, Z=Y_row) relatif terhadap pusat bersama
    verts_three = np.column_stack(
        [
            verts_zyx[:, 2],
            verts_zyx[:, 0],
            verts_zyx[:, 1],
        ]
    ) - center_three_mm

    faces_arr = np.asarray(faces, dtype=np.int32)

    # Gabungkan vertex identik (process=True) sehingga normal halus tidak terpecah per segitiga
    tmesh = trimesh.Trimesh(vertices=verts_three, faces=faces_arr, process=True)

    if HAS_FAST_SIMP and len(tmesh.faces) > target_max_faces:
        try:
            ratio = max(0.1, min(0.88, 1.0 - (target_max_faces / float(len(tmesh.faces)))))
            v_simp, f_simp = fast_simplification.simplify(
                np.asarray(tmesh.vertices, dtype=np.float32),
                np.asarray(tmesh.faces, dtype=np.int32),
                target_reduction=ratio,
            )
            if len(v_simp) > 12 and len(f_simp) > 12:
                tmesh = trimesh.Trimesh(vertices=v_simp, faces=f_simp, process=True)
        except Exception:
            pass

    if smooth_iterations > 0 and len(tmesh.faces) > 12:
        try:
            trimesh.smoothing.filter_taubin(tmesh, iterations=smooth_iterations)
        except Exception:
            pass

    try:
        trimesh.repair.fix_normals(tmesh)
    except Exception:
        pass

    return np.asarray(tmesh.vertices, dtype=np.float64), np.asarray(tmesh.faces, dtype=np.int32)


def export_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    rgba: tuple[int, int, int, int],
    output_path: Path,
) -> Path:
    """Simpan mesh sebagai berkas glTF biner (.glb) dengan vertex normal halus."""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    _ = mesh.vertex_normals  # pastikan vertex normals terhitung untuk GLB shading halus
    color_arr = np.tile(np.array(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
    mesh.visual.vertex_colors = color_arr
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    return output_path


def export_obj(verts: np.ndarray, faces: np.ndarray, output_path: Path) -> Path:
    """Simpan mesh ke format Wavefront OBJ (untuk benchmark & inspeksi eksternal)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Hematom 3D mesh\n")
        for v in verts:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for face in faces:
            f.write(f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}\n")
    return output_path


def compute_shared_center_three_mm(
    skull_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Hitung satu titik pusat koordinat Three.js (X, Y=Z_slice, Z=Y_row) untuk seluruh layer."""
    sz, sy, sx = spacing_zyx
    ref = skull_zyx > 0 if skull_zyx.any() else (mask_zyx > 0)
    if not ref.any():
        nz, ny, nx = mask_zyx.shape
        return np.array([(nx * sx) / 2.0, (nz * sz) / 2.0, (ny * sy) / 2.0], dtype=np.float64)

    zs, ys, xs = np.where(ref)
    cx = ((float(xs.min()) + float(xs.max())) / 2.0) * sx
    cy = ((float(zs.min()) + float(zs.max())) / 2.0) * sz
    cz = ((float(ys.min()) + float(ys.max())) / 2.0) * sy
    return np.array([cx, cy, cz], dtype=np.float64)


def build_scan_meshes(
    skull_zyx: np.ndarray,
    ventricle_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    uncertainty_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    out_dir: Path,
    *,
    brain_zyx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bangun seluruh mesh .glb (skull, brain, ventricles, 4 kelas perdarahan, uncertainty)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    center_three = compute_shared_center_three_mm(skull_zyx, mask_zyx, spacing_zyx)

    volumes_map: dict[str, np.ndarray] = {
        "skull": skull_zyx > 0,
        "ventricles": ventricle_zyx > 0,
        "uncertainty": uncertainty_zyx > 0,
    }
    if brain_zyx is not None and int((brain_zyx > 0).sum()) >= 20:
        volumes_map["brain"] = brain_zyx > 0

    for label_id, key in LABEL_KEYS.items():
        volumes_map[key] = mask_zyx == label_id

    generated: dict[str, dict[str, Any]] = {}
    for name, bin_vol in volumes_map.items():
        if int(bin_vol.sum()) < 8:
            continue
        rgba, target_mm, sigma, iso_lvl, max_faces, taubin_iters = MESH_SPECS[name]
        verts, faces = extract_surface_mesh(
            bin_vol,
            spacing_zyx=spacing_zyx,
            center_three_mm=center_three,
            target_mm=target_mm,
            gaussian_sigma=sigma,
            iso_level=iso_lvl,
            smooth_iterations=taubin_iters,
            target_max_faces=max_faces,
        )
        if verts is None or faces is None:
            continue
        glb_path = out_dir / f"{name}.glb"
        export_glb(verts, faces, rgba, glb_path)
        generated[name] = {
            "filename": glb_path.name,
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
        }

    sz, sy, sx = spacing_zyx
    nz, ny, nx = mask_zyx.shape
    bounds_min = [
        round(float(-center_three[0]), 2),
        round(float(-center_three[1]), 2),
        round(float(-center_three[2]), 2),
    ]
    bounds_max = [
        round(float((nx - 1) * sx - center_three[0]), 2),
        round(float((nz - 1) * sz - center_three[1]), 2),
        round(float((ny - 1) * sy - center_three[2]), 2),
    ]

    # Hitung bounding box intrakranial pasien dalam ruang Three.js (mm) untuk registrasi 1:1 atlas otak
    brain_ref = brain_zyx > 0 if (brain_zyx is not None and brain_zyx.any()) else (skull_zyx > 0)
    if brain_ref.any():
        bzs, bys, bxs = np.where(brain_ref)
        inset = 0.0 if (brain_zyx is not None and brain_zyx.any()) else 9.0
        brain_bounds_min = [
            round(float(bxs.min() * sx - center_three[0] + inset), 2),
            round(float(bzs.min() * sz - center_three[1] + inset * 0.5), 2),
            round(float(bys.min() * sy - center_three[2] + inset), 2),
        ]
        brain_bounds_max = [
            round(float(bxs.max() * sx - center_three[0] - inset), 2),
            round(float(bzs.max() * sz - center_three[1] - inset * 0.5), 2),
            round(float(bys.max() * sy - center_three[2] - inset), 2),
        ]
    else:
        brain_bounds_min = [-64.0, -46.0, -82.0]
        brain_bounds_max = [64.0, 52.0, 82.0]

    return {
        "meshes": generated,
        "center_three_mm": [round(float(v), 2) for v in center_three],
        "bounds_min_mm": bounds_min,
        "bounds_max_mm": bounds_max,
        "brain_bounds_min_mm": brain_bounds_min,
        "brain_bounds_max_mm": brain_bounds_max,
    }


def save_volume_pack(
    hu_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    uncertainty_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    out_path: Path,
) -> Path:
    """Simpan paket biner terkompresi (header JSON + int16 HU + uint8 mask + uint8 uncertainty)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = hu_zyx.shape
    header = json.dumps(
        {
            "shape": [int(nz), int(ny), int(nx)],
            "spacing": [round(float(v), 4) for v in spacing_zyx],
        }
    ).encode("utf-8")

    hu_i16 = np.clip(np.rint(hu_zyx), -2048, 4096).astype("<i2")
    mask_u8 = mask_zyx.astype(np.uint8)
    unc_u8 = (uncertainty_zyx > 0).astype(np.uint8)

    raw_bytes = (
        struct.pack("<I", len(header))
        + header
        + hu_i16.tobytes(order="C")
        + mask_u8.tobytes(order="C")
        + unc_u8.tobytes(order="C")
    )
    with gzip.open(out_path, "wb", compresslevel=4) as f:
        f.write(raw_bytes)
    return out_path
