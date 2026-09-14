"""Loader berkas NIfTI (.nii / .nii.gz) dan mask ground-truth opsional."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from backend.ingestion.models import LoadedVolume


def remap_bhsd_labels(mask_zyx: np.ndarray) -> np.ndarray:
    """Petakan label BHSD (1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH) ke kanonik Hematom (1=IPH, 2=EDH, 3=SDH, 4=IVH)."""
    remapped = np.zeros_like(mask_zyx, dtype=np.uint8)
    remapped[mask_zyx == 1] = 2  # EDH -> 2
    remapped[mask_zyx == 2] = 1  # IPH -> 1
    remapped[mask_zyx == 3] = 4  # IVH -> 4
    remapped[mask_zyx == 4] = 3  # SAH digabung ke kompartemen ekstra-aksial permukaan (3)
    remapped[mask_zyx == 5] = 3  # SDH -> 3
    return remapped


def _canonical_to_zyx(img: nib.Nifti1Image) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Konversi NIfTI ke orientasi kanonik RAS lalu susun menjadi (Z, Y, X)."""
    canon = nib.as_closest_canonical(img)
    data_xyz = np.asarray(canon.get_fdata(), dtype=np.float32)
    if data_xyz.ndim == 4:
        data_xyz = data_xyz[..., 0]
    if data_xyz.ndim != 3:
        raise ValueError(f"Volume NIfTI harus 3D, diterima {data_xyz.ndim}D.")

    zooms = canon.header.get_zooms()[:3]
    sx, sy, sz = float(zooms[0]), float(zooms[1]), float(zooms[2])

    # Transpose (X, Y, Z) -> (Z, Y, X) dan balik sumbu Y agar Anterior berada di baris atas gambar
    data_zyx = np.transpose(data_xyz, (2, 1, 0))[:, ::-1, :].copy()
    return data_zyx, (sz, sy, sx)


def load_nifti_volume(
    ct_path: Path,
    mask_path: Path | None = None,
    *,
    assume_modality: str = "CT",
    is_bhsd: bool = False,
) -> LoadedVolume:
    """Muat volume NIfTI CT (dan opsional mask anotasi) berorientasi (Z, Y, X)."""
    if not ct_path.exists():
        raise FileNotFoundError(f"Berkas NIfTI tidak ditemukan: {ct_path}")

    ct_img = nib.load(str(ct_path))
    hu_zyx, spacing_zyx = _canonical_to_zyx(ct_img)

    mask_zyx: np.ndarray | None = None
    if mask_path is not None and mask_path.exists():
        mask_img = nib.load(str(mask_path))
        raw_mask_zyx, _ = _canonical_to_zyx(mask_img)
        if raw_mask_zyx.shape != hu_zyx.shape:
            raise ValueError(
                f"Dimensi mask {raw_mask_zyx.shape} tidak sama dengan dimensi CT {hu_zyx.shape}."
            )
        int_mask = np.rint(raw_mask_zyx).astype(np.uint8)
        mask_zyx = remap_bhsd_labels(int_mask) if is_bhsd else int_mask

    return LoadedVolume(
        hu_zyx=hu_zyx,
        spacing_zyx=spacing_zyx,
        metadata={
            "Modality": assume_modality,
            "SpacingBetweenSlices": spacing_zyx[0],
        },
        source_format="nifti",
        ground_truth_mask_zyx=mask_zyx,
        filename=ct_path.name,
    )
