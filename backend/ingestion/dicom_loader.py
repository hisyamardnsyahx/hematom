"""Loader folder atau arsip ZIP berisi berkas DICOM CT kepala."""

from __future__ import annotations

import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from backend.ingestion.models import LoadedVolume


def _safe_extract_zip(zip_bytes: bytes, dest_dir: Path) -> None:
    """Ekstrak arsip ZIP dengan perlindungan path traversal."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Path ZIP tidak aman ditolak: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())


def _extract_pixel_hu(ds: pydicom.Dataset, filepath: Path) -> np.ndarray:
    """Baca array piksel DICOM dan konversi ke Hounsfield Unit."""
    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception:
        # Fallback via SimpleITK untuk transfer syntax terkompresi (JPEG2000/RLE)
        import SimpleITK as sitk

        img = sitk.ReadImage(str(filepath))
        arr = sitk.GetArrayFromImage(img)
        if arr.ndim == 3:
            arr = arr[0]
        return arr.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    return arr * slope + intercept


def _slice_sort_key(ds: pydicom.Dataset, idx: int) -> tuple[float, int]:
    """Tentukan posisi aksial irisan untuk pengurutan 3D."""
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    if ipp is not None and len(ipp) == 3:
        pos = np.array([float(v) for v in ipp], dtype=np.float64)
        if iop is not None and len(iop) == 6:
            row_cos = np.array([float(v) for v in iop[:3]], dtype=np.float64)
            col_cos = np.array([float(v) for v in iop[3:]], dtype=np.float64)
            normal = np.cross(row_cos, col_cos)
            norm_len = float(np.linalg.norm(normal))
            if norm_len > 1e-6:
                proj = float(np.dot(pos, normal / norm_len))
                inst = int(getattr(ds, "InstanceNumber", idx) or idx)
                return (proj, inst)
        inst = int(getattr(ds, "InstanceNumber", idx) or idx)
        return (float(pos[2]), inst)

    slice_loc = getattr(ds, "SliceLocation", None)
    inst = int(getattr(ds, "InstanceNumber", idx) or idx)
    if slice_loc is not None:
        return (float(slice_loc), inst)
    return (float(inst), idx)


def load_dicom_zip_bytes(zip_bytes: bytes, extract_dir: Path, filename: str = "dicom.zip") -> LoadedVolume:
    """Ekstrak ZIP DICOM ke folder sementara lalu muat sebagai LoadedVolume."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(zip_bytes, extract_dir)
    vol = load_dicom_directory(extract_dir)
    vol.filename = filename
    return vol


def load_dicom_directory(dir_path: Path) -> LoadedVolume:
    """Baca seluruh berkas DICOM di folder, pilih seri utama, dan rakit volume HU (Z, Y, X)."""
    if not dir_path.exists():
        raise FileNotFoundError(f"Direktori DICOM tidak ditemukan: {dir_path}")

    series_map: dict[str, list[tuple[pydicom.Dataset, Path]]] = defaultdict(list)
    non_image_count = 0

    for candidate in sorted(dir_path.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.name.startswith(".") or candidate.suffix.lower() in {".txt", ".json", ".xml", ".md"}:
            continue
        try:
            ds = pydicom.dcmread(str(candidate), force=False)
        except InvalidDicomError:
            continue
        except Exception:
            continue

        if not hasattr(ds, "PixelData"):
            non_image_count += 1
            continue

        series_uid = str(getattr(ds, "SeriesInstanceUID", "DEFAULT_SERIES"))
        series_map[series_uid].append((ds, candidate))

    if not series_map:
        raise ValueError(
            "Tidak ada berkas citra DICOM dengan PixelData yang valid ditemukan di folder unggahan."
        )

    # Pilih seri dengan jumlah irisan terbanyak
    best_uid = max(series_map.keys(), key=lambda uid: len(series_map[uid]))
    entries = series_map[best_uid]
    entries.sort(key=lambda item: _slice_sort_key(item[0], 0))

    slices_hu: list[np.ndarray] = []
    positions: list[float] = []
    reference_shape: tuple[int, int] | None = None

    for idx, (ds, fpath) in enumerate(entries):
        hu_2d = _extract_pixel_hu(ds, fpath)
        if hu_2d.ndim != 2:
            continue
        if reference_shape is None:
            reference_shape = hu_2d.shape
        elif hu_2d.shape != reference_shape:
            # Lewati irisan scout/localizer dengan resolusi berbeda
            continue
        slices_hu.append(hu_2d)
        positions.append(_slice_sort_key(ds, idx)[0])

    if not slices_hu:
        raise ValueError("Gagal mengekstrak irisan 2D dari seri DICOM terpilih.")

    hu_zyx = np.stack(slices_hu, axis=0).astype(np.float32)

    ref_ds = entries[0][0]
    pixel_spacing = getattr(ref_ds, "PixelSpacing", None)
    if pixel_spacing is not None and len(pixel_spacing) >= 2:
        sy = float(pixel_spacing[0])
        sx = float(pixel_spacing[1])
    else:
        sy, sx = 1.0, 1.0

    # Hitung jarak antar irisan sebenarnya dari selisih posisi
    diffs = [abs(positions[i + 1] - positions[i]) for i in range(len(positions) - 1)]
    positive_diffs = [d for d in diffs if d > 0.05]
    raw_thickness = getattr(ref_ds, "SliceThickness", None)
    slice_thickness_tag = float(raw_thickness) if raw_thickness is not None else None

    if positive_diffs:
        sz = float(np.median(positive_diffs))
    elif slice_thickness_tag is not None and slice_thickness_tag > 0:
        sz = slice_thickness_tag
    else:
        sz = 1.0

    metadata: dict[str, Any] = {
        "Modality": str(getattr(ref_ds, "Modality", "") or "").strip(),
        "BodyPartExamined": str(getattr(ref_ds, "BodyPartExamined", "") or "").strip(),
        "StudyDescription": str(getattr(ref_ds, "StudyDescription", "") or "").strip(),
        "SeriesDescription": str(getattr(ref_ds, "SeriesDescription", "") or "").strip(),
        "ProtocolName": str(getattr(ref_ds, "ProtocolName", "") or "").strip(),
        "SliceThickness": slice_thickness_tag,
        "SpacingBetweenSlices": sz,
        "SeriesInstanceUID": best_uid,
        "NumSeriesDetected": len(series_map),
        "PatientID": str(getattr(ref_ds, "PatientID", "") or "").strip(),
        "NonImageSkipped": non_image_count,
    }

    return LoadedVolume(
        hu_zyx=hu_zyx,
        spacing_zyx=(sz, sy, sx),
        metadata=metadata,
        source_format="dicom",
        filename=dir_path.name,
    )
