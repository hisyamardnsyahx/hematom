"""Router inferensi segmentasi: Ground Truth Mask, ONNX Runtime, atau HU Physics Baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from backend.config import ONNX_MODEL_PATH
from backend.ingestion.models import LoadedVolume
from backend.reconstruction.anatomy import build_cranial_cavity
from backend.segmentation.hu_baseline import (
    build_boundary_uncertainty,
    build_intracranial_mask,
    segment_hu_baseline,
)
from backend.segmentation.windowing import apply_ct_windows

ONNX_IMAGE_SIZE = 256
_ORT_SESSION_CACHE: dict[tuple[str, int], object] = {}


@dataclass
class SegmentationResult:
    mask_zyx: np.ndarray
    uncertainty_zyx: np.ndarray
    mode: str  # "ground_truth" | "onnx" | "hu_baseline"


def _get_onnx_session():
    import onnxruntime as ort

    mtime_ns = ONNX_MODEL_PATH.stat().st_mtime_ns
    cache_key = (str(ONNX_MODEL_PATH), mtime_ns)
    sess = _ORT_SESSION_CACHE.get(cache_key)
    if sess is None:
        _ORT_SESSION_CACHE.clear()
        sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
        _ORT_SESSION_CACHE[cache_key] = sess
    return sess


def _predict_onnx(vol: LoadedVolume, skull_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sess = _get_onnx_session()
    input_name = sess.get_inputs()[0].name

    z_dim, orig_h, orig_w = vol.hu_zyx.shape
    need_resize = (orig_h, orig_w) != (ONNX_IMAGE_SIZE, ONNX_IMAGE_SIZE)

    mask_zyx = np.empty((z_dim, orig_h, orig_w), dtype=np.uint8)
    uncertainty_zyx = np.zeros((z_dim, orig_h, orig_w), dtype=np.uint8)
    log_classes: float | None = None

    # Proses bertahap per batch 8 irisan agar puncak pemakaian RAM sangat rendah (< 20 MB)
    batch_size = 8
    for start in range(0, z_dim, batch_size):
        end = min(z_dim, start + batch_size)
        b_len = end - start
        batch_in = np.empty((b_len, 3, ONNX_IMAGE_SIZE, ONNX_IMAGE_SIZE), dtype=np.float32)

        for i in range(b_len):
            win_z = apply_ct_windows(vol.hu_zyx[start + i : start + i + 1])[0]  # (3, H, W)
            if need_resize:
                batch_in[i] = ndimage.zoom(
                    win_z,
                    (1.0, ONNX_IMAGE_SIZE / orig_h, ONNX_IMAGE_SIZE / orig_w),
                    order=1,
                    prefilter=False,
                )
            else:
                batch_in[i] = win_z

        logits_b = sess.run(None, {input_name: batch_in})[0]
        del batch_in

        # Softmax in-place agar tidak menggandakan alokasi memori
        logits_b -= logits_b.max(axis=1, keepdims=True)
        np.exp(logits_b, out=logits_b)
        logits_b /= np.sum(logits_b, axis=1, keepdims=True)

        if log_classes is None:
            log_classes = float(np.log(logits_b.shape[1]))

        for i in range(b_len):
            z = start + i
            p_z = logits_b[i]
            if need_resize:
                p_z = ndimage.zoom(
                    p_z,
                    (1.0, orig_h / ONNX_IMAGE_SIZE, orig_w / ONNX_IMAGE_SIZE),
                    order=1,
                    prefilter=False,
                )
                np.clip(p_z, 0.0, 1.0, out=p_z)
            mask_zyx[z] = np.argmax(p_z, axis=0).astype(np.uint8)
            ent_z = -np.sum(p_z * np.log(np.clip(p_z, 1e-6, 1.0)), axis=0)
            norm_ent = np.clip(ent_z / log_classes, 0.0, 1.0)
            unc_z = norm_ent >= 0.38
            if unc_z.any():
                uncertainty_zyx[z, unc_z] = (norm_ent[unc_z] * 255.0).astype(np.uint8)

        del logits_b

    cavity = build_cranial_cavity(vol.hu_zyx, skull_zyx, vol.spacing_zyx)
    if cavity.any():
        mask_zyx[~cavity] = 0
    if skull_zyx.any():
        mask_zyx[skull_zyx > 0] = 0

    near_clot = ndimage.binary_dilation(mask_zyx > 0, iterations=2)
    uncertainty_zyx[~near_clot] = 0
    return mask_zyx, uncertainty_zyx


def run_segmentation(
    vol: LoadedVolume,
    skull_zyx: np.ndarray,
    ventricle_zyx: np.ndarray,
) -> SegmentationResult:
    """Jalankan segmentasi 4-kelas + peta ragu menggunakan mesin terbaik yang tersedia."""
    if vol.ground_truth_mask_zyx is not None:
        mask_zyx = vol.ground_truth_mask_zyx.astype(np.uint8).copy()
        # Jika mask input biner (0/1), gunakan nilai 1 (IPH)
        mask_zyx[mask_zyx > 4] = 1
        intra = build_intracranial_mask(skull_zyx, vol.spacing_zyx)
        uncertainty = build_boundary_uncertainty(vol.hu_zyx, mask_zyx, intra, vol.spacing_zyx)
        return SegmentationResult(mask_zyx=mask_zyx, uncertainty_zyx=uncertainty, mode="ground_truth")

    if ONNX_MODEL_PATH.exists():
        mask_zyx, uncertainty = _predict_onnx(vol, skull_zyx)
        return SegmentationResult(mask_zyx=mask_zyx, uncertainty_zyx=uncertainty, mode="onnx")

    mask_zyx, uncertainty = segment_hu_baseline(
        vol.hu_zyx,
        skull_zyx=skull_zyx,
        ventricle_zyx=ventricle_zyx,
        spacing_zyx=vol.spacing_zyx,
    )
    return SegmentationResult(mask_zyx=mask_zyx, uncertainty_zyx=uncertainty, mode="hu_baseline")
