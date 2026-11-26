"""Pengujian inferensi model ONNX terlatih dan status engine segmentasi."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import ONNX_MODEL_PATH
from backend.ingestion.models import LoadedVolume
from backend.reconstruction.anatomy import extract_skull_mask, extract_ventricle_mask
from backend.segmentation.predict import run_segmentation


def test_health_and_onnx_inference_contract():
    assert ONNX_MODEL_PATH.exists(), f"Model ONNX belum ada: {ONNX_MODEL_PATH}"

    app = create_app()
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["segmentation_engine"] == "onnx"

    # Buat volume CT kepala sintetis 64x256x256 (skala non-256 menguji resize otomatis)
    nz, ny, nx = 16, 128, 128
    hu = np.full((nz, ny, nx), -1000.0, dtype=np.float32)
    yy, xx = np.ogrid[:ny, :nx]
    cy, cx = ny / 2.0, nx / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    skull_ring = (dist >= 44) & (dist <= 50)
    brain_core = dist < 44
    for z in range(nz):
        hu[z][brain_core] = 35.0
        hu[z][skull_ring] = 900.0
        if 5 <= z <= 10:
            clot = ((yy - (cy - 10)) ** 2 + (xx - (cx + 12)) ** 2) <= 9**2
            hu[z][clot] = 68.0

    vol = LoadedVolume(
        hu_zyx=hu,
        spacing_zyx=(5.0, 1.5, 1.5),
        metadata={"Modality": "CT"},
        source_format="nifti",
        ground_truth_mask_zyx=None,
        filename="onnx_smoke.nii.gz",
    )
    skull = extract_skull_mask(vol.hu_zyx, vol.spacing_zyx)
    vent = extract_ventricle_mask(vol.hu_zyx, skull, vol.spacing_zyx)
    res = run_segmentation(vol, skull, vent)

    assert res.mode == "onnx"
    assert res.mask_zyx.shape == (nz, ny, nx)
    assert res.mask_zyx.dtype == np.uint8
    assert set(np.unique(res.mask_zyx).tolist()).issubset({0, 1, 2, 3, 4})
    assert res.uncertainty_zyx.shape == (nz, ny, nx)
