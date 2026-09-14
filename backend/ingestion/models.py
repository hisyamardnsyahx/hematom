"""Struktur data untuk volume CT yang dimuat dan hasil validasi gatekeeper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel


@dataclass
class LoadedVolume:
    """Volume citra medis berorientasi (Z, Y, X) dengan spacing fisik dalam mm."""

    hu_zyx: np.ndarray
    spacing_zyx: tuple[float, float, float]
    metadata: dict[str, Any] = field(default_factory=dict)
    source_format: str = "dicom"
    ground_truth_mask_zyx: np.ndarray | None = None
    filename: str = "scan"


class GatekeeperResult(BaseModel):
    """Hasil validasi Penjaga Pintu (Gatekeeper)."""

    accepted: bool
    code: str
    message: str
    details: dict[str, Any] = {}
