"""Preset CT Windowing multi-kanal untuk AI dan visualisasi."""

from __future__ import annotations

import numpy as np

from backend.config import CT_WINDOWS


def apply_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Normalisasi Hounsfield Unit ke [0, 1] berdasarkan Window Level & Window Width."""
    low = level - width / 2.0
    high = level + width / 2.0
    clipped = np.clip(hu, low, high)
    return ((clipped - low) / max(width, 1e-6)).astype(np.float32)


def apply_ct_windows(hu_zyx: np.ndarray) -> np.ndarray:
    """Bangun stack 3-kanal (Z, 3, Y, X): Brain, Subdural, Bone window."""
    brain = apply_window(hu_zyx, *CT_WINDOWS["brain"])
    subdural = apply_window(hu_zyx, *CT_WINDOWS["subdural"])
    bone = apply_window(hu_zyx, *CT_WINDOWS["bone"])
    return np.stack([brain, subdural, bone], axis=1).astype(np.float32)
