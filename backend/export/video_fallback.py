"""Fallback generator video 3D berputar 10 detik (MP4 H.264) di server."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def _load_masks_from_pack(volume_pack_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    with gzip.open(volume_pack_path, "rb") as f:
        raw = f.read()
    hdr_len = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
    nz, ny, nx = meta["shape"]
    sz, sy, sx = meta["spacing"]
    n_vox = nz * ny * nx
    offset = 4 + hdr_len
    hu = np.frombuffer(raw, dtype="<i2", count=n_vox, offset=offset).reshape((nz, ny, nx))
    offset += n_vox * 2
    mask = np.frombuffer(raw, dtype=np.uint8, count=n_vox, offset=offset).reshape((nz, ny, nx))
    offset += n_vox
    unc = np.frombuffer(raw, dtype=np.uint8, count=n_vox, offset=offset).reshape((nz, ny, nx))
    return hu, mask, unc, (sz, sy, sx)


def render_turntable_mp4(
    volume_pack_path: Path,
    out_mp4_path: Path,
    *,
    duration_sec: float = 10.0,
    fps: int = 20,
    width: int = 480,
    height: int = 360,
) -> Path:
    """Render video 3D point-projection berputar 360 derajat berdurasi 10 detik secara cepat."""
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    hu, mask, unc, (sz, sy, sx) = _load_masks_from_pack(volume_pack_path)

    skull_pts = np.argwhere(hu[::2, ::2, ::2] > 320.0).astype(np.float32) * 2.0
    if len(skull_pts) > 4500:
        idx = np.linspace(0, len(skull_pts) - 1, 4500, dtype=int)
        skull_pts = skull_pts[idx]

    clot_pts = np.argwhere(mask > 0).astype(np.float32)
    if len(clot_pts) > 5500:
        idx = np.linspace(0, len(clot_pts) - 1, 5500, dtype=int)
        clot_pts = clot_pts[idx]

    unc_pts = np.argwhere(unc > 0).astype(np.float32)
    if len(unc_pts) > 2500:
        idx = np.linspace(0, len(unc_pts) - 1, 2500, dtype=int)
        unc_pts = unc_pts[idx]

    nz, ny, nx = hu.shape
    center = np.array([nx * sx / 2.0, nz * sz / 2.0, ny * sy / 2.0], dtype=np.float32)

    def to_xyz(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return np.column_stack([pts[:, 2] * sx, pts[:, 0] * sz, pts[:, 1] * sy]) - center

    s_xyz = to_xyz(skull_pts)
    c_xyz = to_xyz(clot_pts)
    u_xyz = to_xyz(unc_pts)

    scale = min(width, height) / 210.0
    cx_img, cy_img = width // 2, height // 2
    n_frames = int(round(duration_sec * fps))

    writer = imageio.get_writer(
        str(out_mp4_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    try:
        tilt = 0.28
        cos_t, sin_t = np.cos(tilt), np.sin(tilt)
        for frame_i in range(n_frames):
            theta = 2.0 * np.pi * (frame_i / n_frames)
            cos_a, sin_a = np.cos(theta), np.sin(theta)
            canvas = np.full((height, width, 3), (10, 14, 23), dtype=np.uint8)

            def draw_pts(pts_3d: np.ndarray, color: tuple[int, int, int], radius: int = 1) -> None:
                if len(pts_3d) == 0:
                    return
                x1 = pts_3d[:, 0] * cos_a - pts_3d[:, 2] * sin_a
                z1 = pts_3d[:, 0] * sin_a + pts_3d[:, 2] * cos_a
                y2 = pts_3d[:, 1] * cos_t - z1 * sin_t
                px = np.rint(cx_img + x1 * scale).astype(int)
                py = np.rint(cy_img - y2 * scale).astype(int)
                valid = (px >= radius) & (px < width - radius) & (py >= radius) & (py < height - radius)
                px, py = px[valid], py[valid]
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        canvas[py + dy, px + dx] = color

            draw_pts(s_xyz, (120, 138, 165), radius=0)
            draw_pts(u_xyz, (250, 204, 21), radius=1)
            draw_pts(c_xyz, (239, 68, 68), radius=1)
            writer.append_data(canvas)
    finally:
        writer.close()

    return out_mp4_path
