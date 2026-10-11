"""Uji Malam Ini: ambil 5 pasien CT-ICH/BHSD, bandingkan volume voxel vs ABC/2, dan render wireframe 3D."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from backend.clinical.measurements import compute_measurements
from backend.config import BENCHMARK_DIR, DATA_DIR
from backend.ingestion.nifti_loader import load_nifti_volume
from backend.reconstruction.anatomy import extract_skull_mask, extract_ventricle_mask
from backend.reconstruction.mesh_generator import (
    compute_shared_center_three_mm,
    export_glb,
    export_obj,
    extract_surface_mesh,
)

BHSD_ZIP_URL = (
    "https://huggingface.co/datasets/mbhseg/mbhseg25/resolve/main/MBH_Train_2025_voxel-label.zip"
)


def _download_bhsd_sample(dest_dir: Path, count: int) -> list[tuple[str, Path, Path]]:
    """Streaming-extract 5 pasang CT + mask label dari dataset publik BHSD (mbhseg/mbhseg25)."""
    from remotezip import RemoteZip
    import nibabel as nib

    dest_dir.mkdir(parents=True, exist_ok=True)
    existing: list[tuple[str, Path, Path]] = []
    for sub in sorted(dest_dir.iterdir()):
        if not sub.is_dir():
            continue
        img_p = sub / "image.nii.gz"
        lbl_p = sub / "label_annot_1.nii.gz"
        if img_p.exists() and lbl_p.exists():
            existing.append((sub.name, img_p, lbl_p))

    if len(existing) >= count:
        return existing[:count]

    print(f"Mengakses indeks dataset publik BHSD (mbhseg/mbhseg25) via HTTP Range...")
    pairs: list[tuple[str, Path, Path]] = list(existing)
    seen_ids = {p[0] for p in pairs}

    with RemoteZip(BHSD_ZIP_URL) as rz:
        names = rz.namelist()
        folders = sorted(
            {
                n.split("/")[0]
                for n in names
                if "/" in n and n.endswith("label_annot_1.nii.gz")
            }
        )
        for pid in folders:
            if len(pairs) >= count:
                break
            if pid in seen_ids:
                continue
            img_member = f"{pid}/image.nii.gz"
            lbl_member = f"{pid}/label_annot_1.nii.gz"
            if img_member not in names or lbl_member not in names:
                continue

            sub_dir = dest_dir / pid
            sub_dir.mkdir(parents=True, exist_ok=True)
            lbl_path = sub_dir / "label_annot_1.nii.gz"
            img_path = sub_dir / "image.nii.gz"

            with open(lbl_path, "wb") as f:
                f.write(rz.read(lbl_member))

            # Pastikan mask benar-benar memiliki voxel perdarahan yang cukup (>= 0.5 mL)
            lbl_nii = nib.load(str(lbl_path))
            lbl_arr = np.asarray(lbl_nii.get_fdata())
            if int((lbl_arr > 0).sum()) < 250:
                lbl_path.unlink(missing_ok=True)
                sub_dir.rmdir()
                continue

            with open(img_path, "wb") as f:
                f.write(rz.read(img_member))

            pairs.append((pid, img_path, lbl_path))
            seen_ids.add(pid)
            print(f"  [{len(pairs)}/{count}] Mengunduh pasien publik {pid}")

    return pairs


def _collect_local_ct_ich(data_dir: Path, count: int) -> list[tuple[str, Path, Path]]:
    ct_dir = data_dir / "ct_scans"
    mask_dir = data_dir / "masks"
    if not ct_dir.exists() or not mask_dir.exists():
        return []

    pairs: list[tuple[str, Path, Path]] = []
    for ct_path in sorted(ct_dir.glob("*.nii*")):
        mask_path = mask_dir / ct_path.name
        if not mask_path.exists():
            continue
        vol = load_nifti_volume(ct_path, mask_path)
        if vol.ground_truth_mask_zyx is not None and int((vol.ground_truth_mask_zyx > 0).sum()) >= 200:
            pairs.append((ct_path.stem.split(".")[0], ct_path, mask_path))
        if len(pairs) >= count:
            break
    return pairs


def _synthetic_fallback_cases(count: int) -> list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]]:
    """Fallback sintetis bila jaringan tidak tersedia."""
    cases = []
    configs = [
        ("SYNTH-01", (16.0, 22.0, 14.0), False),
        ("SYNTH-02", (20.0, 29.0, 18.0), True),
        ("SYNTH-03", (11.0, 15.0, 12.0), False),
        ("SYNTH-04", (26.0, 34.0, 20.0), True),
        ("SYNTH-05", (14.0, 18.0, 13.0), False),
    ]
    for pid, (rx, ry, rz), lobulated in configs[:count]:
        nz, ny, nx = 36, 128, 128
        sp = (3.5, 1.5, 1.5)
        zz, yy, xx = np.ogrid[:nz, :ny, :nx]
        x_mm = (xx - nx / 2.0) * sp[2]
        y_mm = (yy - ny / 2.0) * sp[1]
        z_mm = (zz - nz / 2.0) * sp[0]

        hu = np.full((nz, ny, nx), -1000.0, dtype=np.float32)
        skull_outer = (x_mm / 72.0) ** 2 + (y_mm / 88.0) ** 2 + (z_mm / 56.0) ** 2 <= 1.0
        skull_inner = (x_mm / 65.0) ** 2 + (y_mm / 81.0) ** 2 + (z_mm / 50.0) ** 2 <= 1.0
        hu[skull_outer & (~skull_inner)] = 900.0
        hu[skull_inner] = 35.0

        clot = ((x_mm + 20.0) / rx) ** 2 + ((y_mm - 2.0) / ry) ** 2 + ((z_mm - 2.0) / rz) ** 2 <= 1.0
        if lobulated:
            clot |= ((x_mm + 8.0) / (rx * 0.7)) ** 2 + ((y_mm + 20.0) / (ry * 0.55)) ** 2 + ((z_mm - 4.0) / (rz * 0.75)) ** 2 <= 1.0
        clot &= skull_inner
        hu[clot] = 68.0
        mask = clot.astype(np.uint8)
        cases.append((pid, hu, mask, sp))
    return cases


def _render_wireframe_png(
    skull_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    out_png: Path,
    patient_id: str,
) -> tuple[Path, Path]:
    """Render mesh Marching Cubes wireframe dari 1 pasien menjadi PNG + GLB/OBJ."""
    center = compute_shared_center_three_mm(skull_zyx, mask_zyx, spacing_zyx)
    clot_verts, clot_faces = extract_surface_mesh(
        mask_zyx > 0,
        spacing_zyx=spacing_zyx,
        center_three_mm=center,
        target_mm=1.35,
        gaussian_sigma=0.85,
        smooth_iterations=6,
        target_max_faces=9000,
    )
    skull_verts, skull_faces = extract_surface_mesh(
        skull_zyx > 0,
        spacing_zyx=spacing_zyx,
        center_three_mm=center,
        target_mm=2.2,
        gaussian_sigma=0.95,
        smooth_iterations=4,
        target_max_faces=4500,
    )

    if clot_verts is None or clot_faces is None:
        raise RuntimeError("Marching cubes gagal menghasilkan mesh gumpalan darah.")

    glb_path = BENCHMARK_DIR / "sample_clot.glb"
    obj_path = BENCHMARK_DIR / "sample_clot.obj"
    export_glb(clot_verts, clot_faces, (239, 68, 68, 255), glb_path)
    export_obj(clot_verts, clot_faces, obj_path)

    fig = plt.figure(figsize=(8, 7), dpi=140)
    fig.patch.set_facecolor("#090d16")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#090d16")

    if skull_verts is not None and skull_faces is not None:
        skull_tris = skull_verts[skull_faces]
        skull_col = Poly3DCollection(
            skull_tris,
            facecolor=(0.75, 0.82, 0.92, 0.04),
            edgecolor=(0.55, 0.65, 0.78, 0.16),
            linewidths=0.3,
        )
        ax.add_collection3d(skull_col)

    clot_tris = clot_verts[clot_faces]
    clot_col = Poly3DCollection(
        clot_tris,
        facecolor=(0.94, 0.27, 0.27, 0.22),
        edgecolor=(1.0, 0.35, 0.35, 0.92),
        linewidths=0.45,
    )
    ax.add_collection3d(clot_col)

    all_pts = skull_verts if skull_verts is not None else clot_verts
    max_range = float(np.max(np.ptp(all_pts, axis=0)) / 2.0)
    mid = np.mean(all_pts, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[2] - max_range, mid[2] + max_range)
    ax.set_zlim(mid[1] - max_range, mid[1] + max_range)
    # Putar sumbu tampilan agar Y (Superior) menghadap atas pada Matplotlib 3D
    clot_col.set_verts([tri[:, [0, 2, 1]] for tri in clot_tris])
    if skull_verts is not None and skull_faces is not None:
        skull_col.set_verts([tri[:, [0, 2, 1]] for tri in skull_verts[skull_faces]])

    ax.view_init(elev=22, azim=38)
    ax.set_axis_off()
    ax.set_title(
        f"Hematom Marching Cubes Wireframe — {patient_id}\n"
        f"({len(clot_verts):,} vertex · {len(clot_faces):,} segitiga)",
        color="#f8fafc",
        fontsize=11,
        pad=10,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png, obj_path


def run_benchmark(
    *,
    data_dir: str | None = None,
    count: int = 5,
    force_synthetic: bool = False,
) -> Path:
    """Jalankan benchmark 5 pasien dan simpan tabel hasil serta wireframe 3D."""
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    source_label = "Sintetis Terkalibrasi"
    loaded_cases: list[tuple[str, np.ndarray, np.ndarray, tuple[float, float, float]]] = []

    if not force_synthetic:
        if data_dir:
            pairs = _collect_local_ct_ich(Path(data_dir), count)
            if pairs:
                source_label = f"PhysioNet CT-ICH Lokal ({data_dir})"
                for pid, ct_p, mask_p in pairs:
                    vol = load_nifti_volume(ct_p, mask_p)
                    assert vol.ground_truth_mask_zyx is not None
                    loaded_cases.append((pid, vol.hu_zyx, vol.ground_truth_mask_zyx, vol.spacing_zyx))

        if not loaded_cases:
            try:
                bhsd_dir = DATA_DIR / "bhsd_sample"
                pairs = _download_bhsd_sample(bhsd_dir, count)
                if pairs:
                    source_label = "Dataset Publik BHSD (mbhseg/mbhseg25, NIfTI asli)"
                    for pid, ct_p, mask_p in pairs:
                        vol = load_nifti_volume(ct_p, mask_p, is_bhsd=True)
                        assert vol.ground_truth_mask_zyx is not None
                        loaded_cases.append((pid, vol.hu_zyx, vol.ground_truth_mask_zyx, vol.spacing_zyx))
            except Exception as exc:
                print(f"Unduhan BHSD gagal ({exc}), beralih ke fallback sintetis.")

    if not loaded_cases:
        loaded_cases = _synthetic_fallback_cases(count)

    rows: list[dict[str, object]] = []
    wireframe_done = False

    for pid, hu_zyx, mask_zyx, spacing_zyx in loaded_cases:
        skull_zyx = extract_skull_mask(hu_zyx, spacing_zyx)
        vent_zyx = extract_ventricle_mask(hu_zyx, skull_zyx, spacing_zyx)
        m = compute_measurements(hu_zyx, mask_zyx, skull_zyx, vent_zyx, spacing_zyx)

        diff_ml = round(abs(m.abc2.volume_abc2_ml - m.volume_voxel_ml), 2)
        rows.append(
            {
                "patient_id": pid,
                "spacing_mm": f"{spacing_zyx[2]:.2f}x{spacing_zyx[1]:.2f}x{spacing_zyx[0]:.2f}",
                "voxel_ml": m.volume_voxel_ml,
                "abc2_ml": m.abc2.volume_abc2_ml,
                "a_cm": m.abc2.a_cm,
                "b_cm": m.abc2.b_cm,
                "c_cm": m.abc2.c_cm,
                "diff_ml": diff_ml,
                "diff_pct": m.discrepancy_pct,
                "mls_mm": m.midline_shift.shift_mm,
            }
        )

        if not wireframe_done and m.volume_voxel_ml >= 5.0:
            _render_wireframe_png(
                skull_zyx=skull_zyx,
                mask_zyx=mask_zyx,
                spacing_zyx=spacing_zyx,
                out_png=BENCHMARK_DIR / "sample_wireframe.png",
                patient_id=pid,
            )
            wireframe_done = True

    if not wireframe_done and loaded_cases:
        pid, hu_zyx, mask_zyx, spacing_zyx = loaded_cases[0]
        skull_zyx = extract_skull_mask(hu_zyx, spacing_zyx)
        _render_wireframe_png(
            skull_zyx=skull_zyx,
            mask_zyx=mask_zyx,
            spacing_zyx=spacing_zyx,
            out_png=BENCHMARK_DIR / "sample_wireframe.png",
            patient_id=pid,
        )

    csv_path = BENCHMARK_DIR / "ct_ich_5patients.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = BENCHMARK_DIR / "ct_ich_5patients.md"
    lines = [
        "# Hasil Uji Malam Ini — Perbandingan Volume Voxel vs ABC/2",
        "",
        f"- **Sumber Data**: {source_label}",
        f"- **Jumlah Pasien**: {len(rows)}",
        "",
        "| Pasien | Spacing (mm) | Voxel (mL) | ABC/2 (mL) | A × B × C (cm) | Selisih (mL) | Selisih (%) | Midline Shift (mm) |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['patient_id']} | {r['spacing_mm']} | {r['voxel_ml']:.2f} | "
            f"{r['abc2_ml']:.2f} | {r['a_cm']:.1f}×{r['b_cm']:.1f}×{r['c_cm']:.1f} | "
            f"{r['diff_ml']:.2f} | {r['diff_pct']:.1f}% | {r['mls_mm']:.1f} |"
        )
    lines.extend(
        [
            "",
            "- **Mesh Wireframe**: `outputs/benchmarks/sample_wireframe.png`",
            "- **Model 3D Marching Cubes**: `outputs/benchmarks/sample_clot.glb` & `sample_clot.obj`",
        ]
    )
    md_text = "\n".join(lines)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text + "\n")
    return md_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--synthetic", action="store_true")
    a = p.parse_args()
    run_benchmark(data_dir=a.data_dir, count=a.count, force_synthetic=a.synthetic)
