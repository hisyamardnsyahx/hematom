"""Pelatihan 2.5D Multi-Window HematomUNet pada dataset publik BHSD (192 CT) di Google Colab GPU."""

from __future__ import annotations

import inspect
import json
import math
import random
import subprocess
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# 5 pasien lokal RSUD tetap di-holdout ke validation split agar evaluasi lokal bebas data leakage
HOLDOUT_IDS = {
    "ID_029ebbea_ID_563afa0901",
    "ID_02f779fb_ID_c4d7f33559",
    "ID_041e6601_ID_1fa1d20bba",
    "ID_0492041f_ID_b4fcf2f799",
    "ID_0b10cbee_ID_f91d6a7cd2",
}

DATASET_URL = "https://huggingface.co/datasets/mbhseg/mbhseg25/resolve/main/MBH_Train_2025_voxel-label.zip"
DATA_ROOT = Path("/content/data")
ZIP_PATH = DATA_ROOT / "MBH_Train_2025_voxel-label.zip"
RAW_DIR = DATA_ROOT / "bhsd_raw"
OUT_DIR = Path("/content/outputs")
PTH_PATH = OUT_DIR / "hematom_unet.pth"
ONNX_PATH = OUT_DIR / "hematom_unet.onnx"
METRICS_PATH = OUT_DIR / "training_metrics.json"

IMAGE_SIZE = 256
EPOCHS = 35
BATCH_SIZE = 32
LR = 1e-3
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def remap_bhsd_labels(mask_zyx: np.ndarray) -> np.ndarray:
    """Samakan persis dengan backend/ingestion/nifti_loader.py."""
    remapped = np.zeros_like(mask_zyx, dtype=np.uint8)
    remapped[mask_zyx == 1] = 2  # EDH -> 2
    remapped[mask_zyx == 2] = 1  # IPH -> 1
    remapped[mask_zyx == 3] = 4  # IVH -> 4
    remapped[mask_zyx == 4] = 3  # SAH -> 3
    remapped[mask_zyx == 5] = 3  # SDH -> 3
    return remapped


def canonical_to_zyx(img: nib.Nifti1Image) -> np.ndarray:
    """Samakan persis orientasi RAS -> (Z, Y, X) dengan backend/ingestion/nifti_loader.py."""
    canon = nib.as_closest_canonical(img)
    data_xyz = np.asarray(canon.get_fdata(), dtype=np.float32)
    if data_xyz.ndim == 4:
        data_xyz = data_xyz[..., 0]
    return np.transpose(data_xyz, (2, 1, 0))[:, ::-1, :].copy()


def apply_ct_windows_uint8(hu_zyx: np.ndarray) -> np.ndarray:
    """Preset window Brain (40/80), Subdural (80/200), Bone (600/2800) ke uint8 0..255."""
    specs = ((40.0, 80.0), (80.0, 200.0), (600.0, 2800.0))
    chans = []
    for level, width in specs:
        low = level - width / 2.0
        high = level + width / 2.0
        norm = (np.clip(hu_zyx, low, high) - low) / width
        chans.append(np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8))
    return np.stack(chans, axis=1)  # (Z, 3, Y, X)


def fuse_bhsd_annotations(annots: list[np.ndarray]) -> np.ndarray:
    """Gabungkan multi-anotator secara konsensus >= ceil(n/2) dengan tie-break ke annot_1."""
    if len(annots) == 1:
        return annots[0]
    n = len(annots)
    thresh = (n + 1) // 2
    fg_votes = np.zeros_like(annots[0], dtype=np.int16)
    for a in annots:
        fg_votes += (a > 0).astype(np.int16)
    fg_mask = fg_votes >= thresh

    scores = np.zeros((4, *annots[0].shape), dtype=np.float32)
    for idx, a in enumerate(annots):
        weight = 1.05 if idx == 0 else 1.0
        for cls in (1, 2, 3, 4):
            scores[cls - 1] += (a == cls).astype(np.float32) * weight
    best_cls = (np.argmax(scores, axis=0) + 1).astype(np.uint8)
    return np.where(fg_mask, best_cls, 0).astype(np.uint8)


def build_unet_model(in_channels: int = 3, out_channels: int = 5, base_features: int = 32) -> nn.Module:
    """Arsitektur identik 1:1 dengan backend/segmentation/unet.py."""

    class DoubleConv(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
            super().__init__()
            layers: list[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
            if dropout_p > 0.0:
                layers.append(nn.Dropout2d(p=dropout_p))
            layers.extend(
                [
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            self.block = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class HematomUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            f = base_features
            self.enc1 = DoubleConv(in_channels, f)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = DoubleConv(f, f * 2)
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = DoubleConv(f * 2, f * 4, dropout_p=0.1)
            self.pool3 = nn.MaxPool2d(2)
            self.bottleneck = DoubleConv(f * 4, f * 8, dropout_p=0.15)

            self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
            self.dec3 = DoubleConv(f * 8, f * 4, dropout_p=0.1)
            self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
            self.dec2 = DoubleConv(f * 4, f * 2)
            self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
            self.dec1 = DoubleConv(f * 2, f)
            self.head = nn.Conv2d(f, out_channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            e3 = self.enc3(self.pool2(e2))
            b = self.bottleneck(self.pool3(e3))

            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    return HematomUNet()


class SliceMemDataset(Dataset):
    def __init__(self, images: list[np.ndarray], masks: list[np.ndarray]) -> None:
        self.images = images
        self.masks = masks

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.images[idx]), torch.from_numpy(self.masks[idx].astype(np.int64))


@torch.no_grad()
def augment_batch_cuda(xb: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Augmentasi batch cepat di GPU: flip horizontal, rotasi/skala ringan, dan jitter intensitas."""
    bsz, _, h, w = xb.shape
    device = xb.device

    flip_mask = torch.rand(bsz, device=device) < 0.5
    if flip_mask.any():
        xb[flip_mask] = torch.flip(xb[flip_mask], dims=[-1])
        yb[flip_mask] = torch.flip(yb[flip_mask], dims=[-1])

    angles = (torch.rand(bsz, device=device) * 30.0 - 15.0) * (math.pi / 180.0)
    scales = torch.rand(bsz, device=device) * 0.20 + 0.90
    tx = torch.rand(bsz, device=device) * 0.08 - 0.04
    ty = torch.rand(bsz, device=device) * 0.08 - 0.04

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((bsz, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(bsz, 3, h, w), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    yb = (
        F.grid_sample(yb.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
        .squeeze(1)
        .long()
    )

    jitter = (torch.rand(bsz, 3, 1, 1, device=device) - 0.5) * 0.06
    xb = torch.clamp(xb + jitter, 0.0, 1.0)
    return xb, yb


def compute_loss(logits: torch.Tensor, target: torch.Tensor, ce_criterion: nn.Module) -> torch.Tensor:
    ce = ce_criterion(logits, target)
    probs = F.softmax(logits, dim=1)
    eps = 1e-5

    # Soft Dice multi-kelas untuk kelas perdarahan 1..4
    class_dices = []
    for cls in (1, 2, 3, 4):
        p = probs[:, cls]
        t = (target == cls).float()
        if t.sum() > 0 or p.sum() > 1.0:
            inter = (p * t).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
            dice = ((2.0 * inter + eps) / (denom + eps)).mean()
            class_dices.append(1.0 - dice)
    mc_dice_loss = torch.stack(class_dices).mean() if class_dices else logits.new_tensor(0.0)

    # Soft Dice biner seluruh area perdarahan (foreground > 0)
    p_fg = probs[:, 1:5].sum(dim=1)
    t_fg = (target > 0).float()
    fg_inter = (p_fg * t_fg).sum()
    fg_denom = p_fg.sum() + t_fg.sum()
    fg_dice_loss = 1.0 - (2.0 * fg_inter + eps) / (fg_denom + eps)

    return 0.45 * ce + 0.35 * mc_dice_loss + 0.20 * fg_dice_loss


def ensure_dataset_downloaded() -> list[Path]:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ZIP_PATH.exists() or ZIP_PATH.stat().st_size < 1_000_000_000:
        print(f"Mengunduh dataset BHSD penuh dari HuggingFace -> {ZIP_PATH}", flush=True)
        subprocess.run(
            ["curl", "-fSL", "-C", "-", "--retry", "3", "-o", str(ZIP_PATH), DATASET_URL],
            check=True,
        )
    print(f"Ukuran ZIP: {ZIP_PATH.stat().st_size / (1024 * 1024):.1f} MB", flush=True)

    existing_imgs = list(RAW_DIR.rglob("image.nii.gz")) if RAW_DIR.exists() else []
    if len(existing_imgs) < 180:
        print(f"Mengekstrak arsip ZIP ke {RAW_DIR}...", flush=True)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(RAW_DIR)
        existing_imgs = list(RAW_DIR.rglob("image.nii.gz"))

    patient_dirs = sorted({p.parent for p in existing_imgs if list(p.parent.glob("label_annot_*.nii.gz"))})
    print(f"Ditemukan {len(patient_dirs)} folder pasien CT berlabel di {RAW_DIR}", flush=True)
    return patient_dirs


def prepare_splits(patient_dirs: list[Path]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], dict]:
    holdout_dirs = [d for d in patient_dirs if d.name in HOLDOUT_IDS]
    other_dirs = [d for d in patient_dirs if d.name not in HOLDOUT_IDS]
    rng = random.Random(SEED)
    rng.shuffle(other_dirs)

    extra_val_count = max(20, int(round(0.15 * len(patient_dirs))) - len(holdout_dirs))
    val_dirs = holdout_dirs + other_dirs[:extra_val_count]
    train_dirs = other_dirs[extra_val_count:]
    val_names = {d.name for d in val_dirs}

    train_x, train_y = [], []
    val_x, val_y = [], []
    skipped = 0

    t0 = time.time()
    for idx, pdir in enumerate(patient_dirs, start=1):
        img_path = pdir / "image.nii.gz"
        annot_paths = sorted(pdir.glob("label_annot_*.nii.gz"))
        try:
            hu_zyx = canonical_to_zyx(nib.load(str(img_path)))
            annots = []
            for ap in annot_paths:
                raw_m = canonical_to_zyx(nib.load(str(ap)))
                if raw_m.shape != hu_zyx.shape:
                    continue
                annots.append(remap_bhsd_labels(np.rint(raw_m).astype(np.uint8)))
            if not annots:
                skipped += 1
                continue
            mask_zyx = fuse_bhsd_annotations(annots)
            win_u8 = apply_ct_windows_uint8(hu_zyx)  # (Z, 3, Y, X)

            # Resize cepat di CPU pakai torch tensor sebelum simpan ringkas di RAM
            x_t = torch.from_numpy(win_u8).float()
            x_256 = F.interpolate(x_t, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            x_256_u8 = torch.clamp(x_256, 0.0, 255.0).byte().numpy()

            y_t = torch.from_numpy(mask_zyx).unsqueeze(1).float()
            y_256 = F.interpolate(y_t, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest").squeeze(1).byte().numpy()

            is_val = pdir.name in val_names
            for z in range(x_256_u8.shape[0]):
                has_fg = bool(y_256[z].any())
                if is_val:
                    val_x.append(x_256_u8[z])
                    val_y.append(y_256[z])
                else:
                    if has_fg or (z % 2 == 0):
                        train_x.append(x_256_u8[z])
                        train_y.append(y_256[z])
        except Exception as exc:
            skipped += 1
            print(f"Lewati {pdir.name}: {exc}", flush=True)

        if idx % 10 == 0 or idx == len(patient_dirs):
            print(f"Pra-pemrosesan {idx}/{len(patient_dirs)} pasien ({time.time() - t0:.1f} dtk)", flush=True)

    meta = {
        "total_patients": len(patient_dirs),
        "skipped_patients": skipped,
        "train_patients": len(train_dirs),
        "val_patients": len(val_dirs),
        "holdout_present": sorted(d.name for d in holdout_dirs),
        "train_slices": len(train_x),
        "val_slices": len(val_x),
    }
    print(f"Dataset siap: {meta}", flush=True)
    return train_x, train_y, val_x, val_y, meta


def main() -> None:
    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA tidak terdeteksi di sesi Colab ini. Pastikan sesi dibuat dengan --gpu T4.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU aktif: {gpu_name} | PyTorch {torch.__version__}", flush=True)

    patient_dirs = ensure_dataset_downloaded()
    train_x, train_y, val_x, val_y, split_meta = prepare_splits(patient_dirs)

    train_loader = DataLoader(
        SliceMemDataset(train_x, train_y),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        pin_memory=True,
    )
    val_loader = DataLoader(
        SliceMemDataset(val_x, val_y),
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
    )

    model = build_unet_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    class_weights = torch.tensor([0.15, 2.5, 3.0, 2.5, 3.0], device=device, dtype=torch.float32)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda")

    best_fg_dice = -1.0
    best_epoch = 0
    best_per_class: dict[str, float] = {}
    history = []
    t_train_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        n_train = 0

        for xb_u8, yb in train_loader:
            xb = xb_u8.to(device, non_blocking=True).float() / 255.0
            yb = yb.to(device, non_blocking=True)
            xb, yb = augment_batch_cuda(xb, yb)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(xb)
                loss = compute_loss(logits, yb, ce_criterion)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += float(loss.item()) * xb.size(0)
            n_train += xb.size(0)

        scheduler.step()

        # Evaluasi validation Dice menyeluruh pada seluruh irisan pasien holdout + val
        model.eval()
        fg_inter = 0.0
        fg_union = 0.0
        cls_inter = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        cls_union = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

        with torch.no_grad():
            for xb_u8, yb in val_loader:
                xb = xb_u8.to(device, non_blocking=True).float() / 255.0
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    preds = torch.argmax(model(xb), dim=1)

                p_fg = preds > 0
                t_fg = yb > 0
                fg_inter += float((p_fg & t_fg).sum().item())
                fg_union += float(p_fg.sum().item() + t_fg.sum().item())

                for cls in (1, 2, 3, 4):
                    pc = preds == cls
                    tc = yb == cls
                    cls_inter[cls] += float((pc & tc).sum().item())
                    cls_union[cls] += float(pc.sum().item() + tc.sum().item())

        fg_dice = (2.0 * fg_inter + 1e-6) / (fg_union + 1e-6)
        class_names = {1: "iph", 2: "edh", 3: "sdh", 4: "ivh"}
        per_class = {
            cname: round((2.0 * cls_inter[cid] + 1e-6) / (cls_union[cid] + 1e-6), 4)
            for cid, cname in class_names.items()
        }
        avg_loss = train_loss / max(n_train, 1)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_fg_dice": round(fg_dice, 4), **per_class})

        mark = ""
        if fg_dice > best_fg_dice:
            best_fg_dice = fg_dice
            best_epoch = epoch
            best_per_class = per_class
            torch.save(model.state_dict(), PTH_PATH)
            mark = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | val_fg_dice={fg_dice:.4f} "
            f"(IPH={per_class['iph']:.3f}, EDH={per_class['edh']:.3f}, SDH={per_class['sdh']:.3f}, IVH={per_class['ivh']:.3f}){mark}",
            flush=True,
        )

    train_secs = round(time.time() - t_train_start, 1)
    print(f"Pelatihan selesai dalam {train_secs}s. Best val_fg_dice={best_fg_dice:.4f} di epoch {best_epoch}.", flush=True)

    # Ekspor checkpoint terbaik ke single-file ONNX
    cpu_model = build_unet_model().cpu()
    cpu_model.load_state_dict(torch.load(PTH_PATH, map_location="cpu", weights_only=True))
    cpu_model.eval()

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    export_kwargs = dict(
        input_names=["ct_windows"],
        output_names=["logits"],
        dynamic_axes={"ct_windows": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(cpu_model, dummy, str(ONNX_PATH), **export_kwargs)
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)

    # Verifikasi paritas ONNX Runtime vs PyTorch
    test_x = torch.rand(4, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    with torch.no_grad():
        pt_out = cpu_model(test_x).numpy()
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"ct_windows": test_x.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    if not np.isfinite(ort_out).all() or ort_out.shape != (4, 5, IMAGE_SIZE, IMAGE_SIZE) or max_abs_diff > 1e-3:
        raise RuntimeError(f"Verifikasi ONNX gagal: shape={ort_out.shape}, max_abs_diff={max_abs_diff}")

    metrics = {
        "dataset": "mbhseg/mbhseg25 (BHSD)",
        "gpu": gpu_name,
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "split": split_meta,
        "best_epoch": best_epoch,
        "best_val_fg_dice": round(best_fg_dice, 4),
        "best_per_class_dice": best_per_class,
        "train_duration_sec": train_secs,
        "onnx_bytes": ONNX_PATH.stat().st_size,
        "onnx_max_abs_diff": max_abs_diff,
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"ONNX terverifikasi: {ONNX_PATH} ({metrics['onnx_bytes'] / (1024 * 1024):.2f} MB), diff={max_abs_diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
