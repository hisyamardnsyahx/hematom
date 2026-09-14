"""Skrip pelatihan 2.5D Multi-Window U-Net di GPU RTX 4050 pada CT-ICH / BHSD NIfTI."""

from __future__ import annotations

from pathlib import Path

from backend.config import MODEL_DIR, ONNX_MODEL_PATH


def run_training(
    *,
    data_dir: str,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 3e-4,
    image_size: int = 256,
) -> Path:
    """Latih HematomUNet pada folder ct_scans/ dan masks/ lalu ekspor ke ONNX."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch tidak terpasang. Jalankan `uv sync --extra train` untuk melatih model."
        ) from exc

    import numpy as np
    from backend.ingestion.nifti_loader import load_nifti_volume
    from backend.segmentation.unet import build_unet_model, export_model_to_onnx
    from backend.segmentation.windowing import apply_ct_windows

    root = Path(data_dir)
    ct_dir = root / "ct_scans"
    mask_dir = root / "masks"
    if not ct_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f"Harus ada subfolder ct_scans/ dan masks/ di {root}")

    ct_files = sorted(list(ct_dir.glob("*.nii*")))
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    for ct_f in ct_files:
        mask_f = mask_dir / ct_f.name
        if not mask_f.exists():
            continue
        vol = load_nifti_volume(ct_f, mask_f)
        wins = apply_ct_windows(vol.hu_zyx)
        gt = vol.ground_truth_mask_zyx
        if gt is None:
            continue
        for z in range(wins.shape[0]):
            if gt[z].sum() > 0 or (z % 4 == 0):
                samples.append((wins[z], gt[z].astype(np.int64)))

    if not samples:
        raise RuntimeError("Tidak ada pasangan irisan CT dan mask ditemukan.")

    class SliceDataset(Dataset):
        def __len__(self) -> int:
            return len(samples)

        def __getitem__(self, idx: int):
            x_np, y_np = samples[idx]
            x_t = torch.from_numpy(x_np).unsqueeze(0)
            y_t = torch.from_numpy(y_np).unsqueeze(0).unsqueeze(0).float()
            x_r = F.interpolate(x_t, size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
            y_r = F.interpolate(y_t, size=(image_size, image_size), mode="nearest").squeeze(0).squeeze(0).long()
            return x_r, torch.clamp(y_r, 0, 4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(SliceDataset(), batch_size=batch_size, shuffle=True)
    model = build_unet_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_loss = float("inf")
    ckpt_path = MODEL_DIR / "hematom_unet.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * xb.size(0)

        avg_loss = total_loss / len(samples)
        print(f"Epoch {epoch}/{epochs} — loss={avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), ckpt_path)

    export_model_to_onnx(ckpt_path, ONNX_MODEL_PATH, image_size=image_size)
    print(f"Model diekspor ke {ONNX_MODEL_PATH}")
    return ONNX_MODEL_PATH
