"""Arsitektur 2.5D Multi-Window U-Net dengan MC-Dropout (adaptasi dari ethancdr/CheeseHack)."""

from __future__ import annotations

import inspect
from pathlib import Path


def build_unet_model(in_channels: int = 3, out_channels: int = 5, base_features: int = 32):
    """Bangun model PyTorch U-Net 2.5D secara lazy agar runtime CPU/ONNX tidak wajib PyTorch."""
    import torch
    import torch.nn as nn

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


def export_model_to_onnx(checkpoint_path: Path, onnx_path: Path, image_size: int = 256) -> Path:
    """Ekspor bobot PyTorch (.pth) ke model ONNX ringan untuk runtime RSUD."""
    import torch

    model = build_unet_model()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["ct_windows"],
        output_names=["logits"],
        dynamic_axes={"ct_windows": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    return onnx_path
