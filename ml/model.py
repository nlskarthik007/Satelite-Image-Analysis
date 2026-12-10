"""Siamese U-Net model definition for bi-temporal satellite change detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class _DecoderBlock(nn.Module):
    """U-Net decoder block that upsamples, concatenates a skip feature map, and refines."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        merged_channels = in_channels + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(merged_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SiameseUNet(nn.Module):
    """Siamese U-Net architecture with a shared ResNet-18 encoder for change detection."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        pretrained_backbone: bool = False,
    ) -> None:
        """Initialize SiameseUNet.

        Args:
            in_channels: Number of channels in each input image (default 3 for RGB).
            num_classes: Number of output logit channels (default 1 for binary change).
            pretrained_backbone: Whether to initialize the ResNet-18 encoder with
                ImageNet weights. Keep False during inference when loading a trained
                checkpoint so model loading works completely offline.
        """
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.pretrained_backbone = pretrained_backbone

        weights = ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet18(weights=weights)

        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            if pretrained_backbone:
                with torch.no_grad():
                    mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                    new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
            backbone.conv1 = new_conv

        # Shared encoder stages extracting features at 1/2, 1/4, 1/8, 1/16, 1/32 scales.
        self.enc_stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.enc_pool = backbone.maxpool
        self.enc_layer1 = backbone.layer1  # 64 ch, 1/4
        self.enc_layer2 = backbone.layer2  # 128 ch, 1/8
        self.enc_layer3 = backbone.layer3  # 256 ch, 1/16
        self.enc_layer4 = backbone.layer4  # 512 ch, 1/32

        # U-Net decoder operating on multi-scale |f_A - f_B| difference features.
        self.dec4 = _DecoderBlock(in_channels=512, skip_channels=256, out_channels=256)
        self.dec3 = _DecoderBlock(in_channels=256, skip_channels=128, out_channels=128)
        self.dec2 = _DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)
        self.dec1 = _DecoderBlock(in_channels=64, skip_channels=64, out_channels=64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Extract multi-scale feature maps using the shared ResNet-18 backbone."""
        f0 = self.enc_stem(x)              # (B, 64, H/2, W/2)
        f1 = self.enc_layer1(self.enc_pool(f0))  # (B, 64, H/4, W/4)
        f2 = self.enc_layer2(f1)           # (B, 128, H/8, W/8)
        f3 = self.enc_layer3(f2)           # (B, 256, H/16, W/16)
        f4 = self.enc_layer4(f3)           # (B, 512, H/32, W/32)
        return f0, f1, f2, f3, f4

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        """Forward pass taking pre-change (t1) and post-change (t2) image tensors."""
        if t1.ndim != 4 or t2.ndim != 4:
            raise ValueError(
                f"Expected 4D tensors (B, C, H, W), got t1={tuple(t1.shape)}, t2={tuple(t2.shape)}."
            )
        if t1.shape != t2.shape:
            raise ValueError(
                f"Input shapes must match, got t1={tuple(t1.shape)} vs t2={tuple(t2.shape)}."
            )

        feats_a = self._encode(t1)
        feats_b = self._encode(t2)
        d0, d1, d2, d3, d4 = (torch.abs(fa - fb) for fa, fb in zip(feats_a, feats_b))

        x = self.dec4(d4, d3)
        x = self.dec3(x, d2)
        x = self.dec2(x, d1)
        x = self.dec1(x, d0)

        if x.shape[-2:] != t1.shape[-2:]:
            x = F.interpolate(x, size=t1.shape[-2:], mode="bilinear", align_corners=False)

        return self.head(x)
