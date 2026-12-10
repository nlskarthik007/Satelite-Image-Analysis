"""Siamese U-Net model definition for bi-temporal satellite change detection."""

import torch
import torch.nn as nn


class SiameseUNet(nn.Module):
    """Siamese U-Net architecture for bi-temporal change detection."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1) -> None:
        """Initialize SiameseUNet."""
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        """Forward pass taking pre-change (t1) and post-change (t2) image tensors."""
        raise NotImplementedError("SiameseUNet.forward is not implemented yet.")
