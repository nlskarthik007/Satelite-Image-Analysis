"""Inference utilities for bi-temporal satellite change detection."""

from pathlib import Path
from typing import Any


def predict_change_mask(
    t1_path: str | Path,
    t2_path: str | Path,
    weights_path: str | Path,
    threshold: float = 0.5,
) -> Any:
    """Run change detection inference on a pair of aligned satellite images."""
    raise NotImplementedError("predict_change_mask is not implemented yet.")
