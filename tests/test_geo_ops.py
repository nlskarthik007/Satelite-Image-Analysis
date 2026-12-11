"""Tests for geospatial registration error computation."""

import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.services.geo_ops import compute_registration_error

SAMPLE_IMAGE = Path(__file__).resolve().parent / "data" / "sample.jpg"


def _save_shifted_png(src_path: Path, dst_path: Path, dx: float, dy: float) -> Path:
    """Shift an image by (dx, dy) pixels with border replication and save as PNG."""
    image = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
    assert image is not None, f"Failed to load sample image: {src_path}"
    height, width = image.shape[:2]
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    shifted = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REPLICATE,
    )
    ok = cv2.imwrite(str(dst_path), shifted)
    assert ok, f"Failed to write shifted image: {dst_path}"
    return dst_path


def test_identical_images() -> None:
    """Identical images should have near-zero registration error."""
    error = compute_registration_error(str(SAMPLE_IMAGE), str(SAMPLE_IMAGE))
    print(f"\n[identical] registration_error = {error:.6f} px")
    assert isinstance(error, float)
    assert error < 0.1


def test_shift_x_3px(tmp_path: Path) -> None:
    """A 3 px x-shift should yield a registration error between 2.8 and 3.2 px."""
    shifted_path = _save_shifted_png(SAMPLE_IMAGE, tmp_path / "shifted_x3.png", dx=3.0, dy=0.0)
    error = compute_registration_error(str(SAMPLE_IMAGE), str(shifted_path))
    print(f"\n[shift (3, 0)] registration_error = {error:.6f} px")
    assert 2.8 <= error <= 3.2


def test_shift_xy_2_2px(tmp_path: Path) -> None:
    """A (2, 2) px shift should yield a registration error near sqrt(8) ~= 2.83 px."""
    shifted_path = _save_shifted_png(SAMPLE_IMAGE, tmp_path / "shifted_x2_y2.png", dx=2.0, dy=2.0)
    error = compute_registration_error(str(SAMPLE_IMAGE), str(shifted_path))
    expected = math.hypot(2.0, 2.0)
    print(f"\n[shift (2, 2)] registration_error = {error:.6f} px (expected ~{expected:.6f} px)")
    assert abs(error - expected) < 0.2


def test_missing_file_raises(tmp_path: Path) -> None:
    """Missing input file should raise a clear error."""
    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(FileNotFoundError, match="not found"):
        compute_registration_error(str(SAMPLE_IMAGE), str(missing))
    print(f"\n[missing file] raised FileNotFoundError as expected for {missing.name}")
