"""Geospatial utility stubs for CRS checks, registration, and GeoJSON export."""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def check_crs_match(t1_path: str | Path, t2_path: str | Path) -> bool:
    """Verify that two raster datasets share a compatible Coordinate Reference System."""
    raise NotImplementedError("check_crs_match is not implemented yet.")


def _load_grayscale_float32(image_path: str | Path) -> np.ndarray:
    """Load an image as a float32 grayscale array, raising a clear error if unreadable."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read image file (unsupported or corrupted): {path}")
    return image.astype(np.float32)


def compute_registration_error(img_a_path: str, img_b_path: str) -> float:
    """Estimate spatial registration error (in pixels) via phase correlation."""
    img_a = _load_grayscale_float32(img_a_path)
    img_b = _load_grayscale_float32(img_b_path)

    height, width = img_a.shape
    if img_b.shape != (height, width):
        img_b = cv2.resize(img_b, (width, height), interpolation=cv2.INTER_LINEAR)

    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(img_a, img_b, window)
    return float(math.hypot(dx, dy))


def mask_to_geojson(mask: Any, transform: Any, crs: str | None = None) -> dict[str, Any]:
    """Convert a binary change mask array into a GeoJSON FeatureCollection."""
    raise NotImplementedError("mask_to_geojson is not implemented yet.")
