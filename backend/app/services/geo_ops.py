"""Geospatial utilities for CRS verification, registration error, and GeoJSON vectorization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pyproj import Geod
import rasterio
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from rasterio.warp import transform_geom
from shapely.geometry import shape

_GEOD = Geod(ellps="WGS84")
_RASTER_EXTS = {".tif", ".tiff"}


def check_crs_match(t1_path: str | Path, t2_path: str | Path) -> bool:
    """Verify that two imagery files share a compatible Coordinate Reference System."""
    p1, p2 = Path(t1_path), Path(t2_path)
    if not p1.is_file():
        raise FileNotFoundError(f"Before image not found: {p1}")
    if not p2.is_file():
        raise FileNotFoundError(f"After image not found: {p2}")

    is_tif1 = p1.suffix.lower() in _RASTER_EXTS
    is_tif2 = p2.suffix.lower() in _RASTER_EXTS

    if is_tif1 and is_tif2:
        with rasterio.open(p1) as src1, rasterio.open(p2) as src2:
            if src1.crs is None or src2.crs is None:
                return src1.crs == src2.crs
            return src1.crs == src2.crs

    if not is_tif1 and not is_tif2:
        # Both are standard PNG/JPEG previews cropped to the same grid.
        return True

    return False


def _load_grayscale_float32(image_path: str | Path) -> np.ndarray:
    """Load an image as a float32 grayscale array, raising a clear error if unreadable."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read image file (unsupported or corrupted): {path}")
    return image.astype(np.float32)


def compute_registration_error(img_a_path: str | Path, img_b_path: str | Path) -> float:
    """Estimate spatial registration error (in pixels) via phase correlation."""
    img_a = _load_grayscale_float32(img_a_path)
    img_b = _load_grayscale_float32(img_b_path)

    height, width = img_a.shape
    if img_b.shape != (height, width):
        img_b = cv2.resize(img_b, (width, height), interpolation=cv2.INTER_LINEAR)

    # Constant/zero-variance images have no spatial phase signal.
    if float(np.std(img_a)) < 1e-3 or float(np.std(img_b)) < 1e-3:
        return 0.0

    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(img_a, img_b, window)
    return float(math.hypot(dx, dy))


def _geodesic_area_sqm(geom_4326: dict[str, Any]) -> float:
    """Compute physical surface area in square meters on WGS84 for an EPSG:4326 geometry."""
    poly = shape(geom_4326)
    area, _ = _GEOD.geometry_area_perimeter(poly)
    return abs(float(area))


def mask_to_geojson(
    mask: Any,
    transform: Any,
    crs: str | None = "EPSG:4326",
    prob_map: np.ndarray | None = None,
    tile_id: str | None = None,
    min_area_sqm: float = 10.0,
    max_features: int = 200,
) -> dict[str, Any]:
    """Convert a binary change mask array into an EPSG:4326 GeoJSON FeatureCollection."""
    binary = np.asarray(mask, dtype=np.uint8)
    if binary.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {binary.shape}.")

    height, width = binary.shape
    if transform is None:
        transform = Affine.identity()

    if not np.any(binary > 0):
        return {"type": "FeatureCollection", "features": []}

    src_crs = crs or "EPSG:4326"
    features: list[dict[str, Any]] = []

    for idx, (raw_geom, val) in enumerate(
        rasterio_shapes(binary, mask=(binary > 0), transform=transform)
    ):
        if int(val) != 1:
            continue

        geom_4326 = (
            transform_geom(src_crs, "EPSG:4326", raw_geom)
            if src_crs.upper() != "EPSG:4326"
            else raw_geom
        )
        area_sqm = round(_geodesic_area_sqm(geom_4326), 2)
        if area_sqm < min_area_sqm:
            continue

        poly_conf: float | None = None
        if prob_map is not None and prob_map.shape == binary.shape:
            # Estimate polygon confidence using rasterized bounding slice.
            coords = geom_4326.get("coordinates", [[]])[0]
            if coords:
                inv = ~transform
                cols_rows = [inv @ (pt[0], pt[1]) for pt in coords]
                xs = [max(0, min(width - 1, int(round(c[0])))) for c in cols_rows]
                ys = [max(0, min(height - 1, int(round(c[1])))) for c in cols_rows]
                x0, x1 = min(xs), max(xs) + 1
                y0, y1 = min(ys), max(ys) + 1
                sub_mask = binary[y0:y1, x0:x1] > 0
                sub_prob = prob_map[y0:y1, x0:x1]
                if np.any(sub_mask):
                    poly_conf = round(float(sub_prob[sub_mask].mean()), 4)

        region_id = f"CHG-{len(features) + 1:02d}"
        features.append(
            {
                "type": "Feature",
                "id": region_id,
                "properties": {
                    "region_id": region_id,
                    "tile_id": tile_id or "unknown",
                    "classification": "structural_change",
                    "area_sqm": area_sqm,
                    "area_sq_m": area_sqm,
                    "confidence": poly_conf if poly_conf is not None else 0.75,
                },
                "geometry": geom_4326,
            }
        )
        if len(features) >= max_features:
            break

    features.sort(key=lambda f: -float(f["properties"]["area_sqm"]))
    return {"type": "FeatureCollection", "features": features}
