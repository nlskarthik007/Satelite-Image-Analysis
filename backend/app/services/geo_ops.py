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
            return src1.crs == src2.crs

    if not is_tif1 and not is_tif2:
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


def compute_landcover_indices(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized greenness (vegetation) and brightness (built-up) maps from RGB."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    veg_index = (2.0 * g - r - b) / (r + g + b + 1e-4)
    brightness = (r + g + b) / 3.0
    return veg_index, brightness


def classify_change_pixels(
    mask: np.ndarray,
    img_a: np.ndarray,
    img_b: np.ndarray,
) -> np.ndarray:
    """Classify each changed pixel in mask into: 1=infra, 2=veg_loss, 3=veg_gain, 4=surface."""
    if img_b.shape[:2] != img_a.shape[:2]:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)

    veg_a, bright_a = compute_landcover_indices(img_a)
    veg_b, bright_b = compute_landcover_indices(img_b)
    veg_delta = veg_b - veg_a
    bright_delta = bright_b - bright_a

    changed = mask > 0
    cat_map = np.zeros(mask.shape[:2], dtype=np.uint8)
    cat_map[changed] = 4  # default surface_change

    # 3: Vegetation growth / regrowth
    veg_gain = changed & (veg_delta >= 0.025) & (veg_b > 0.015)
    cat_map[veg_gain] = 3

    # 2: Vegetation loss / clearing
    veg_loss = changed & (veg_a > 0.02) & (veg_delta <= -0.02)
    cat_map[veg_loss] = 2

    # 1: Infrastructure / built-up expansion (high brightness increase or impervious texture)
    infra = changed & (
        ((bright_delta >= 0.02) & (veg_b <= 0.03))
        | ((veg_a > 0.02) & (veg_delta <= -0.02) & (bright_b >= 0.34) & (bright_delta > 0.015))
        | ((veg_a <= 0.02) & (veg_b <= 0.02) & (np.abs(bright_delta) >= 0.04))
    )
    cat_map[infra] = 1
    return cat_map


def _classify_region_slice(
    sub_mask: np.ndarray,
    veg_a_sub: np.ndarray,
    veg_b_sub: np.ndarray,
    bright_a_sub: np.ndarray,
    bright_b_sub: np.ndarray,
) -> tuple[str, str, float, float]:
    """Classify a connected changed region into infrastructure vs vegetation change."""
    va = float(veg_a_sub[sub_mask].mean())
    vb = float(veg_b_sub[sub_mask].mean())
    ba = float(bright_a_sub[sub_mask].mean())
    bb = float(bright_b_sub[sub_mask].mean())
    veg_delta = round(vb - va, 4)
    infra_delta = round((bb - ba) - (vb - va) * 0.5, 4)

    if vb > 0.015 and veg_delta >= 0.025:
        return "vegetation_gain", "Vegetation Growth / Regrowth", veg_delta, infra_delta
    if va > 0.02 and veg_delta <= -0.02:
        if bb >= 0.34 and (bb - ba) > 0.015:
            return "infrastructure", "Infrastructure Expansion (Veg → Built-up)", veg_delta, infra_delta
        return "vegetation_loss", "Vegetation Loss / Clearing", veg_delta, infra_delta
    if (bb - ba) >= 0.018 or (va <= 0.02 and vb <= 0.02 and abs(bb - ba) >= 0.035):
        return "infrastructure", "Infrastructure / Built-up Change", veg_delta, infra_delta
    return "surface_change", "Surface / Land-Cover Change", veg_delta, infra_delta


def mask_to_geojson(
    mask: Any,
    transform: Any,
    crs: str | None = "EPSG:4326",
    prob_map: np.ndarray | None = None,
    tile_id: str | None = None,
    img_a: np.ndarray | None = None,
    img_b: np.ndarray | None = None,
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

    veg_a = veg_b = bright_a = bright_b = None
    if img_a is not None and img_b is not None:
        if img_b.shape[:2] != img_a.shape[:2]:
            img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)
        veg_a, bright_a = compute_landcover_indices(img_a)
        veg_b, bright_b = compute_landcover_indices(img_b)

    src_crs = crs or "EPSG:4326"
    features: list[dict[str, Any]] = []

    for raw_geom, val in rasterio_shapes(binary, mask=(binary > 0), transform=transform):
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
        category = "surface_change"
        classification = "Structural / Surface Change"
        veg_delta = 0.0
        infra_delta = 0.0

        coords = geom_4326.get("coordinates", [[]])[0]
        if coords:
            inv = ~transform
            cols_rows = [inv @ (pt[0], pt[1]) for pt in coords]
            xs = [max(0, min(width - 1, int(round(c[0])))) for c in cols_rows]
            ys = [max(0, min(height - 1, int(round(c[1])))) for c in cols_rows]
            x0, x1 = min(xs), max(xs) + 1
            y0, y1 = min(ys), max(ys) + 1
            sub_mask = binary[y0:y1, x0:x1] > 0

            if np.any(sub_mask):
                if prob_map is not None and prob_map.shape == binary.shape:
                    poly_conf = round(float(prob_map[y0:y1, x0:x1][sub_mask].mean()), 4)
                if veg_a is not None and veg_b is not None and bright_a is not None and bright_b is not None:
                    category, classification, veg_delta, infra_delta = _classify_region_slice(
                        sub_mask,
                        veg_a[y0:y1, x0:x1],
                        veg_b[y0:y1, x0:x1],
                        bright_a[y0:y1, x0:x1],
                        bright_b[y0:y1, x0:x1],
                    )

        region_id = f"CHG-{len(features) + 1:02d}"
        features.append(
            {
                "type": "Feature",
                "id": region_id,
                "properties": {
                    "region_id": region_id,
                    "tile_id": tile_id or "unknown",
                    "category": category,
                    "classification": classification,
                    "veg_delta": veg_delta,
                    "infra_delta": infra_delta,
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
