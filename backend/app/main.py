"""FastAPI backend server, static preview serving, and API orchestration for sat_TS."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageDraw
from pyproj import Geod
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import from_bounds as rasterio_from_bounds

from backend.app.schemas import (
    ComparisonRequest,
    ComparisonResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    TileFetchRequest,
    TileFetchResponse,
)
from backend.app.services import geo_ops, search_service, stac_fetcher
from ml import infer_cd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PREVIEWS_DIR = DATA_DIR / "previews"
OUTPUTS_DIR = DATA_DIR / "outputs"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "siamese_unet.pth"
FAISS_INDEX_PATH = DATA_DIR / "remoteclip.faiss"
STAC_MANIFEST_PATH = PREVIEWS_DIR / "stac_tiles.json"

MAX_REGISTRATION_ERROR_PX = 5.0
TILE_IMAGE_SIZE = (256, 256)

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Deterministic Day-1 tile catalog used until Member 1 & Member 2 branches merge.
_MOCK_CATALOG: list[dict[str, Any]] = [
    {
        "tile_id": "tile_01",
        "comparison_id": "cmp_001",
        "scene_a_id": "scene_01_A",
        "scene_b_id": "scene_01_B",
        "description": "built-up areas urban expansion residential blocks roads",
        "acquisition_date": "2024-03-15",
        "cloud_cover": 2.4,
        "bbox": [77.5800, 12.9600, 77.6000, 12.9800],
        "registration_error_px": 0.38,
        "changed_area_sqm": 1420.5,
        "confidence": 0.87,
        "searchable": True,
        "base_color": (52, 78, 65),
        "change_rect": (128, 72, 208, 152),
    },
    {
        "tile_id": "tile_02",
        "comparison_id": "cmp_002",
        "scene_a_id": "scene_02_A",
        "scene_b_id": "scene_02_B",
        "description": "built-up areas commercial warehouse construction industrial zone",
        "acquisition_date": "2024-05-22",
        "cloud_cover": 4.1,
        "bbox": [77.6000, 12.9600, 77.6200, 12.9800],
        "registration_error_px": 0.52,
        "changed_area_sqm": 2180.0,
        "confidence": 0.91,
        "searchable": True,
        "base_color": (68, 74, 82),
        "change_rect": (48, 110, 144, 198),
    },
    {
        "tile_id": "tile_03",
        "comparison_id": "cmp_003",
        "scene_a_id": "scene_03_A",
        "scene_b_id": "scene_03_B",
        "description": "dense vegetation forest canopy clearing agriculture border",
        "acquisition_date": "2024-07-10",
        "cloud_cover": 1.2,
        "bbox": [77.5400, 12.9200, 77.5600, 12.9400],
        "registration_error_px": 0.29,
        "changed_area_sqm": 3640.2,
        "confidence": 0.84,
        "searchable": True,
        "base_color": (34, 85, 48),
        "change_rect": (72, 56, 176, 148),
    },
    {
        "tile_id": "tile_04",
        "comparison_id": "cmp_004",
        "scene_a_id": "scene_04_A",
        "scene_b_id": "scene_04_B",
        "description": "coastal port infrastructure harbor dock containers built-up areas",
        "acquisition_date": "2024-09-04",
        "cloud_cover": 6.8,
        "bbox": [80.2800, 13.0800, 80.3000, 13.1000],
        "registration_error_px": 0.64,
        "changed_area_sqm": 980.4,
        "confidence": 0.82,
        "searchable": True,
        "base_color": (42, 68, 96),
        "change_rect": (96, 96, 184, 168),
    },
    {
        "tile_id": "tile_05",
        "comparison_id": "cmp_005",
        "scene_a_id": "scene_05_A",
        "scene_b_id": "scene_05_B",
        "description": "solar farm barren land arid terrain highway corridor",
        "acquisition_date": "2024-11-18",
        "cloud_cover": 0.5,
        "bbox": [77.6200, 12.9800, 77.6400, 13.0000],
        "registration_error_px": 0.41,
        "changed_area_sqm": 4890.0,
        "confidence": 0.93,
        "searchable": True,
        "base_color": (108, 92, 72),
        "change_rect": (60, 64, 192, 172),
    },
    {
        "tile_id": "tile_misaligned",
        "comparison_id": "cmp_misaligned",
        "scene_a_id": "scene_misaligned_A",
        "scene_b_id": "scene_misaligned_B",
        "description": "misaligned test pair exceeding registration threshold",
        "acquisition_date": "2024-12-01",
        "cloud_cover": 3.0,
        "bbox": [77.5600, 12.9400, 77.5800, 12.9600],
        "registration_error_px": 6.42,
        "changed_area_sqm": 0.0,
        "confidence": 0.0,
        "searchable": False,
        "base_color": (70, 70, 70),
        "change_rect": (80, 80, 160, 160),
    },
]

_TILE_BY_ID: dict[str, dict[str, Any]] = {entry["tile_id"]: entry for entry in _MOCK_CATALOG}
_TILE_BY_PAIR: dict[tuple[str, str], dict[str, Any]] = {
    (entry["scene_a_id"], entry["scene_b_id"]): entry for entry in _MOCK_CATALOG
}
_STAC_TILES: dict[str, dict[str, Any]] = stac_fetcher.load_stac_manifest(STAC_MANIFEST_PATH)
_INDEXED_TILES: dict[str, dict[str, Any]] = {}


def _ensure_static_directories() -> None:
    """Create required data subdirectories for static preview and mask serving."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_mock_tile_previews(tile: dict[str, Any]) -> tuple[str, str]:
    """Generate deterministic Before/After preview PNGs on disk if missing."""
    _ensure_static_directories()
    tile_id = tile["tile_id"]
    before_path = PREVIEWS_DIR / f"{tile_id}_A.png"
    after_path = PREVIEWS_DIR / f"{tile_id}_B.png"
    base_rgb: tuple[int, int, int] = tile["base_color"]
    rx1, ry1, rx2, ry2 = tile["change_rect"]

    if not before_path.exists():
        img_a = Image.new("RGB", TILE_IMAGE_SIZE, base_rgb)
        draw_a = ImageDraw.Draw(img_a)
        for offset in range(32, 256, 48):
            draw_a.line([(0, offset), (256, offset)], fill=(120, 128, 120), width=2)
            draw_a.line([(offset, 0), (offset, 256)], fill=(110, 118, 110), width=2)
        draw_a.rectangle((24, 28, 84, 88), fill=(175, 170, 160))
        img_a.save(before_path, format="PNG")

    if not after_path.exists():
        img_b = Image.open(before_path).convert("RGB")
        draw_b = ImageDraw.Draw(img_b)
        draw_b.rectangle((rx1, ry1, rx2, ry2), fill=(215, 210, 198), outline=(245, 245, 240), width=2)
        img_b.save(after_path, format="PNG")

    return f"/static/previews/{tile_id}_A.png", f"/static/previews/{tile_id}_B.png"


def _ensure_mock_mask_png(tile: dict[str, Any], comparison_id: str) -> str:
    """Generate a deterministic binary change mask PNG in data/outputs/ if missing."""
    _ensure_static_directories()
    mask_path = OUTPUTS_DIR / f"{comparison_id}_mask.png"
    if not mask_path.exists():
        rx1, ry1, rx2, ry2 = tile["change_rect"]
        mask = Image.new("RGBA", TILE_IMAGE_SIZE, (0, 0, 0, 0))
        draw = ImageDraw.Draw(mask)
        draw.rectangle((rx1, ry1, rx2, ry2), fill=(239, 68, 68, 170), outline=(254, 202, 202, 255), width=2)
        mask.save(mask_path, format="PNG")
    return f"/static/outputs/{comparison_id}_mask.png"


def _save_binary_mask_png(binary_mask: np.ndarray, comparison_id: str) -> str:
    """Render a 2D {0, 1} mask array into a transparent red RGBA overlay PNG."""
    _ensure_static_directories()
    mask_path = OUTPUTS_DIR / f"{comparison_id}_mask.png"
    h, w = binary_mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    changed = binary_mask > 0
    rgba[changed] = [239, 68, 68, 170]
    Image.fromarray(rgba, mode="RGBA").save(mask_path, format="PNG")
    return f"/static/outputs/{comparison_id}_mask.png"


def _estimate_pixel_area_sqm(bbox: list[float], size: int = 256) -> float:
    """Estimate ground area (m^2) per pixel for a square tile in EPSG:4326."""
    min_lon, min_lat, max_lon, max_lat = bbox
    geod = Geod(ellps="WGS84")
    mid_lat = (min_lat + max_lat) / 2.0
    mid_lon = (min_lon + max_lon) / 2.0
    _, _, width_m = geod.inv(min_lon, mid_lat, max_lon, mid_lat)
    _, _, height_m = geod.inv(mid_lon, min_lat, mid_lon, max_lat)
    return max(0.0, (abs(width_m) * abs(height_m)) / float(size * size))


def _fallback_rgb_change_mask(
    t1_path: Path,
    t2_path: Path,
    threshold: float,
) -> tuple[np.ndarray, float]:
    """Compute a lightweight RGB-difference mask on real STAC images when weights are absent."""
    img_a = np.asarray(Image.open(t1_path).convert("RGB"), dtype=np.float32) / 255.0
    img_b = np.asarray(Image.open(t2_path).convert("RGB"), dtype=np.float32) / 255.0
    diff = np.linalg.norm(img_b - img_a, axis=-1) / np.sqrt(3.0)
    cutoff = max(0.08, min(0.65, threshold * 0.45))
    binary_mask = (diff >= cutoff).astype(np.uint8)
    changed_vals = diff[binary_mask == 1]
    confidence = float(np.clip(changed_vals.mean() * 1.8, 0.0, 0.99)) if changed_vals.size > 0 else 0.0
    return binary_mask, round(confidence, 4)


def _mask_array_to_geojson(
    binary_mask: np.ndarray,
    bbox: list[float],
    confidence: float,
    tile_id: str,
) -> dict[str, Any]:
    """Vectorize a 2D binary mask into an EPSG:4326 GeoJSON FeatureCollection."""
    h, w = binary_mask.shape[:2]
    transform = rasterio_from_bounds(*bbox, width=w, height=h)
    pixel_area = _estimate_pixel_area_sqm(bbox, size=w)
    features: list[dict[str, Any]] = []

    for geom, val in rasterio_shapes(binary_mask.astype(np.uint8), mask=(binary_mask > 0), transform=transform):
        if int(val) != 1:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "tile_id": tile_id,
                    "confidence": confidence,
                    "pixel_area_sqm": round(pixel_area, 2),
                },
                "geometry": geom,
            }
        )
        if len(features) >= 250:
            break

    return {"type": "FeatureCollection", "features": features}


def _bboxes_intersect(box_a: list[float], box_b: list[float]) -> bool:
    """Return True when two [min_lon, min_lat, max_lon, max_lat] boxes overlap."""
    return (
        box_a[2] >= box_b[0]
        and box_a[0] <= box_b[2]
        and box_a[3] >= box_b[1]
        and box_a[1] <= box_b[3]
    )


def _build_mock_geojson(tile: dict[str, Any]) -> dict[str, Any]:
    """Build a valid EPSG:4326 GeoJSON FeatureCollection for a tile's mock change region."""
    min_lon, min_lat, max_lon, max_lat = tile["bbox"]
    rx1, ry1, rx2, ry2 = tile["change_rect"]
    w, h = TILE_IMAGE_SIZE
    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat

    p_min_lon = round(min_lon + (rx1 / w) * lon_span, 6)
    p_max_lon = round(min_lon + (rx2 / w) * lon_span, 6)
    p_max_lat = round(max_lat - (ry1 / h) * lat_span, 6)
    p_min_lat = round(max_lat - (ry2 / h) * lat_span, 6)

    ring = [
        [p_min_lon, p_min_lat],
        [p_max_lon, p_min_lat],
        [p_max_lon, p_max_lat],
        [p_min_lon, p_max_lat],
        [p_min_lon, p_min_lat],
    ]
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "tile_id": tile["tile_id"],
                    "area_sqm": tile["changed_area_sqm"],
                    "confidence": tile["confidence"],
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        ],
    }


def _score_mock_tile(query_tokens: set[str], tile: dict[str, Any], idx: int) -> float:
    """Compute a deterministic similarity score in [0, 1] for a mock tile."""
    text_tokens = set(tile["description"].lower().split())
    overlap = len(query_tokens & text_tokens)
    base_score = 0.62 - (idx * 0.04)
    boost = min(0.32, overlap * 0.14)
    return round(min(0.99, base_score + boost), 4)


def _mock_search(request: SearchRequest) -> list[SearchResult]:
    """Return deterministic ranked tiles (including fetched STAC tiles) matching filters."""
    query_tokens = set(request.query.lower().split())
    scored: list[tuple[float, dict[str, Any]]] = []

    for stac_tile in _STAC_TILES.values():
        if request.bbox is not None and not _bboxes_intersect(stac_tile["bbox"], request.bbox):
            continue
        acq_date = stac_tile.get("acquisition_date", "")
        if request.date_from and acq_date and acq_date < request.date_from:
            continue
        if request.date_to and acq_date and acq_date > request.date_to:
            continue
        stac_tokens = {stac_tile["tile_id"].lower(), "stac", "sentinel", "satellite", "scene"}
        stac_score = 0.96 if (query_tokens & stac_tokens) else 0.88
        scored.append((stac_score, stac_tile))

    for idx, tile in enumerate(_MOCK_CATALOG):
        if not tile["searchable"]:
            continue
        if request.bbox is not None and not _bboxes_intersect(tile["bbox"], request.bbox):
            continue
        acq_date = tile["acquisition_date"]
        if request.date_from and acq_date < request.date_from:
            continue
        if request.date_to and acq_date > request.date_to:
            continue
        scored.append((_score_mock_tile(query_tokens, tile, idx), tile))

    scored.sort(key=lambda item: (-item[0], item[1]["tile_id"]))
    results: list[SearchResult] = []
    for score, tile in scored:
        if len(results) >= request.top_k:
            break
        if tile.get("source") == "earth-search-stac":
            before_url = tile["before_image_url"]
            after_url = tile["after_image_url"]
            for scene_id, acq_key, img_url, label in (
                (tile["scene_a_id"], "acquisition_date_a", before_url, "Before"),
                (tile["scene_b_id"], "acquisition_date_b", after_url, "After"),
            ):
                if len(results) >= request.top_k:
                    break
                acq = tile.get(acq_key, tile["acquisition_date"])
                results.append(
                    SearchResult(
                        tile_id=scene_id,
                        score=score,
                        acquisition_date=acq,
                        cloud_cover=tile["cloud_cover"],
                        bbox=tile["bbox"],
                        preview_url=img_url,
                        before_image_url=before_url,
                        after_image_url=after_url,
                        metadata={
                            "scene_a_id": tile["scene_a_id"],
                            "scene_b_id": tile["scene_b_id"],
                            "location_key": tile["tile_id"],
                            "location_name": f"{tile['tile_id']} ({label})",
                            "sensor": "Sentinel-2 L2A (STAC)",
                            "acquisition_date": acq,
                            "cloud_cover_pct": tile["cloud_cover"],
                            "image_url": img_url,
                            "before_image_url": before_url,
                            "after_image_url": after_url,
                            "raster_path": scene_id,
                            "tags": ["stac", "sentinel-2", tile["tile_id"]],
                            "source": "earth-search-stac",
                        },
                    )
                )
            continue

        before_url, after_url = _ensure_mock_tile_previews(tile)
        results.append(
            SearchResult(
                tile_id=tile["tile_id"],
                score=score,
                acquisition_date=tile["acquisition_date"],
                cloud_cover=tile["cloud_cover"],
                bbox=tile["bbox"],
                preview_url=before_url,
                before_image_url=before_url,
                after_image_url=after_url,
                metadata={
                    "scene_a_id": tile["scene_a_id"],
                    "scene_b_id": tile["scene_b_id"],
                    "location_key": tile["tile_id"],
                    "location_name": tile["description"].split()[0:3] and " ".join(tile["description"].split()[0:3]).title(),
                    "sensor": "Sentinel-2 L2A",
                    "acquisition_date": tile["acquisition_date"],
                    "cloud_cover_pct": tile["cloud_cover"],
                    "image_url": before_url,
                    "before_image_url": before_url,
                    "after_image_url": after_url,
                    "raster_path": tile["tile_id"],
                    "tags": tile["description"].split(),
                    "source": "mock",
                },
            )
        )
    return results


def _register_indexed_tile(result: SearchResult) -> None:
    """Cache tile metadata returned by Member 2's search service for /comparisons lookup."""
    meta = result.metadata or {}
    tile_id = result.tile_id
    before_url = result.before_image_url or result.preview_url or f"/static/previews/{tile_id}_A.png"
    after_url = result.after_image_url or f"/static/previews/{tile_id}_B.png"
    _INDEXED_TILES[tile_id] = {
        "tile_id": tile_id,
        "comparison_id": f"cmp_{tile_id}",
        "scene_a_id": str(meta.get("scene_a_id") or f"{tile_id}_A"),
        "scene_b_id": str(meta.get("scene_b_id") or f"{tile_id}_B"),
        "acquisition_date": result.acquisition_date or str(meta.get("acquisition_date", "")),
        "cloud_cover": result.cloud_cover or 0.0,
        "bbox": result.bbox or [77.58, 12.96, 77.60, 12.98],
        "registration_error_px": float(meta.get("registration_error_px", 0.25)),
        "changed_area_sqm": float(meta.get("changed_area_sqm", 0.0)),
        "confidence": float(meta.get("confidence", 0.0)),
        "before_image_url": before_url,
        "after_image_url": after_url,
        "before_path": meta.get("before_path") or meta.get("t1_path"),
        "after_path": meta.get("after_path") or meta.get("t2_path"),
        "source": str(meta.get("source") or "faiss-index"),
    }


def _normalize_search_result(item: SearchResult | dict[str, Any]) -> SearchResult:
    """Normalize a SearchResult or dict from Member 2 into the locked SearchResult schema."""
    res = item if isinstance(item, SearchResult) else SearchResult(**item)
    meta = dict(res.metadata or {})
    before_url = res.before_image_url or res.preview_url or meta.get("before_image_url") or meta.get("preview_url")
    after_url = res.after_image_url or meta.get("after_image_url")
    acq = res.acquisition_date or meta.get("acquisition_date")
    cloud = res.cloud_cover if res.cloud_cover is not None else meta.get("cloud_cover_pct")

    meta.setdefault("location_key", res.tile_id)
    meta.setdefault("location_name", res.tile_id)
    meta.setdefault("sensor", "Sentinel-2 L2A")
    if acq is not None:
        meta.setdefault("acquisition_date", acq)
    if cloud is not None:
        meta.setdefault("cloud_cover_pct", cloud)
    if before_url:
        meta.setdefault("image_url", before_url)
        meta.setdefault("before_image_url", before_url)
    if after_url:
        meta.setdefault("after_image_url", after_url)

    normalized = res.model_copy(
        update={
            "acquisition_date": acq,
            "cloud_cover": cloud,
            "preview_url": res.preview_url or before_url,
            "before_image_url": before_url,
            "after_image_url": after_url,
            "metadata": meta,
        }
    )
    _register_indexed_tile(normalized)
    return normalized


def _resolve_tile_entry(request: ComparisonRequest) -> dict[str, Any]:
    """Resolve a tile entry from indexed, STAC, or mock catalogs, raising 404 if absent."""
    if request.tile_id:
        tid = request.tile_id.strip()
        tile = _INDEXED_TILES.get(tid) or _STAC_TILES.get(tid) or _TILE_BY_ID.get(tid)
        if tile is None:
            disk_a = PREVIEWS_DIR / f"{tid}_A.png"
            disk_b = PREVIEWS_DIR / f"{tid}_B.png"
            if disk_a.exists() and disk_b.exists():
                tile = {
                    "tile_id": tid,
                    "comparison_id": f"cmp_{tid}",
                    "scene_a_id": f"{tid}_A",
                    "scene_b_id": f"{tid}_B",
                    "bbox": [77.58, 12.96, 77.60, 12.98],
                    "registration_error_px": 0.25,
                    "before_image_url": f"/static/previews/{tid}_A.png",
                    "after_image_url": f"/static/previews/{tid}_B.png",
                    "source": "disk-preview",
                }
        if tile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tile '{request.tile_id}' was not found.",
            )
        return tile

    pair_key = (request.scene_a_id.strip(), request.scene_b_id.strip())  # type: ignore[union-attr]
    for catalog in (_INDEXED_TILES.values(), _STAC_TILES.values()):
        for entry in catalog:
            if (entry["scene_a_id"], entry["scene_b_id"]) == pair_key:
                return entry

    tile = _TILE_BY_PAIR.get(pair_key)
    for lookup in (_INDEXED_TILES, _STAC_TILES, _TILE_BY_ID):
        if tile is None and pair_key[0] in lookup and pair_key[1] in lookup:
            tile = lookup[pair_key[0]]
    if tile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scene pair ({pair_key[0]}, {pair_key[1]}) was not found.",
        )
    return tile


def _run_search_pipeline(request: SearchRequest) -> list[SearchResult]:
    """Call Member 2's search service when implemented, else return deterministic mock results."""
    search_fn = getattr(search_service, "search_tiles", None) or getattr(
        search_service, "semantic_search", None
    )
    if callable(search_fn):
        try:
            sig = inspect.signature(search_fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if len(params) == 1 and "request" in params and not has_var_kw:
                raw = search_fn(request)
            elif "query" in params or has_var_kw:
                candidate_kwargs = {
                    "query": request.query,
                    "bbox": request.bbox,
                    "date_from": request.date_from,
                    "date_to": request.date_to,
                    "top_k": request.top_k,
                }
                call_kwargs = (
                    candidate_kwargs
                    if has_var_kw
                    else {k: v for k, v in candidate_kwargs.items() if k in params}
                )
                raw = search_fn(**call_kwargs)
            else:
                raw = search_fn(request)
            return [_normalize_search_result(item) for item in raw]
        except (NotImplementedError, FileNotFoundError):
            pass
    return _mock_search(request)


def _run_comparison_pipeline(request: ComparisonRequest) -> ComparisonResponse:
    """Orchestrate CRS check, alignment check, change inference, and GeoJSON export."""
    tile = _resolve_tile_entry(request)
    is_mock_seed = tile["tile_id"] in _TILE_BY_ID
    if not is_mock_seed:
        before_url = tile["before_image_url"]
        after_url = tile["after_image_url"]
    else:
        before_url, after_url = _ensure_mock_tile_previews(tile)

    t1_path = Path(tile["before_path"]) if tile.get("before_path") else PREVIEWS_DIR / f"{tile['tile_id']}_A.png"
    t2_path = Path(tile["after_path"]) if tile.get("after_path") else PREVIEWS_DIR / f"{tile['tile_id']}_B.png"

    try:
        crs_ok = geo_ops.check_crs_match(t1_path, t2_path)
        if crs_ok is False:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CRS mismatch between Before and After imagery.",
            )
    except NotImplementedError:
        pass

    try:
        raw_reg = geo_ops.compute_registration_error(t1_path, t2_path)
        reg_error = (
            float(raw_reg["registration_error_px"])
            if isinstance(raw_reg, dict)
            else float(raw_reg)
        )
    except NotImplementedError:
        reg_error = float(tile["registration_error_px"])

    if reg_error > MAX_REGISTRATION_ERROR_PX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Registration error ({reg_error:.2f} px) exceeds safe quality threshold "
                f"({MAX_REGISTRATION_ERROR_PX:.1f} px)."
            ),
        )

    predict_fn = getattr(infer_cd, "predict_change", None) or getattr(
        infer_cd, "predict_change_mask", None
    )
    comparison_id = tile["comparison_id"]

    if callable(predict_fn) and WEIGHTS_PATH.exists():
        try:
            prediction = predict_fn(t1_path, t2_path, WEIGHTS_PATH, threshold=request.threshold)
            mask_array = prediction["binary_mask"] if isinstance(prediction, dict) else prediction
            pred_confidence = (
                float(prediction["confidence"])
                if isinstance(prediction, dict) and "confidence" in prediction
                else float(tile.get("confidence", 0.0))
            )
            h, w = mask_array.shape[:2]
            pixel_area = _estimate_pixel_area_sqm(tile["bbox"], size=w)
            changed_area_sqm = round(float(np.sum(mask_array > 0)) * pixel_area, 2)
            affine_transform = rasterio_from_bounds(*tile["bbox"], width=w, height=h)
            try:
                mask_geojson = geo_ops.mask_to_geojson(
                    mask_array, transform=affine_transform, crs="EPSG:4326"
                )
            except NotImplementedError:
                mask_geojson = _mask_array_to_geojson(mask_array, tile["bbox"], pred_confidence, tile["tile_id"])
            mask_url = _save_binary_mask_png(mask_array, comparison_id)
            return ComparisonResponse(
                comparison_id=comparison_id,
                registration_error_px=round(reg_error, 4),
                changed_area_sqm=changed_area_sqm,
                confidence=round(pred_confidence, 4),
                before_image_url=before_url,
                after_image_url=after_url,
                mask_image_url=mask_url,
                change_geojson=mask_geojson,
            )
        except (NotImplementedError, FileNotFoundError):
            pass

    if not is_mock_seed:
        mask_array, pred_confidence = _fallback_rgb_change_mask(t1_path, t2_path, request.threshold)
        pixel_area = _estimate_pixel_area_sqm(tile["bbox"], size=mask_array.shape[0])
        changed_area_sqm = round(float(np.sum(mask_array > 0)) * pixel_area, 2)
        mask_url = _save_binary_mask_png(mask_array, comparison_id)
        mask_geojson = _mask_array_to_geojson(mask_array, tile["bbox"], pred_confidence, tile["tile_id"])
        return ComparisonResponse(
            comparison_id=comparison_id,
            registration_error_px=round(reg_error, 4),
            changed_area_sqm=changed_area_sqm,
            confidence=pred_confidence,
            before_image_url=before_url,
            after_image_url=after_url,
            mask_image_url=mask_url,
            change_geojson=mask_geojson,
        )

    mask_url = _ensure_mock_mask_png(tile, comparison_id)
    return ComparisonResponse(
        comparison_id=comparison_id,
        registration_error_px=round(reg_error, 4),
        changed_area_sqm=float(tile["changed_area_sqm"]),
        confidence=float(tile["confidence"]),
        before_image_url=before_url,
        after_image_url=after_url,
        mask_image_url=mask_url,
        change_geojson=_build_mock_geojson(tile),
    )


_ensure_static_directories()

app = FastAPI(
    title="Satellite Image Search and Change Analysis API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(DATA_DIR)), name="static")


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health, model availability flags, and indexed tile count."""
    has_faiss = FAISS_INDEX_PATH.exists() or any(DATA_DIR.rglob("*.faiss"))
    searchable_count = sum(1 for entry in _MOCK_CATALOG if entry["searchable"]) + len(_STAC_TILES)
    count_fn = getattr(search_service, "get_indexed_count", None)
    if callable(count_fn):
        try:
            searchable_count = int(count_fn())
        except NotImplementedError:
            pass
    return HealthResponse(
        status="ok",
        models={
            "siamese_unet": WEIGHTS_PATH.exists(),
            "remote_clip": has_faiss,
        },
        indexed_tiles_count=searchable_count,
    )


@app.post("/api/v1/tiles/fetch", response_model=TileFetchResponse)
def fetch_stac_tile_endpoint(request: TileFetchRequest) -> TileFetchResponse:
    """Fetch a real Sentinel-2 L2A Before/After tile pair from Earth Search STAC."""
    try:
        tile = stac_fetcher.fetch_sentinel2_pair(
            bbox=request.bbox,
            date_from=request.date_from,
            date_to=request.date_to,
            previews_dir=PREVIEWS_DIR,
            max_cloud_cover=request.max_cloud_cover,
            tile_id=request.tile_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch Sentinel-2 tile from STAC API: {exc}",
        ) from exc

    _STAC_TILES[tile["tile_id"]] = tile
    stac_fetcher.save_stac_manifest(STAC_MANIFEST_PATH, _STAC_TILES)
    return TileFetchResponse(**tile)


@app.post("/api/v1/search", response_model=SearchResponse)
def search_tiles_endpoint(request: SearchRequest) -> SearchResponse:
    """Search indexed satellite tiles by natural-language query, AOI bbox, and date range."""
    results = _run_search_pipeline(request)
    return SearchResponse(query=request.query, total=len(results), results=results)


@app.post("/api/v1/comparisons", response_model=ComparisonResponse)
def create_comparison_endpoint(request: ComparisonRequest) -> ComparisonResponse:
    """Run alignment validation and bi-temporal change analysis for a tile or scene pair."""
    return _run_comparison_pipeline(request)
