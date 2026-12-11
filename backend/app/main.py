"""FastAPI backend server, static serving, and production ML/GIS orchestration for sat_TS."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pyproj import Geod
from rasterio.transform import from_bounds as rasterio_from_bounds
from skimage.metrics import structural_similarity as skimage_ssim
import torch
import torch.nn.functional as F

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
SECOND_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "second_siamese_unet.pth"
FAISS_INDEX_PATH = DATA_DIR / "tiles.faiss"
STAC_MANIFEST_PATH = PREVIEWS_DIR / "stac_tiles.json"
STAC_SCENES_MANIFEST_PATH = PREVIEWS_DIR / "stac_scenes.json"

MAX_REGISTRATION_ERROR_PX = 5.0
DEFAULT_DATE_FROM = "2022-01-01"
DEFAULT_DATE_TO = "2026-12-31"

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

_REAL_TILE_DESCRIPTIONS: dict[str, str] = {
    "blr_city_core": "built-up areas urban core buildings roads residential bengaluru bangalore city",
    "blr_urban_expansion": "built-up areas urban expansion construction residential blocks bengaluru bangalore",
    "mumbai_port_coast": "coastal port harbor dock ships containers water mumbai coastline",
    "chennai_harbor": "coastal port harbor dock containers sea water chennai",
    "western_ghats_forest": "dense vegetation forest canopy trees green woodland western ghats",
    "rajasthan_solar_park": "solar farm barren land arid desert terrain energy rajasthan",
    "delhi_yamuna_river": "river water bridge urban corridor floodplain delhi yamuna",
    "punjab_agriculture": "agriculture crop fields farmland irrigation green vegetation punjab",
}

_QUERY_SYNONYMS: dict[str, set[str]] = {
    "urban": {"built-up", "buildings", "city", "residential", "construction", "expansion"},
    "built-up": {"urban", "buildings", "city", "residential", "construction", "port"},
    "areas": {"built-up", "urban", "dense", "vegetation"},
    "buildings": {"built-up", "urban", "city", "residential", "construction"},
    "vegetation": {"dense", "forest", "trees", "green", "agriculture", "canopy"},
    "dense": {"vegetation", "forest", "trees", "green"},
    "forest": {"dense", "vegetation", "trees", "green", "canopy", "woodland"},
    "port": {"coastal", "harbor", "dock", "ships", "containers", "water"},
    "coastal": {"port", "harbor", "water", "sea", "coastline"},
    "coast": {"coastal", "port", "harbor", "water", "sea"},
    "water": {"river", "port", "coastal", "harbor", "sea", "floodplain"},
    "river": {"water", "bridge", "floodplain"},
    "solar": {"desert", "arid", "barren", "energy"},
    "farm": {"agriculture", "crop", "farmland", "solar"},
    "agriculture": {"crop", "farmland", "fields", "green", "vegetation"},
}

_GENERIC_QUERIES = {"", "satellite", "satellite scene", "scene", "all", "scenes", "stac"}
_LAND_COVER_WORDS = set(_QUERY_SYNONYMS.keys()) | {
    "built-up", "areas", "harbor", "dock", "ships", "containers", "green", "trees",
    "canopy", "woodland", "barren", "land", "arid", "desert", "terrain", "crop",
    "fields", "farmland", "roads", "road", "highway", "residential", "construction",
    "expansion", "growth", "sprawl", "development", "infrastructure", "deforestation",
    "clearing", "greenery", "loss", "gain", "regrowth", "flood", "flooding", "lake",
    "airport", "industrial", "commercial", "stac",
}
_FILLER_WORDS = {
    "show", "me", "find", "search", "analyze", "analyse", "check", "detect", "get",
    "fetch", "give", "compare", "change", "changes", "of", "in", "at", "near",
    "around", "for", "from", "to", "and", "between", "since", "during", "over",
    "the", "a", "an", "on", "area", "areas", "region", "zone", "satellite", "imagery",
    "images", "image", "pictures", "picture", "tiles", "tile", "scenes", "scene",
    "data", "map", "with", "vs", "versus",
}


def _ensure_static_directories() -> None:
    """Create required data subdirectories for static preview and mask serving."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_real_stac_tiles() -> dict[str, dict[str, Any]]:
    """Load real Sentinel-2 STAC pairs persisted in data/tiles_dates.json when present."""
    manifest_path = DATA_DIR / "tiles_dates.json"
    if not manifest_path.is_file():
        return {}
    raw = stac_fetcher.load_stac_manifest(manifest_path)
    loaded: dict[str, dict[str, Any]] = {}
    for tid, info in raw.items():
        img_a = DATA_DIR / "tiles" / "A" / f"{tid}.png"
        img_b = DATA_DIR / "tiles" / "B" / f"{tid}.png"
        if not (img_a.is_file() and img_b.is_file()):
            continue
        loaded[tid] = {
            **info,
            "tile_id": tid,
            "comparison_id": f"cmp_{tid}",
            "description": _REAL_TILE_DESCRIPTIONS.get(tid, tid.replace("_", " ")),
            "before_image_url": f"/static/tiles/A/{tid}.png",
            "after_image_url": f"/static/tiles/B/{tid}.png",
            "before_path": str(img_a),
            "after_path": str(img_b),
            "source": "sentinel2-stac-catalog",
        }
    return loaded


def _load_dynamic_scenes() -> dict[str, list[dict[str, Any]]]:
    """Load persisted multi-date STAC scene lists keyed by cache key."""
    if not STAC_SCENES_MANIFEST_PATH.is_file():
        return {}
    raw = stac_fetcher.load_stac_manifest(STAC_SCENES_MANIFEST_PATH)
    cleaned: dict[str, list[dict[str, Any]]] = {}
    for key, val in raw.items():
        if isinstance(val, list):
            valid = [s for s in val if isinstance(s, dict) and Path(str(s.get("image_path", ""))).is_file()]
            if valid:
                cleaned[key] = valid
    return cleaned


_STAC_TILES: dict[str, dict[str, Any]] = stac_fetcher.load_stac_manifest(STAC_MANIFEST_PATH)
_REAL_STAC_TILES: dict[str, dict[str, Any]] = _load_real_stac_tiles()
_DYNAMIC_STAC_SCENES: dict[str, list[dict[str, Any]]] = _load_dynamic_scenes()
_INDEXED_TILES: dict[str, dict[str, Any]] = {}
_SCENE_REGISTRY: dict[str, dict[str, Any]] = {}


def _bootstrap_scene_registry() -> None:
    """Populate _SCENE_REGISTRY from persisted multi-date and catalog STAC scenes."""
    for scenes in _DYNAMIC_STAC_SCENES.values():
        for sc in scenes:
            _SCENE_REGISTRY[sc["scene_id"]] = sc
    for tile in _REAL_STAC_TILES.values():
        _register_tile_scenes(tile)
    for tile in _STAC_TILES.values():
        _register_tile_scenes(tile)


def _register_tile_scenes(tile: dict[str, Any]) -> None:
    """Register a paired tile's Before and After scenes in _SCENE_REGISTRY."""
    loc_key = tile["tile_id"]
    bbox = tile["bbox"]
    acq_after = str(tile.get("acquisition_date_b") or tile.get("acquisition_date") or "")
    acq_before = str(tile.get("acquisition_date_a") or acq_after)
    if tile.get("before_path") and tile.get("scene_a_id"):
        _SCENE_REGISTRY[tile["scene_a_id"]] = {
            "scene_id": tile["scene_a_id"],
            "location_key": loc_key,
            "acquisition_date": acq_before,
            "bbox": bbox,
            "image_url": tile["before_image_url"],
            "image_path": tile["before_path"],
            "cloud_cover": tile.get("cloud_cover"),
            "sensor": "Sentinel-2 L2A (STAC)",
            "source": tile.get("source", "earth-search-stac"),
        }
    if tile.get("after_path") and tile.get("scene_b_id"):
        _SCENE_REGISTRY[tile["scene_b_id"]] = {
            "scene_id": tile["scene_b_id"],
            "location_key": loc_key,
            "acquisition_date": acq_after,
            "bbox": bbox,
            "image_url": tile["after_image_url"],
            "image_path": tile["after_path"],
            "cloud_cover": tile.get("cloud_cover"),
            "sensor": "Sentinel-2 L2A (STAC)",
            "source": tile.get("source", "earth-search-stac"),
        }


def _save_dynamic_scenes() -> None:
    """Persist multi-date STAC scene cache to disk."""
    STAC_SCENES_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    STAC_SCENES_MANIFEST_PATH.write_text(
        __import__("json").dumps(_DYNAMIC_STAC_SCENES, indent=2),
        encoding="utf-8",
    )


def _save_binary_mask_png(
    binary_mask: np.ndarray,
    comparison_id: str,
    img_a: np.ndarray | None = None,
    img_b: np.ndarray | None = None,
) -> str:
    """Render a 2D {0, 1} mask into a category-coded RGBA overlay PNG."""
    _ensure_static_directories()
    mask_path = OUTPUTS_DIR / f"{comparison_id}_mask.png"
    h, w = binary_mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if img_a is not None and img_b is not None:
        cat_map = geo_ops.classify_change_pixels(binary_mask, img_a, img_b)
        rgba[cat_map == 1] = [239, 68, 68, 185]    # Infrastructure / built-up (red-orange)
        rgba[cat_map == 2] = [245, 158, 11, 185]   # Vegetation loss (amber)
        rgba[cat_map == 3] = [16, 185, 129, 185]   # Vegetation growth (emerald)
        rgba[cat_map == 4] = [56, 189, 248, 175]   # Surface change (sky)
    else:
        rgba[binary_mask > 0] = [239, 68, 68, 175]
    Image.fromarray(rgba, mode="RGBA").save(mask_path, format="PNG")
    return f"/static/outputs/{comparison_id}_mask.png"


def _estimate_pixel_area_sqm(
    bbox: list[float],
    size: int = 256,
    height: int | None = None,
) -> float:
    """Estimate ground area (m^2) per pixel for a tile in EPSG:4326."""
    min_lon, min_lat, max_lon, max_lat = bbox
    geod = Geod(ellps="WGS84")
    mid_lat = (min_lat + max_lat) / 2.0
    mid_lon = (min_lon + max_lon) / 2.0
    _, _, width_m = geod.inv(min_lon, mid_lat, max_lon, mid_lat)
    _, _, height_m = geod.inv(mid_lon, min_lat, mid_lon, max_lat)
    h_px = height if height is not None else size
    return max(0.0, (abs(width_m) * abs(height_m)) / float(max(1, size) * max(1, h_px)))


def _siamese_encoder_ssim_change(
    t1_path: Path,
    t2_path: Path,
    weights_path: Path,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Multi-scale SiameseUNet encoder feature diff + histogram-matched SSIM for 10m imagery."""
    device = infer_cd._resolve_device(None)
    model, meta = infer_cd._load_cached_model(weights_path, device)
    img_a = infer_cd._load_rgb_image(t1_path)
    img_b = infer_cd._load_rgb_image(t2_path)
    if img_b.shape != img_a.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_LINEAR)

    b_f = img_b.astype(np.float32)
    a_f = img_a.astype(np.float32)
    b_matched = np.clip(
        (b_f - b_f.mean(axis=(0, 1))) * (a_f.std(axis=(0, 1)) / (b_f.std(axis=(0, 1)) + 1e-6))
        + a_f.mean(axis=(0, 1)),
        0,
        255,
    ).astype(np.uint8)

    t1 = infer_cd._prepare_tensor(img_a, meta["norm_mean"], meta["norm_std"]).to(device)
    t2 = infer_cd._prepare_tensor(b_matched, meta["norm_mean"], meta["norm_std"]).to(device)

    with torch.no_grad():
        feats_a = model._encode(t1)
        feats_b = model._encode(t2)
        h, w = img_a.shape[:2]
        fdiff = sum(
            F.interpolate(
                torch.norm(fa - fb, dim=1, keepdim=True),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            for fa, fb in zip(feats_a[:3], feats_b[:3])
        )
        fdiff_np = fdiff.squeeze().detach().cpu().numpy()

    _, ssim_map = skimage_ssim(
        cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(b_matched, cv2.COLOR_RGB2GRAY),
        full=True,
    )
    feat_score = np.clip((fdiff_np - 4.0) / 8.0, 0.0, 1.0)
    ssim_diff = np.clip(1.0 - ssim_map, 0.0, 1.0)
    prob_map = np.clip(0.65 * feat_score + 0.35 * ssim_diff, 0.0, 1.0).astype(np.float32)

    raw_mask = (prob_map >= threshold).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)

    changed_vals = prob_map[cleaned_mask == 1]
    confidence = float(changed_vals.mean()) if changed_vals.size > 0 else 0.0
    return cleaned_mask, prob_map, round(confidence, 4)


def _bboxes_intersect(box_a: list[float], box_b: list[float]) -> bool:
    """Return True when two [min_lon, min_lat, max_lon, max_lat] boxes overlap."""
    return (
        box_a[2] >= box_b[0]
        and box_a[0] <= box_b[2]
        and box_a[3] >= box_b[1]
        and box_a[1] <= box_b[3]
    )


def _expand_query_tokens(query: str) -> set[str]:
    """Tokenize a query and expand domain synonyms for semantic catalog scoring."""
    raw_tokens = {tok.strip(".,!?\"'") for tok in query.lower().split() if tok.strip()}
    expanded = set(raw_tokens)
    for tok in raw_tokens:
        expanded.update(_QUERY_SYNONYMS.get(tok, set()))
    return expanded


def _parse_natural_query(raw_query: str) -> dict[str, Any]:
    """Decode natural-language text into coordinates, place entity, intent tokens, dates, and cloud limit."""
    cleaned = raw_query.strip()
    lowered = cleaned.lower()

    # Direct coordinate query support: e.g. "17.385, 78.486" or "12.97 77.59"
    coord_match = re.fullmatch(
        r"\s*(-?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*(-?\d{1,3}(?:\.\d+)?)\s*",
        cleaned,
    )
    coords: tuple[float, float] | None = None
    if coord_match:
        lat = float(coord_match.group(1))
        lon = float(coord_match.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            coords = (lat, lon)

    years = [int(y) for y in re.findall(r"\b(201[7-9]|202[0-9])\b", lowered)]
    inferred_date_from: str | None = None
    inferred_date_to: str | None = None
    if len(years) >= 2:
        y_min, y_max = min(years), max(years)
        inferred_date_from = f"{y_min}-01-01"
        inferred_date_to = f"{y_max}-12-31"
    elif len(years) == 1:
        y = years[0]
        if re.search(r"\b(?:since|after|from)\s+" + str(y), lowered):
            inferred_date_from = f"{y}-01-01"
        else:
            inferred_date_from = f"{y}-01-01"
            inferred_date_to = f"{y}-12-31"

    inferred_cloud: float | None = None
    if any(phrase in lowered for phrase in ("cloud-free", "cloudless", "clear sky", "low cloud")):
        inferred_cloud = 10.0

    # Strip years/ISO dates and coordinates before extracting place tokens
    text_wo_dates = re.sub(r"\b\d{4}(?:-\d{2}-\d{2})?\b", " ", lowered)
    tokens = [tok.strip(".,!?\"'()[]{}") for tok in text_wo_dates.split()]
    tokens = [t for t in tokens if t]

    place_tokens: list[str] = []
    intent_tokens: set[str] = set()
    if coords is None:
        for tok in tokens:
            if tok in _LAND_COVER_WORDS:
                intent_tokens.add(tok)
                intent_tokens.update(_QUERY_SYNONYMS.get(tok, set()))
                continue
            if tok in _FILLER_WORDS or tok in {"clear", "cloud", "cloud-free", "cloudless"}:
                continue
            place_tokens.append(tok)

    place_query = " ".join(place_tokens).strip()
    return {
        "coords": coords,
        "place_query": place_query,
        "intent_tokens": intent_tokens,
        "date_from": inferred_date_from,
        "date_to": inferred_date_to,
        "max_cloud_cover": inferred_cloud,
    }


def _is_place_query(query: str) -> bool:
    """Return True when query appears to name a specific geographic place/city/region."""
    cleaned = query.strip().lower()
    if cleaned in _GENERIC_QUERIES:
        return False
    parsed = _parse_natural_query(cleaned)
    return bool(parsed["place_query"])


def _scene_to_search_result(scene: dict[str, Any], score: float = 0.96) -> SearchResult:
    """Convert a STAC scene record into a SearchResult and register it."""
    _SCENE_REGISTRY[scene["scene_id"]] = scene
    return SearchResult(
        tile_id=scene["scene_id"],
        score=score,
        acquisition_date=scene["acquisition_date"],
        cloud_cover=scene.get("cloud_cover"),
        bbox=scene["bbox"],
        preview_url=scene["image_url"],
        before_image_url=scene["image_url"],
        after_image_url=scene["image_url"],
        metadata={
            "location_key": scene["location_key"],
            "location_name": scene["location_name"],
            "sensor": scene.get("sensor", "Sentinel-2 L2A (STAC)"),
            "acquisition_date": scene["acquisition_date"],
            "cloud_cover_pct": scene.get("cloud_cover"),
            "image_url": scene["image_url"],
            "before_path": scene["image_path"],
            "after_path": scene["image_path"],
            "raster_path": scene["scene_id"],
            "tags": ["stac", "sentinel-2", scene["location_key"]],
            "source": scene.get("source", "earth-search-stac"),
        },
    )


def _fetch_dynamic_scenes_for_request(
    bbox: list[float],
    date_from: str,
    date_to: str,
    location_key: str,
    location_name: str,
    max_cloud_cover: float = 25.0,
    max_scenes: int = 4,
) -> list[dict[str, Any]]:
    """Fetch and cache multi-date Sentinel-2 scenes for a (bbox, date_from, date_to, cloud) key."""
    cache_key = (
        f"{location_key}|{bbox[0]:.4f},{bbox[1]:.4f},{bbox[2]:.4f},{bbox[3]:.4f}"
        f"|{date_from}|{date_to}|c{max_cloud_cover:.0f}"
    )
    if cache_key in _DYNAMIC_STAC_SCENES:
        scenes = _DYNAMIC_STAC_SCENES[cache_key]
        if all(Path(sc["image_path"]).is_file() for sc in scenes):
            for sc in scenes:
                _SCENE_REGISTRY[sc["scene_id"]] = sc
            return scenes

    scenes = stac_fetcher.fetch_sentinel2_scenes(
        bbox=bbox,
        date_from=date_from,
        date_to=date_to,
        previews_dir=PREVIEWS_DIR,
        max_cloud_cover=max_cloud_cover,
        max_scenes=max_scenes,
        location_key=location_key,
        location_name=location_name,
    )
    _DYNAMIC_STAC_SCENES[cache_key] = scenes
    for sc in scenes:
        _SCENE_REGISTRY[sc["scene_id"]] = sc
    _save_dynamic_scenes()
    return scenes


def _emit_paired_search_results(
    tile: dict[str, Any],
    score: float,
    before_url: str,
    after_url: str,
    sensor: str,
    location_label: str,
    tags: list[str],
    source: str,
) -> list[SearchResult]:
    """Emit Before and After SearchResult entries sharing location_key for UI auto-pairing."""
    _register_tile_scenes(tile)
    acq_after = str(tile.get("acquisition_date_b") or tile.get("acquisition_date") or "")
    acq_before = str(tile.get("acquisition_date_a") or acq_after)
    paired: list[SearchResult] = []
    for scene_id, acq, img_url, label in (
        (tile["scene_a_id"], acq_before, before_url, "Before"),
        (tile["scene_b_id"], acq_after, after_url, "After"),
    ):
        paired.append(
            SearchResult(
                tile_id=scene_id,
                score=score,
                acquisition_date=acq or None,
                cloud_cover=tile.get("cloud_cover"),
                bbox=tile["bbox"],
                preview_url=img_url,
                before_image_url=before_url,
                after_image_url=after_url,
                metadata={
                    "scene_a_id": tile["scene_a_id"],
                    "scene_b_id": tile["scene_b_id"],
                    "location_key": tile["tile_id"],
                    "location_name": f"{location_label} ({label})",
                    "sensor": sensor,
                    "acquisition_date": acq or None,
                    "cloud_cover_pct": tile.get("cloud_cover"),
                    "image_url": img_url,
                    "before_image_url": before_url,
                    "after_image_url": after_url,
                    "before_path": tile.get("before_path"),
                    "after_path": tile.get("after_path"),
                    "raster_path": scene_id,
                    "tags": tags,
                    "source": source,
                },
            )
        )
    return paired


def _search_real_catalog(request: SearchRequest) -> list[SearchResult]:
    """Search global places via Nominatim + Earth Search STAC, plus indexed Sentinel-2 regions."""
    real_tiles = _load_real_stac_tiles()
    if real_tiles:
        _REAL_STAC_TILES.update(real_tiles)
        for t in real_tiles.values():
            _register_tile_scenes(t)

    parsed = _parse_natural_query(request.query)
    date_from = request.date_from or parsed["date_from"] or DEFAULT_DATE_FROM
    date_to = request.date_to or parsed["date_to"] or DEFAULT_DATE_TO
    max_cloud = (
        float(request.max_cloud_cover)
        if request.max_cloud_cover is not None
        else float(parsed.get("max_cloud_cover") or 25.0)
    )
    has_custom_dates = bool(request.date_from or request.date_to or parsed["date_from"] or parsed["date_to"])

    # 1. Direct coordinates in query -> fetch multi-date Sentinel-2 scenes immediately.
    if parsed.get("coords") is not None:
        lat, lon = parsed["coords"]
        if request.span_km is not None:
            coord_bbox = stac_fetcher.span_km_to_bbox(lat, lon, request.span_km)
        else:
            span = stac_fetcher.DEFAULT_SPAN_DEG
            coord_bbox = [round(lon - span, 4), round(lat - span, 4), round(lon + span, 4), round(lat + span, 4)]
        loc_key = f"coord_{lon:.3f}_{lat:.3f}".replace("-", "m").replace(".", "p")
        try:
            dynamic_scenes = _fetch_dynamic_scenes_for_request(
                bbox=coord_bbox,
                date_from=date_from,
                date_to=date_to,
                location_key=loc_key,
                location_name=f"Coords ({lat:.3f}°, {lon:.3f}°)",
                max_cloud_cover=max_cloud,
                max_scenes=4,
            )
            if dynamic_scenes:
                return [_scene_to_search_result(sc, score=0.99) for sc in dynamic_scenes[: request.top_k]]
        except Exception:
            pass

    # 2. Place/city/region extracted from natural query -> geocode & fetch multi-date STAC scenes.
    place_query = parsed["place_query"]
    if place_query:
        place = (
            stac_fetcher.geocode_place(place_query, span_km=request.span_km)
            if request.span_km is not None
            else stac_fetcher.geocode_place(place_query)
        )
        if place is not None:
            try:
                dynamic_scenes = _fetch_dynamic_scenes_for_request(
                    bbox=place["bbox"],
                    date_from=date_from,
                    date_to=date_to,
                    location_key=place["slug"],
                    location_name=place["name"],
                    max_cloud_cover=max_cloud,
                    max_scenes=4,
                )
                if dynamic_scenes:
                    return [
                        _scene_to_search_result(sc, score=0.98)
                        for sc in dynamic_scenes[: request.top_k]
                    ]
            except Exception:
                pass

    # 3. Explicit AOI bounding box (e.g. Pick Tile or Use Map View filter) -> fetch scenes for box.
    if request.bbox is not None:
        mid_lon = (request.bbox[0] + request.bbox[2]) / 2.0
        mid_lat = (request.bbox[1] + request.bbox[3]) / 2.0
        loc_key = (
            f"aoi_{mid_lon:.3f}_{mid_lat:.3f}"
            .replace("-", "m")
            .replace(".", "p")
        )
        try:
            dynamic_scenes = _fetch_dynamic_scenes_for_request(
                bbox=request.bbox,
                date_from=date_from,
                date_to=date_to,
                location_key=loc_key,
                location_name=f"Tile ({mid_lat:.2f}°, {mid_lon:.2f}°)",
                max_cloud_cover=max_cloud,
                max_scenes=4,
            )
            if dynamic_scenes:
                return [_scene_to_search_result(sc, score=0.97) for sc in dynamic_scenes[: request.top_k]]
        except Exception:
            pass

    query_tokens = _expand_query_tokens(request.query) | set(parsed["intent_tokens"])
    scored: list[tuple[float, dict[str, Any]]] = []

    for stac_tile in _STAC_TILES.values():
        if request.bbox is not None and not _bboxes_intersect(stac_tile["bbox"], request.bbox):
            continue
        acq_after = str(stac_tile.get("acquisition_date_b") or stac_tile.get("acquisition_date") or "")
        acq_before = str(stac_tile.get("acquisition_date_a") or acq_after)
        if request.date_from and acq_after and acq_after < request.date_from:
            continue
        if request.date_to and acq_before and acq_before > request.date_to:
            continue
        stac_tokens = {stac_tile["tile_id"].lower(), "stac", "sentinel", "satellite", "scene"}
        stac_score = 0.95 if (query_tokens & stac_tokens) else 0.85
        scored.append((stac_score, stac_tile))

    for idx, tile in enumerate(_REAL_STAC_TILES.values()):
        if request.bbox is not None and not _bboxes_intersect(tile["bbox"], request.bbox):
            continue
        acq_after = str(tile.get("acquisition_date_b") or tile.get("acquisition_date") or "")
        acq_before = str(tile.get("acquisition_date_a") or acq_after)
        if has_custom_dates and request.date_from and acq_after and acq_after < request.date_from:
            continue
        if has_custom_dates and request.date_to and acq_before and acq_before > request.date_to:
            continue
        desc_tokens = set(tile["description"].lower().split())
        overlap = len(query_tokens & desc_tokens)
        score = round(min(0.99, (0.68 - idx * 0.01) + min(0.30, overlap * 0.10)), 4)
        scored.append((score, tile))

    scored.sort(key=lambda item: (-item[0], item[1]["tile_id"]))
    results: list[SearchResult] = []
    for score, tile in scored:
        if len(results) >= request.top_k:
            break
        paired = _emit_paired_search_results(
            tile=tile,
            score=score,
            before_url=tile["before_image_url"],
            after_url=tile["after_image_url"],
            sensor="Sentinel-2 L2A (STAC)",
            location_label=tile["tile_id"].replace("_", " ").title(),
            tags=["stac", "sentinel-2", *tile.get("description", tile["tile_id"]).split()[:5]],
            source=tile.get("source", "earth-search-stac"),
        )
        for item in paired:
            if len(results) >= request.top_k:
                break
            _register_indexed_tile(item)
            results.append(item)
    return results


def _register_indexed_tile(result: SearchResult) -> None:
    """Cache tile metadata returned by search services for /comparisons lookup."""
    meta = result.metadata or {}
    tile_id = result.tile_id
    before_url = result.before_image_url or result.preview_url or f"/static/previews/{tile_id}_A.png"
    after_url = result.after_image_url or f"/static/previews/{tile_id}_B.png"
    entry = {
        "tile_id": str(meta.get("location_key") or tile_id),
        "comparison_id": f"cmp_{meta.get('location_key') or tile_id}",
        "scene_a_id": str(meta.get("scene_a_id") or f"{tile_id}_A"),
        "scene_b_id": str(meta.get("scene_b_id") or f"{tile_id}_B"),
        "acquisition_date": result.acquisition_date or str(meta.get("acquisition_date", "")),
        "cloud_cover": result.cloud_cover or 0.0,
        "bbox": result.bbox or [77.58, 12.96, 77.60, 12.98],
        "registration_error_px": float(meta.get("registration_error_px", 0.25)),
        "before_image_url": before_url,
        "after_image_url": after_url,
        "before_path": meta.get("before_path") or meta.get("t1_path"),
        "after_path": meta.get("after_path") or meta.get("t2_path"),
        "source": str(meta.get("source") or "faiss-index"),
    }
    _INDEXED_TILES[tile_id] = entry
    loc_key = meta.get("location_key")
    if isinstance(loc_key, str) and loc_key:
        _INDEXED_TILES[loc_key] = entry


def _uri_to_static_url(uri: str | None) -> str | None:
    """Convert a local data/ or tiles/ URI into a /static/... URL when needed."""
    if not uri:
        return None
    if uri.startswith(("http://", "https://", "/static/")):
        return uri
    cleaned = uri.replace("\\", "/").lstrip("/")
    if cleaned.startswith("data/"):
        cleaned = cleaned[len("data/"):]
    return f"/static/{cleaned}"


def _uri_to_local_path(uri: str | None) -> str | None:
    """Resolve a local data/ or /static/ URI to a filesystem path under DATA_DIR."""
    if not uri or uri.startswith(("http://", "https://")):
        return None
    cleaned = uri.replace("\\", "/").lstrip("/")
    for prefix in ("static/", "data/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    return str(DATA_DIR / cleaned)


def _normalize_search_result(item: SearchResult | dict[str, Any]) -> SearchResult:
    """Normalize a SearchResult or dict from Member 2 into the locked SearchResult schema."""
    res = item if isinstance(item, SearchResult) else SearchResult(**item)
    meta = dict(res.metadata or {})
    raw_a = item.get("image_a_uri") if isinstance(item, dict) else None
    raw_b = item.get("image_b_uri") if isinstance(item, dict) else None
    before_url = (
        res.before_image_url
        or res.preview_url
        or _uri_to_static_url(raw_a)
        or meta.get("before_image_url")
        or meta.get("preview_url")
    )
    after_url = res.after_image_url or _uri_to_static_url(raw_b) or meta.get("after_image_url")
    acq = res.acquisition_date or meta.get("acquisition_date")
    cloud = res.cloud_cover if res.cloud_cover is not None else meta.get("cloud_cover_pct")

    meta.setdefault("location_key", res.tile_id)
    meta.setdefault("location_name", res.tile_id)
    meta.setdefault("sensor", (item.get("sensor") if isinstance(item, dict) else None) or "Sentinel-2 L2A")
    if acq is not None:
        meta.setdefault("acquisition_date", acq)
    if cloud is not None:
        meta.setdefault("cloud_cover_pct", cloud)
    if before_url:
        meta.setdefault("image_url", before_url)
        meta.setdefault("before_image_url", before_url)
    if after_url:
        meta.setdefault("after_image_url", after_url)
    if raw_a and not meta.get("before_path"):
        meta["before_path"] = _uri_to_local_path(raw_a)
    if raw_b and not meta.get("after_path"):
        meta["after_path"] = _uri_to_local_path(raw_b)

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
    """Resolve a tile or arbitrary two-scene pair, raising 404 if absent."""
    if request.tile_id:
        tid = request.tile_id.strip()
        tile = _INDEXED_TILES.get(tid) or _REAL_STAC_TILES.get(tid) or _STAC_TILES.get(tid)
        if tile is None:
            disk_a = PREVIEWS_DIR / f"{tid}_A.png"
            disk_b = PREVIEWS_DIR / f"{tid}_B.png"
            if disk_a.is_file() and disk_b.is_file():
                tile = {
                    "tile_id": tid,
                    "comparison_id": f"cmp_{tid}",
                    "scene_a_id": f"{tid}_A",
                    "scene_b_id": f"{tid}_B",
                    "bbox": [77.58, 12.96, 77.60, 12.98],
                    "registration_error_px": 0.0,
                    "before_image_url": f"/static/previews/{tid}_A.png",
                    "after_image_url": f"/static/previews/{tid}_B.png",
                    "before_path": str(disk_a),
                    "after_path": str(disk_b),
                    "source": "disk-preview",
                }
        if tile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tile '{request.tile_id}' was not found.",
            )
        return tile

    id_a = request.scene_a_id.strip()  # type: ignore[union-attr]
    id_b = request.scene_b_id.strip()  # type: ignore[union-attr]
    scene_a = _SCENE_REGISTRY.get(id_a)
    scene_b = _SCENE_REGISTRY.get(id_b)
    if scene_a is not None and scene_b is not None:
        loc = scene_b.get("location_key") or scene_a.get("location_key") or id_a
        return {
            "tile_id": loc,
            "comparison_id": f"cmp_{id_a}__{id_b}"[:80],
            "scene_a_id": id_a,
            "scene_b_id": id_b,
            "bbox": scene_b["bbox"],
            "before_image_url": scene_a["image_url"],
            "after_image_url": scene_b["image_url"],
            "before_path": scene_a["image_path"],
            "after_path": scene_b["image_path"],
            "source": scene_b.get("source", "earth-search-stac"),
        }

    pair_key = (id_a, id_b)
    for catalog in (_INDEXED_TILES.values(), _REAL_STAC_TILES.values(), _STAC_TILES.values()):
        for entry in catalog:
            if (entry["scene_a_id"], entry["scene_b_id"]) == pair_key:
                return entry

    for lookup in (_INDEXED_TILES, _REAL_STAC_TILES, _STAC_TILES):
        if pair_key[0] in lookup and pair_key[1] in lookup:
            return lookup[pair_key[0]]

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Scene pair ({pair_key[0]}, {pair_key[1]}) was not found.",
    )


def _run_search_pipeline(request: SearchRequest) -> list[SearchResult]:
    """Call RemoteCLIP/FAISS search service when applicable, else global STAC + catalog search."""
    if not _is_place_query(request.query) and request.bbox is None:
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

    return _search_real_catalog(request)


_COMPARISON_CACHE: dict[tuple[str, str, float], ComparisonResponse] = {}


def _run_comparison_pipeline(request: ComparisonRequest) -> ComparisonResponse:
    """Orchestrate CRS check, alignment check, SiameseUNet inference, and GeoJSON export."""
    tile = _resolve_tile_entry(request)
    before_url = tile["before_image_url"]
    after_url = tile["after_image_url"]
    t1_path = Path(tile["before_path"]) if tile.get("before_path") else PREVIEWS_DIR / f"{tile['tile_id']}_A.png"
    t2_path = Path(tile["after_path"]) if tile.get("after_path") else PREVIEWS_DIR / f"{tile['tile_id']}_B.png"

    cache_key = (
        str(t1_path.resolve()),
        str(t2_path.resolve()),
        round(float(request.threshold), 2),
        SECOND_WEIGHTS_PATH.is_file(),
    )
    cached = _COMPARISON_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not t1_path.is_file() or not t2_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Imagery files for tile '{tile['tile_id']}' are missing on disk.",
        )

    if not geo_ops.check_crs_match(t1_path, t2_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CRS mismatch between Before and After imagery.",
        )

    raw_reg = geo_ops.compute_registration_error(t1_path, t2_path)
    reg_error = (
        float(raw_reg["registration_error_px"])
        if isinstance(raw_reg, dict)
        else float(raw_reg)
    )
    if reg_error > MAX_REGISTRATION_ERROR_PX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Registration error ({reg_error:.2f} px) exceeds safe quality threshold "
                f"({MAX_REGISTRATION_ERROR_PX:.1f} px)."
            ),
        )

    if not WEIGHTS_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SiameseUNet weights not found at weights/siamese_unet.pth.",
        )

    predict_fn = getattr(infer_cd, "predict_change", None) or getattr(
        infer_cd, "predict_change_mask", None
    )
    if not callable(predict_fn):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Change detection inference function is unavailable.",
        )

    prediction = predict_fn(t1_path, t2_path, WEIGHTS_PATH, threshold=request.threshold)
    mask_array = prediction["binary_mask"] if isinstance(prediction, dict) else prediction
    prob_map = prediction.get("prob_map") if isinstance(prediction, dict) else None
    pred_confidence = (
        float(prediction["confidence"])
        if isinstance(prediction, dict) and "confidence" in prediction
        else 0.0
    )

    if int(np.sum(mask_array > 0)) == 0:
        mask_array, prob_map, pred_confidence = _siamese_encoder_ssim_change(
            t1_path, t2_path, WEIGHTS_PATH, threshold=request.threshold
        )

    h, w = mask_array.shape[:2]
    pixel_area = _estimate_pixel_area_sqm(tile["bbox"], size=w, height=h)
    changed_area_sqm = round(float(np.sum(mask_array > 0)) * pixel_area, 2)
    affine_transform = rasterio_from_bounds(*tile["bbox"], width=w, height=h)
    img_a_rgb = infer_cd._load_rgb_image(t1_path)
    img_b_rgb = infer_cd._load_rgb_image(t2_path)
    mask_geojson = geo_ops.mask_to_geojson(
        mask_array,
        transform=affine_transform,
        crs="EPSG:4326",
        prob_map=prob_map,
        tile_id=tile["tile_id"],
        img_a=img_a_rgb,
        img_b=img_b_rgb,
    )
    comparison_id = tile["comparison_id"]
    mask_url = _save_binary_mask_png(mask_array, comparison_id, img_a=img_a_rgb, img_b=img_b_rgb)

    semantic_transitions: dict[str, int] = {}
    detailed_fn = getattr(infer_cd, "predict_change_detailed", None)
    if SECOND_WEIGHTS_PATH.is_file() and callable(detailed_fn):
        try:
            scd_out = detailed_fn(t1_path, t2_path, weights_path=SECOND_WEIGHTS_PATH)
            if isinstance(scd_out, dict) and isinstance(scd_out.get("transitions"), dict):
                semantic_transitions = {
                    str(k): int(v) for k, v in scd_out["transitions"].items() if int(v) > 0
                }
        except Exception:
            semantic_transitions = {}

    response = ComparisonResponse(
        comparison_id=comparison_id,
        registration_error_px=round(reg_error, 4),
        changed_area_sqm=changed_area_sqm,
        confidence=round(pred_confidence, 4),
        before_image_url=before_url,
        after_image_url=after_url,
        mask_image_url=mask_url,
        change_geojson=mask_geojson,
        semantic_transitions=semantic_transitions,
    )
    if len(_COMPARISON_CACHE) >= 64:
        _COMPARISON_CACHE.pop(next(iter(_COMPARISON_CACHE)))
    _COMPARISON_CACHE[cache_key] = response
    return response


_ensure_static_directories()
_bootstrap_scene_registry()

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


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    """Redirect root URL to interactive Swagger API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health, model availability flags, and indexed tile count."""
    has_faiss = FAISS_INDEX_PATH.is_file() or any(DATA_DIR.rglob("*.faiss"))
    searchable_count = len(_REAL_STAC_TILES) + len(_STAC_TILES) + len(_DYNAMIC_STAC_SCENES)
    count_fn = getattr(search_service, "get_indexed_count", None)
    if callable(count_fn):
        try:
            searchable_count = int(count_fn())
        except (NotImplementedError, FileNotFoundError):
            pass
    return HealthResponse(
        status="ok",
        models={
            "siamese_unet": WEIGHTS_PATH.is_file(),
            "remote_clip": has_faiss,
        },
        indexed_tiles_count=searchable_count,
    )


@app.post("/api/v1/tiles/fetch", response_model=TileFetchResponse)
def fetch_stac_tile_endpoint(request: TileFetchRequest) -> TileFetchResponse:
    """Fetch a real Sentinel-2 L2A Before/After tile pair from Earth Search STAC."""
    try:
        fetch_kwargs: dict[str, Any] = {
            "bbox": request.bbox,
            "date_from": request.date_from,
            "date_to": request.date_to,
            "previews_dir": PREVIEWS_DIR,
            "max_cloud_cover": request.max_cloud_cover,
            "tile_id": request.tile_id,
        }
        if request.span_km is not None:
            fetch_kwargs["span_km"] = request.span_km
        tile = stac_fetcher.fetch_sentinel2_pair(**fetch_kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch Sentinel-2 tile from STAC API: {exc}",
        ) from exc

    _STAC_TILES[tile["tile_id"]] = tile
    _register_tile_scenes(tile)
    stac_fetcher.save_stac_manifest(STAC_MANIFEST_PATH, _STAC_TILES)
    return TileFetchResponse(**tile)


@app.post("/api/v1/search", response_model=SearchResponse)
def search_tiles_endpoint(request: SearchRequest) -> SearchResponse:
    """Search global places via Nominatim + STAC or indexed Sentinel-2 scenes."""
    results = _run_search_pipeline(request)
    return SearchResponse(query=request.query, total=len(results), results=results)


@app.post("/api/v1/comparisons", response_model=ComparisonResponse)
def create_comparison_endpoint(request: ComparisonRequest) -> ComparisonResponse:
    """Run alignment validation and bi-temporal change analysis for any two selected dates."""
    return _run_comparison_pipeline(request)
