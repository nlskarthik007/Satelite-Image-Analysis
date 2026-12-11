"""Public STAC API satellite tile fetcher and OpenStreetMap Nominatim geocoder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import httpx
import numpy as np
from PIL import Image
from pyproj import Geod
from pystac_client import Client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
SENTINEL2_COLLECTION = "sentinel-2-l2a"
TILE_SIZE = 256
DEFAULT_SPAN_DEG = 0.012  # ~2.5 km x 2.5 km at 10 m Sentinel-2 GSD (~256 px)
MIN_SPAN_KM = 1.0
MAX_SPAN_KM = 10.0
DEFAULT_SPAN_KM = 2.5
MIN_TILE_PX = 128
MAX_TILE_PX = 1024

_GEOD = Geod(ellps="WGS84")
_GEOCODE_CACHE: dict[str, dict[str, Any] | None] = {}
_STAC_SEARCH_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}


def _round_to_32(value: float) -> int:
    """Round pixel dimension to nearest multiple of 32 clamped to [MIN_TILE_PX, MAX_TILE_PX]."""
    rounded = int(round(value / 32.0)) * 32
    return max(MIN_TILE_PX, min(MAX_TILE_PX, rounded))


def span_km_to_bbox(lat: float, lon: float, span_km: float) -> list[float]:
    """Build a roughly square WGS84 bounding box of span_km x span_km centered at (lat, lon)."""
    clamped = max(MIN_SPAN_KM, min(MAX_SPAN_KM, float(span_km)))
    half_lat_deg = (clamped / 2.0) / 111.32
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    half_lon_deg = (clamped / 2.0) / (111.32 * cos_lat)
    return [
        round(max(-180.0, lon - half_lon_deg), 4),
        round(max(-90.0, lat - half_lat_deg), 4),
        round(min(180.0, lon + half_lon_deg), 4),
        round(min(90.0, lat + half_lat_deg), 4),
    ]


def compute_output_shape(bbox: list[float], target_gsd_m: float = 10.0) -> tuple[int, int]:
    """Compute (height_px, width_px) at ~10 m/px rounded to multiples of 32."""
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = (min_lat + max_lat) / 2.0
    mid_lon = (min_lon + max_lon) / 2.0
    _, _, width_m = _GEOD.inv(min_lon, mid_lat, max_lon, mid_lat)
    _, _, height_m = _GEOD.inv(mid_lon, min_lat, mid_lon, max_lat)
    raw_w = max(1.0, abs(width_m) / target_gsd_m)
    raw_h = max(1.0, abs(height_m) / target_gsd_m)

    ratio = raw_w / raw_h
    if 0.82 <= ratio <= 1.22:
        side = _round_to_32(max(raw_w, raw_h))
        return side, side

    scale = 1.0
    max_dim = max(raw_w, raw_h)
    if max_dim > MAX_TILE_PX:
        scale = MAX_TILE_PX / max_dim
    elif max_dim < MIN_TILE_PX:
        scale = MIN_TILE_PX / max_dim
    return _round_to_32(raw_h * scale), _round_to_32(raw_w * scale)


def _slugify(text: str) -> str:
    """Convert an arbitrary place name into a safe filesystem slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "aoi"


def geocode_place(query: str, span_km: float | None = None) -> dict[str, Any] | None:
    """Resolve any place/city/landmark name to a WGS84 bounding box via Nominatim."""
    cleaned = query.strip()
    if not cleaned:
        return None
    cache_key = cleaned.lower()
    base = _GEOCODE_CACHE.get(cache_key)
    if cache_key not in _GEOCODE_CACHE:
        try:
            resp = httpx.get(
                NOMINATIM_URL,
                params={"q": cleaned, "format": "json", "limit": 1},
                headers={"User-Agent": "sat_TS/1.0 (geospatial-change-analysis)"},
                timeout=10.0,
            )
            resp.raise_for_status()
            hits = resp.json()
        except Exception:
            _GEOCODE_CACHE[cache_key] = None
            return None

        if not isinstance(hits, list) or not hits:
            _GEOCODE_CACHE[cache_key] = None
            return None

        hit = hits[0]
        lat = float(hit["lat"])
        lon = float(hit["lon"])
        name = str(hit.get("name") or hit.get("display_name", cleaned).split(",")[0]).strip()
        base = {
            "name": name,
            "display_name": str(hit.get("display_name") or name),
            "slug": _slugify(name),
            "lat": lat,
            "lon": lon,
        }
        _GEOCODE_CACHE[cache_key] = base

    if base is None:
        return None

    lat = float(base["lat"])
    lon = float(base["lon"])
    if span_km is not None:
        bbox = span_km_to_bbox(lat, lon, span_km)
    else:
        bbox = [
            round(lon - DEFAULT_SPAN_DEG, 4),
            round(lat - DEFAULT_SPAN_DEG, 4),
            round(lon + DEFAULT_SPAN_DEG, 4),
            round(lat + DEFAULT_SPAN_DEG, 4),
        ]
    return {**base, "bbox": bbox}


def _crop_cog_to_png(
    cog_href: str,
    bbox: list[float],
    output_path: Path,
    size: int = TILE_SIZE,
    out_shape: tuple[int, int] | None = None,
) -> None:
    """Read an RGB window from a Cloud-Optimized GeoTIFF at native 10m scale and save as PNG."""
    if output_path.is_file():
        return
    out_h, out_w = out_shape if out_shape is not None else (size, size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    }
    with rasterio.Env(**gdal_env):
        with rasterio.open(cog_href) as src:
            reproj_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
            window = from_bounds(*reproj_bounds, transform=src.transform)
            bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
            data = src.read(
                bands,
                window=window,
                out_shape=(3, out_h, out_w),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0,
            )

    rgb = np.transpose(data, (1, 2, 0)).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(output_path, format="PNG")


def _select_evenly_spaced(items: list[Any], max_scenes: int) -> list[Any]:
    """Select up to max_scenes items spanning earliest to latest acquisition date."""
    by_date: dict[str, Any] = {}
    for item in items:
        dt = str(item.properties.get("datetime", ""))[:10]
        if not dt:
            continue
        prev = by_date.get(dt)
        if prev is None or float(item.properties.get("eo:cloud_cover", 100.0)) < float(
            prev.properties.get("eo:cloud_cover", 100.0)
        ):
            by_date[dt] = item

    ordered = [by_date[k] for k in sorted(by_date)]
    if len(ordered) <= max_scenes:
        return ordered
    if max_scenes <= 1:
        return [ordered[-1]]

    indices = sorted(
        {round(i * (len(ordered) - 1) / (max_scenes - 1)) for i in range(max_scenes)}
    )
    return [ordered[idx] for idx in indices]


def fetch_sentinel2_scenes(
    bbox: list[float],
    date_from: str,
    date_to: str,
    previews_dir: Path,
    max_cloud_cover: float = 25.0,
    max_scenes: int = 4,
    location_key: str | None = None,
    location_name: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch up to max_scenes cloud-filtered Sentinel-2 dates across [date_from, date_to]."""
    out_h, out_w = compute_output_shape(bbox)
    cache_key = (
        round(bbox[0], 4),
        round(bbox[1], 4),
        round(bbox[2], 4),
        round(bbox[3], 4),
        date_from,
        date_to,
        round(float(max_cloud_cover), 1),
        int(max_scenes),
        location_key or "",
        out_w,
        out_h,
    )
    cached = _STAC_SEARCH_CACHE.get(cache_key)
    if cached is not None and all(Path(s["image_path"]).is_file() for s in cached):
        return [dict(s) for s in cached]

    client = Client.open(EARTH_SEARCH_STAC_URL)
    search = client.search(
        collections=[SENTINEL2_COLLECTION],
        bbox=bbox,
        datetime=f"{date_from}/{date_to}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        max_items=60,
    )
    items = [item for item in search.items() if "visual" in item.assets]
    if not items and max_cloud_cover < 45.0:
        # Retry with relaxed cloud threshold for cloudy regions/short date windows.
        search = client.search(
            collections=[SENTINEL2_COLLECTION],
            bbox=bbox,
            datetime=f"{date_from}/{date_to}",
            query={"eo:cloud_cover": {"lt": 45.0}},
            max_items=60,
        )
        items = [item for item in search.items() if "visual" in item.assets]

    if not items:
        raise ValueError(
            f"No Sentinel-2 visual scenes found for bbox={bbox} in {date_from}/{date_to}."
        )

    chosen = _select_evenly_spaced(items, max_scenes=max_scenes)
    loc_key = location_key or f"aoi_{bbox[0]:.2f}_{bbox[1]:.2f}".replace("-", "m").replace(".", "p")
    loc_label = location_name or loc_key.replace("_", " ").title()
    bbox_sig = hashlib.sha1(
        f"{bbox[0]:.4f},{bbox[1]:.4f},{bbox[2]:.4f},{bbox[3]:.4f}:{out_w}x{out_h}".encode("utf-8")
    ).hexdigest()[:8]

    def _download_one(item: Any) -> dict[str, Any]:
        acq_date = str(item.properties.get("datetime", ""))[:10]
        cloud = round(float(item.properties.get("eo:cloud_cover", 0.0)), 2)
        scene_uid = f"{loc_key}_{bbox_sig}_{item.id}"
        png_path = previews_dir / f"{scene_uid}.png"
        _crop_cog_to_png(item.assets["visual"].href, bbox, png_path, out_shape=(out_h, out_w))
        return {
            "scene_id": scene_uid,
            "stac_item_id": item.id,
            "location_key": loc_key,
            "location_name": f"{loc_label} ({acq_date})",
            "acquisition_date": acq_date,
            "cloud_cover": cloud,
            "bbox": bbox,
            "image_url": f"/static/previews/{scene_uid}.png",
            "image_path": str(png_path),
            "sensor": "Sentinel-2 L2A (STAC)",
            "source": "earth-search-stac",
        }

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(chosen)))) as pool:
        scenes = list(pool.map(_download_one, chosen))

    if len(_STAC_SEARCH_CACHE) >= 32:
        _STAC_SEARCH_CACHE.pop(next(iter(_STAC_SEARCH_CACHE)))
    _STAC_SEARCH_CACHE[cache_key] = [dict(s) for s in scenes]
    return scenes


def fetch_sentinel2_pair(
    bbox: list[float],
    date_from: str,
    date_to: str,
    previews_dir: Path,
    max_cloud_cover: float = 20.0,
    tile_id: str | None = None,
    span_km: float | None = None,
) -> dict[str, Any]:
    """Fetch a Before/After Sentinel-2 L2A pair from Earth Search STAC and crop to PNGs."""
    target_bbox = bbox
    if span_km is not None:
        mid_lon = (bbox[0] + bbox[2]) / 2.0
        mid_lat = (bbox[1] + bbox[3]) / 2.0
        target_bbox = span_km_to_bbox(mid_lat, mid_lon, span_km)

    scenes = fetch_sentinel2_scenes(
        bbox=target_bbox,
        date_from=date_from,
        date_to=date_to,
        previews_dir=previews_dir,
        max_cloud_cover=max_cloud_cover,
        max_scenes=2,
        location_key=tile_id,
    )
    if len(scenes) < 2:
        raise ValueError(
            f"Found only {len(scenes)} Sentinel-2 visual scene(s) for bbox={target_bbox} in {date_from}/{date_to}."
        )

    before_scene, after_scene = scenes[0], scenes[-1]
    resolved_tile_id = tile_id.strip() if tile_id and tile_id.strip() else (
        f"stac_{before_scene['stac_item_id'][:15]}_{after_scene['stac_item_id'][:15]}"
    )
    before_png = previews_dir / f"{resolved_tile_id}_A.png"
    after_png = previews_dir / f"{resolved_tile_id}_B.png"
    Path(before_scene["image_path"]).replace(before_png)
    Path(after_scene["image_path"]).replace(after_png)

    return {
        "tile_id": resolved_tile_id,
        "comparison_id": f"cmp_{resolved_tile_id}",
        "scene_a_id": before_scene["stac_item_id"],
        "scene_b_id": after_scene["stac_item_id"],
        "acquisition_date": after_scene["acquisition_date"],
        "acquisition_date_a": before_scene["acquisition_date"],
        "acquisition_date_b": after_scene["acquisition_date"],
        "cloud_cover": round(max(before_scene["cloud_cover"], after_scene["cloud_cover"]), 2),
        "bbox": target_bbox,
        "registration_error_px": 0.25,
        "before_image_url": f"/static/previews/{resolved_tile_id}_A.png",
        "after_image_url": f"/static/previews/{resolved_tile_id}_B.png",
        "before_path": str(before_png),
        "after_path": str(after_png),
        "source": "earth-search-stac",
    }


def load_stac_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted STAC tile metadata from disk if present."""
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_stac_manifest(manifest_path: Path, tiles: dict[str, dict[str, Any]]) -> None:
    """Persist fetched STAC tile metadata to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(tiles, indent=2), encoding="utf-8")
