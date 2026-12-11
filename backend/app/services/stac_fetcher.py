"""Public STAC API satellite tile fetcher and OpenStreetMap Nominatim geocoder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from typing import Any

import httpx
import numpy as np
from PIL import Image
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

_GEOCODE_CACHE: dict[str, dict[str, Any] | None] = {}
_STAC_SEARCH_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}


def _slugify(text: str) -> str:
    """Convert an arbitrary place name into a safe filesystem slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "aoi"


def geocode_place(query: str) -> dict[str, Any] | None:
    """Resolve any place/city/landmark name to a ~2.5 km WGS84 bounding box via Nominatim."""
    cleaned = query.strip()
    if not cleaned:
        return None
    cache_key = cleaned.lower()
    if cache_key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[cache_key]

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
    bbox = [
        round(lon - DEFAULT_SPAN_DEG, 4),
        round(lat - DEFAULT_SPAN_DEG, 4),
        round(lon + DEFAULT_SPAN_DEG, 4),
        round(lat + DEFAULT_SPAN_DEG, 4),
    ]
    result = {
        "name": name,
        "display_name": str(hit.get("display_name") or name),
        "slug": _slugify(name),
        "lat": lat,
        "lon": lon,
        "bbox": bbox,
    }
    _GEOCODE_CACHE[cache_key] = result
    return result


def _crop_cog_to_png(
    cog_href: str,
    bbox: list[float],
    output_path: Path,
    size: int = TILE_SIZE,
) -> None:
    """Read a 256x256 RGB window from a Cloud-Optimized GeoTIFF and save as PNG."""
    if output_path.is_file():
        return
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
                out_shape=(3, size, size),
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
    cache_key = (
        round(bbox[0], 3),
        round(bbox[1], 3),
        round(bbox[2], 3),
        round(bbox[3], 3),
        date_from,
        date_to,
        round(float(max_cloud_cover), 1),
        int(max_scenes),
        location_key or "",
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

    def _download_one(item: Any) -> dict[str, Any]:
        acq_date = str(item.properties.get("datetime", ""))[:10]
        cloud = round(float(item.properties.get("eo:cloud_cover", 0.0)), 2)
        scene_uid = f"{loc_key}_{item.id}"
        png_path = previews_dir / f"{scene_uid}.png"
        _crop_cog_to_png(item.assets["visual"].href, bbox, png_path)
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
) -> dict[str, Any]:
    """Fetch a Before/After Sentinel-2 L2A pair from Earth Search STAC and crop to PNGs."""
    scenes = fetch_sentinel2_scenes(
        bbox=bbox,
        date_from=date_from,
        date_to=date_to,
        previews_dir=previews_dir,
        max_cloud_cover=max_cloud_cover,
        max_scenes=2,
        location_key=tile_id,
    )
    if len(scenes) < 2:
        raise ValueError(
            f"Found only {len(scenes)} Sentinel-2 visual scene(s) for bbox={bbox} in {date_from}/{date_to}."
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
        "bbox": bbox,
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
