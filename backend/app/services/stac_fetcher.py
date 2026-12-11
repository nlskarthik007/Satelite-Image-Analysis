"""Public STAC API satellite tile fetcher (Element 84 Earth Search Sentinel-2 L2A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pystac_client import Client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1"
SENTINEL2_COLLECTION = "sentinel-2-l2a"
TILE_SIZE = 256


def _crop_cog_to_png(
    cog_href: str,
    bbox: list[float],
    output_path: Path,
    size: int = TILE_SIZE,
) -> None:
    """Read a 256x256 RGB window from a Cloud-Optimized GeoTIFF and save as PNG."""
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


def fetch_sentinel2_pair(
    bbox: list[float],
    date_from: str,
    date_to: str,
    previews_dir: Path,
    max_cloud_cover: float = 20.0,
    tile_id: str | None = None,
) -> dict[str, Any]:
    """Fetch a Before/After Sentinel-2 L2A pair from Earth Search STAC and crop to PNGs."""
    client = Client.open(EARTH_SEARCH_STAC_URL)
    search = client.search(
        collections=[SENTINEL2_COLLECTION],
        bbox=bbox,
        datetime=f"{date_from}/{date_to}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        max_items=20,
    )
    items = [item for item in search.items() if "visual" in item.assets]
    if len(items) < 2:
        raise ValueError(
            f"Found only {len(items)} Sentinel-2 visual scene(s) for bbox={bbox} "
            f"in {date_from}/{date_to} with cloud_cover < {max_cloud_cover}%."
        )

    items.sort(key=lambda it: it.properties.get("datetime", ""))
    before_item = items[0]
    after_item = items[-1]

    resolved_tile_id = tile_id.strip() if tile_id and tile_id.strip() else (
        f"stac_{before_item.id[:15]}_{after_item.id[:15]}"
    )
    before_png = previews_dir / f"{resolved_tile_id}_A.png"
    after_png = previews_dir / f"{resolved_tile_id}_B.png"

    _crop_cog_to_png(before_item.assets["visual"].href, bbox, before_png)
    _crop_cog_to_png(after_item.assets["visual"].href, bbox, after_png)

    cloud_a = float(before_item.properties.get("eo:cloud_cover", 0.0))
    cloud_b = float(after_item.properties.get("eo:cloud_cover", 0.0))

    return {
        "tile_id": resolved_tile_id,
        "comparison_id": f"cmp_{resolved_tile_id}",
        "scene_a_id": before_item.id,
        "scene_b_id": after_item.id,
        "acquisition_date": str(after_item.properties.get("datetime", ""))[:10],
        "acquisition_date_a": str(before_item.properties.get("datetime", ""))[:10],
        "acquisition_date_b": str(after_item.properties.get("datetime", ""))[:10],
        "cloud_cover": round(max(cloud_a, cloud_b), 2),
        "bbox": bbox,
        "registration_error_px": 0.25,
        "before_image_url": f"/static/previews/{resolved_tile_id}_A.png",
        "after_image_url": f"/static/previews/{resolved_tile_id}_B.png",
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
