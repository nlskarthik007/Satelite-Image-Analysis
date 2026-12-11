"""Semantic search service powered by RemoteCLIP + FAISS with spatial/date filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.schemas import SearchRequest, SearchResult
from ml import search_index

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
DATES_MANIFEST_PATH = DATA_DIR / "tiles_dates.json"


def _bboxes_intersect(box_a: list[float], box_b: list[float]) -> bool:
    """Return True when two [min_lon, min_lat, max_lon, max_lat] boxes overlap."""
    return (
        box_a[2] >= box_b[0]
        and box_a[0] <= box_b[2]
        and box_a[3] >= box_b[1]
        and box_a[1] <= box_b[3]
    )


def _to_static_url(uri: str) -> str:
    """Convert a data-relative URI like data/tiles/A/foo.png to /static/tiles/A/foo.png."""
    cleaned = uri.replace("\\", "/").lstrip("/")
    if cleaned.startswith("data/"):
        cleaned = cleaned[len("data/"):]
    return f"/static/{cleaned}"


def _to_abs_path(uri: str) -> str:
    """Resolve a data-relative or repo-relative URI to an absolute local path."""
    path = Path(uri)
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / uri).resolve())


def _load_dates_lookup() -> dict[str, dict[str, Any]]:
    """Load optional per-tile Before/After dates saved during STAC indexing."""
    if not DATES_MANIFEST_PATH.is_file():
        return {}
    try:
        raw = json.loads(DATES_MANIFEST_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_indexed_count() -> int:
    """Return the number of tiles currently stored in the FAISS index."""
    index, _ = search_index.load_index(DATA_DIR)
    return int(index.ntotal)


def search_tiles(
    query: str,
    bbox: list[float] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    top_k: int = 5,
) -> list[SearchResult]:
    """Query RemoteCLIP + FAISS, apply spatial/date filters, and emit paired scenes."""
    index, meta = search_index.load_index(DATA_DIR)
    if index.ntotal <= 0 or not meta:
        return []

    query_vec = search_index.encode_text(query).reshape(1, -1)
    scores, indices = index.search(query_vec, int(index.ntotal))
    dates_lookup = _load_dates_lookup()

    results: list[SearchResult] = []
    for score, row_idx in zip(scores[0], indices[0]):
        if row_idx < 0 or row_idx >= len(meta):
            continue
        if len(results) >= top_k:
            break

        record = meta[int(row_idx)]
        tile_id = str(record["tile_id"])
        rec_bbox = record.get("bbox")
        if bbox is not None and rec_bbox is not None and not _bboxes_intersect(rec_bbox, bbox):
            continue

        extra = dates_lookup.get(tile_id, {})
        acq_after = str(extra.get("acquisition_date_b") or record.get("acquisition_date") or "2024-12-01")
        acq_before = str(extra.get("acquisition_date_a") or "2023-06-01")
        if date_from and acq_after < date_from:
            continue
        if date_to and acq_before > date_to:
            continue

        uri_a = str(record["image_a_uri"])
        uri_b = str(record["image_b_uri"])
        before_url = _to_static_url(uri_a)
        after_url = _to_static_url(uri_b)
        before_path = _to_abs_path(uri_a)
        after_path = _to_abs_path(uri_b)

        scene_a_id = str(extra.get("scene_a_id") or f"{tile_id}_A")
        scene_b_id = str(extra.get("scene_b_id") or f"{tile_id}_B")
        sensor = str(record.get("sensor") or "Sentinel-2 L2A")
        cloud_cover = record.get("cloud_cover")
        label_base = tile_id.replace("_", " ").title()

        for scene_id, acq, img_url, label in (
            (scene_a_id, acq_before, before_url, "Before"),
            (scene_b_id, acq_after, after_url, "After"),
        ):
            if len(results) >= top_k:
                break
            results.append(
                SearchResult(
                    tile_id=scene_id,
                    score=round(float(score), 4),
                    acquisition_date=acq,
                    cloud_cover=float(cloud_cover) if cloud_cover is not None else None,
                    bbox=rec_bbox,
                    preview_url=img_url,
                    before_image_url=before_url,
                    after_image_url=after_url,
                    metadata={
                        "scene_a_id": scene_a_id,
                        "scene_b_id": scene_b_id,
                        "location_key": tile_id,
                        "location_name": f"{label_base} ({label})",
                        "sensor": sensor,
                        "acquisition_date": acq,
                        "cloud_cover_pct": float(cloud_cover) if cloud_cover is not None else None,
                        "image_url": img_url,
                        "before_image_url": before_url,
                        "after_image_url": after_url,
                        "before_path": before_path,
                        "after_path": after_path,
                        "raster_path": scene_id,
                        "tags": [w for w in tile_id.split("_") if w],
                        "source": "remoteclip-faiss",
                    },
                )
            )

    return results


def semantic_search(request: SearchRequest) -> list[SearchResult]:
    """Execute a semantic search request against the RemoteCLIP + FAISS index."""
    return search_tiles(
        query=request.query,
        bbox=request.bbox,
        date_from=request.date_from,
        date_to=request.date_to,
        top_k=request.top_k,
    )
