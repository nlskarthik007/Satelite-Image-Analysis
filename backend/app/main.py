"""FastAPI backend server, static preview serving, and API orchestration for sat_TS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

from backend.app.schemas import (
    ComparisonRequest,
    ComparisonResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from backend.app.services import geo_ops, search_service
from ml import infer_cd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PREVIEWS_DIR = DATA_DIR / "previews"
OUTPUTS_DIR = DATA_DIR / "outputs"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "siamese_unet.pth"
FAISS_INDEX_PATH = DATA_DIR / "remoteclip.faiss"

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
    """Return deterministic ranked tiles matching query, bbox, and date filters."""
    query_tokens = set(request.query.lower().split())
    scored: list[tuple[float, dict[str, Any]]] = []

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
    for score, tile in scored[: request.top_k]:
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


def _resolve_tile_entry(request: ComparisonRequest) -> dict[str, Any]:
    """Resolve a tile entry by tile_id or (scene_a_id, scene_b_id), raising 404 if absent."""
    if request.tile_id:
        tile = _TILE_BY_ID.get(request.tile_id.strip())
        if tile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tile '{request.tile_id}' was not found.",
            )
        return tile

    pair_key = (request.scene_a_id.strip(), request.scene_b_id.strip())  # type: ignore[union-attr]
    tile = _TILE_BY_PAIR.get(pair_key)
    if tile is None and pair_key[0] in _TILE_BY_ID and pair_key[1] in _TILE_BY_ID:
        tile = _TILE_BY_ID[pair_key[0]]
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
            return list(search_fn(request))
        except NotImplementedError:
            pass
    return _mock_search(request)


def _run_comparison_pipeline(request: ComparisonRequest) -> ComparisonResponse:
    """Orchestrate alignment check, change inference, and GeoJSON export with mock fallback."""
    tile = _resolve_tile_entry(request)
    before_url, after_url = _ensure_mock_tile_previews(tile)
    t1_path = PREVIEWS_DIR / f"{tile['tile_id']}_A.png"
    t2_path = PREVIEWS_DIR / f"{tile['tile_id']}_B.png"

    try:
        reg_error = float(geo_ops.compute_registration_error(t1_path, t2_path))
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

    if callable(predict_fn):
        try:
            prediction = predict_fn(t1_path, t2_path, WEIGHTS_PATH, threshold=request.threshold)
            mask_geojson = geo_ops.mask_to_geojson(prediction, transform=None, crs="EPSG:4326")
            mask_url = _ensure_mock_mask_png(tile, comparison_id)
            return ComparisonResponse(
                comparison_id=comparison_id,
                registration_error_px=round(reg_error, 4),
                changed_area_sqm=float(tile["changed_area_sqm"]),
                confidence=float(tile["confidence"]),
                before_image_url=before_url,
                after_image_url=after_url,
                mask_image_url=mask_url,
                change_geojson=mask_geojson,
            )
        except NotImplementedError:
            pass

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
    searchable_count = sum(1 for entry in _MOCK_CATALOG if entry["searchable"])
    return HealthResponse(
        status="ok",
        models={
            "siamese_unet": WEIGHTS_PATH.exists(),
            "remote_clip": FAISS_INDEX_PATH.exists(),
        },
        indexed_tiles_count=searchable_count,
    )


@app.post("/api/v1/search", response_model=SearchResponse)
def search_tiles_endpoint(request: SearchRequest) -> SearchResponse:
    """Search indexed satellite tiles by natural-language query, AOI bbox, and date range."""
    results = _run_search_pipeline(request)
    return SearchResponse(query=request.query, total=len(results), results=results)


@app.post("/api/v1/comparisons", response_model=ComparisonResponse)
def create_comparison_endpoint(request: ComparisonRequest) -> ComparisonResponse:
    """Run alignment validation and bi-temporal change analysis for a tile or scene pair."""
    return _run_comparison_pipeline(request)
