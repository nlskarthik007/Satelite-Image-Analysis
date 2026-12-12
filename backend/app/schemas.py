"""Pydantic request and response contracts for the sat_TS REST API."""

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class HealthResponse(BaseModel):
    """Service health, model availability, and index status response."""

    status: str = Field(default="ok", description="Overall service status.")
    models: dict[str, bool] = Field(
        default_factory=dict,
        description="Loaded status flags for siamese_unet and second_siamese_unet.",
    )
    indexed_tiles_count: int = Field(
        default=0,
        ge=0,
        description="Total number of tiles available in the search index.",
    )


class SearchRequest(BaseModel):
    """Request payload for semantic satellite tile search."""

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    bbox: list[float] | None = Field(
        default=None,
        description="Optional [min_lon, min_lat, max_lon, max_lat] bounding box (EPSG:4326).",
    )
    date_from: str | None = Field(
        default=None,
        description="Optional inclusive acquisition start date (YYYY-MM-DD).",
    )
    date_to: str | None = Field(
        default=None,
        description="Optional inclusive acquisition end date (YYYY-MM-DD).",
    )
    max_cloud_cover: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional maximum cloud cover percentage (0-100).",
    )
    span_km: float | None = Field(
        default=None,
        ge=1.0,
        le=10.0,
        description="Optional square search tile span in km (1.0-10.0, recommended 2.5).",
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Number of ranked tiles to return.")

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        """Reject whitespace-only search queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank.")
        return cleaned

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        """Validate [min_lon, min_lat, max_lon, max_lat] bounds when supplied."""
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates: [min_lon, min_lat, max_lon, max_lat].")
        min_lon, min_lat, max_lon, max_lat = value
        if min_lon >= max_lon or min_lat >= max_lat:
            raise ValueError("bbox requires min_lon < max_lon and min_lat < max_lat.")
        return value


class SearchResult(BaseModel):
    """Single ranked satellite tile returned by semantic search."""

    tile_id: str
    score: float
    acquisition_date: str | None = None
    cloud_cover: float | None = None
    bbox: list[float] | None = None
    preview_url: str | None = None
    before_image_url: str | None = None
    after_image_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Response payload for semantic satellite tile search."""

    query: str
    total: int
    results: list[SearchResult] = Field(default_factory=list)


class ComparisonRequest(BaseModel):
    """Request payload for bi-temporal change analysis."""

    tile_id: str | None = Field(default=None, description="Paired tile identifier.")
    scene_a_id: str | None = Field(default=None, description="Before (Date A) scene identifier.")
    scene_b_id: str | None = Field(default=None, description="After (Date B) scene identifier.")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Change probability threshold.")

    @model_validator(mode="after")
    def validate_target_pair(self) -> "ComparisonRequest":
        """Ensure either tile_id or both scene_a_id and scene_b_id are provided."""
        has_tile = bool(self.tile_id and self.tile_id.strip())
        has_pair = bool(self.scene_a_id and self.scene_a_id.strip() and self.scene_b_id and self.scene_b_id.strip())
        if not has_tile and not has_pair:
            raise ValueError("Provide either 'tile_id' or both 'scene_a_id' and 'scene_b_id'.")
        return self


class ComparisonResponse(BaseModel):
    """Locked response contract for bi-temporal change analysis."""

    comparison_id: str
    registration_error_px: float
    changed_area_sqm: float
    confidence: float
    before_image_url: str
    after_image_url: str
    mask_image_url: str
    change_geojson: dict[str, Any]
    semantic_transitions: dict[str, int] = Field(
        default_factory=dict,
        description="Optional SECOND semantic 'from -> to' pixel transition counts.",
    )


class TileFetchRequest(BaseModel):
    """Request payload for fetching a real Sentinel-2 Before/After pair via STAC API."""

    bbox: list[float] = Field(
        default=[77.58, 12.96, 77.60, 12.98],
        description="[min_lon, min_lat, max_lon, max_lat] bounding box (EPSG:4326).",
    )
    date_from: str = Field(default="2024-01-01", description="Start date (YYYY-MM-DD).")
    date_to: str = Field(default="2024-12-31", description="End date (YYYY-MM-DD).")
    max_cloud_cover: float = Field(default=20.0, ge=0.0, le=100.0)
    span_km: float | None = Field(
        default=None,
        ge=1.0,
        le=10.0,
        description="Optional square tile span in km (1.0-10.0, recommended 2.5).",
    )
    tile_id: str | None = Field(default=None, description="Optional custom tile identifier.")

    @field_validator("bbox")
    @classmethod
    def validate_fetch_bbox(cls, value: list[float]) -> list[float]:
        """Validate [min_lon, min_lat, max_lon, max_lat] bounds."""
        if len(value) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates: [min_lon, min_lat, max_lon, max_lat].")
        min_lon, min_lat, max_lon, max_lat = value
        if min_lon >= max_lon or min_lat >= max_lat:
            raise ValueError("bbox requires min_lon < max_lon and min_lat < max_lat.")
        return value


class TileFetchResponse(BaseModel):
    """Response payload for a fetched STAC satellite tile pair."""

    tile_id: str
    scene_a_id: str
    scene_b_id: str
    acquisition_date_a: str
    acquisition_date_b: str
    cloud_cover: float
    bbox: list[float]
    before_image_url: str
    after_image_url: str
    source: str = "earth-search-stac"
