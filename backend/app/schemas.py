"""Pydantic request and response schemas for search and change analysis."""

from typing import Any

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request payload for semantic satellite tile search."""

    query: str = Field(..., description="Natural-language search query.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to return.")


class SearchResult(BaseModel):
    """Single semantic search match."""

    tile_id: str
    score: float
    bbox: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ComparisonRequest(BaseModel):
    """Request payload for bi-temporal change analysis."""

    t1_path: str = Field(..., description="Path or URI to pre-change satellite image.")
    t2_path: str = Field(..., description="Path or URI to post-change satellite image.")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Change probability threshold.")


class ComparisonResponse(BaseModel):
    """Response payload containing change mask GeoJSON and summary statistics."""

    geojson: dict[str, Any]
    changed_area_sq_m: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
