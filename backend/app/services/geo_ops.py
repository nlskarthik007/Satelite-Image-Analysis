"""Geospatial utility stubs for CRS checks, registration, and GeoJSON export."""

from pathlib import Path
from typing import Any


def check_crs_match(t1_path: str | Path, t2_path: str | Path) -> bool:
    """Verify that two raster datasets share a compatible Coordinate Reference System."""
    raise NotImplementedError("check_crs_match is not implemented yet.")


def compute_registration_error(t1_path: str | Path, t2_path: str | Path) -> float:
    """Estimate spatial registration error (in pixels or meters) between two rasters."""
    raise NotImplementedError("compute_registration_error is not implemented yet.")


def mask_to_geojson(mask: Any, transform: Any, crs: str | None = None) -> dict[str, Any]:
    """Convert a binary change mask array into a GeoJSON FeatureCollection."""
    raise NotImplementedError("mask_to_geojson is not implemented yet.")
