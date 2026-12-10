"""Semantic search service stub for querying indexed satellite imagery."""

from backend.app.schemas import SearchRequest, SearchResult


def semantic_search(request: SearchRequest) -> list[SearchResult]:
    """Execute a semantic search query against the satellite tile index."""
    raise NotImplementedError("semantic_search is not implemented yet.")
