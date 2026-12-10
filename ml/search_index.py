"""RemoteCLIP + FAISS semantic search index builder and query utilities."""

from pathlib import Path
from typing import Any


def build_search_index(
    tiles_dir: str | Path,
    index_output_path: str | Path,
    model_name: str = "ViT-B-32",
) -> None:
    """Build and persist a FAISS index of RemoteCLIP embeddings for satellite tiles."""
    raise NotImplementedError("build_search_index is not implemented yet.")


def query_search_index(
    query_text: str,
    index_path: str | Path,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Query the FAISS index using a natural-language text prompt."""
    raise NotImplementedError("query_search_index is not implemented yet.")
