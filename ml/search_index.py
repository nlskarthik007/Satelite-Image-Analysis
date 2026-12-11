"""RemoteCLIP + FAISS semantic search index builder and query utilities."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import faiss
from huggingface_hub import HfApi, constants as hf_constants, hf_hub_download
import numpy as np
import open_clip
from PIL import Image
import torch

MODEL_NAME = "ViT-B-32"
HF_REPO_ID = "chendelong/RemoteCLIP"
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "RemoteCLIP-ViT-B-32.pt"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
BATCH_SIZE = 32

_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any, Any, torch.device]] = {}
_CACHE_LOCK = threading.Lock()


def _resolve_device() -> torch.device:
    """Use CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Normalize raw or wrapped checkpoints into a plain state_dict."""
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(checkpoint).__name__}")

    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        cleaned[clean_key] = value
    return cleaned


def ensure_weights(weights_path: str | Path) -> Path:
    """Return local weights path, downloading RemoteCLIP ViT-B-32 from HF if missing."""
    target = Path(weights_path)
    if target.is_file():
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files(HF_REPO_ID, repo_type="model")
    ckpt_candidates = [
        f for f in repo_files if "ViT-B-32" in f and f.endswith((".pt", ".pth", ".safetensors"))
    ]
    if not ckpt_candidates:
        raise FileNotFoundError(
            f"No ViT-B-32 checkpoint found in Hugging Face repo '{HF_REPO_ID}': {repo_files}"
        )
    ckpt_filename = ckpt_candidates[0]
    try:
        downloaded_str = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=ckpt_filename,
            local_dir=str(target.parent),
        )
    except Exception:
        # Fall back to standard HTTPS if hf_xet CAS endpoint is unreachable/blocked.
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        hf_constants.HF_HUB_DISABLE_XET = True
        downloaded_str = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=ckpt_filename,
            local_dir=str(target.parent),
        )
    downloaded = Path(downloaded_str)
    if downloaded.resolve() != target.resolve() and downloaded.is_file():
        downloaded.replace(target)
    return target


def load_weights_into_model(
    model: torch.nn.Module,
    weights_path: str | Path,
) -> tuple[list[str], list[str]]:
    """Load checkpoint state_dict into model, verify zero missing keys, and report."""
    resolved = Path(weights_path).resolve()
    try:
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)

    state_dict = _extract_state_dict(checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)

    print(
        f"load_state_dict: missing_keys={len(missing_keys)}, "
        f"unexpected_keys={len(unexpected_keys)}"
    )
    if missing_keys:
        print(f"  first missing_keys (up to 5): {missing_keys[:5]}")
    if unexpected_keys:
        print(f"  first unexpected_keys (up to 5): {unexpected_keys[:5]}")

    if missing_keys:
        raise RuntimeError(
            f"RemoteCLIP weights did not load properly from {resolved}: "
            f"{len(missing_keys)} missing keys (first 5: {missing_keys[:5]})."
        )

    print(f"RemoteCLIP weights loaded from {resolved}")
    return missing_keys, unexpected_keys


def load_remoteclip(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
) -> tuple[Any, Any, Any, torch.device]:
    """Load and cache RemoteCLIP ViT-B-32 model, preprocess, tokenizer, and device."""
    device = _resolve_device()
    resolved_weights = ensure_weights(weights_path).resolve()
    cache_key = (str(resolved_weights), str(device))

    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME)
        load_weights_into_model(model, resolved_weights)
        model = model.to(device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(MODEL_NAME)

        bundle = (model, preprocess, tokenizer, device)
        _MODEL_CACHE[cache_key] = bundle
        return bundle


def encode_text(
    query: str,
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
) -> np.ndarray:
    """Encode a text query into an L2-normalized float32 RemoteCLIP embedding vector."""
    model, _, tokenizer, device = load_remoteclip(weights_path)
    tokens = tokenizer([query]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return np.ascontiguousarray(text_features[0].detach().cpu().numpy(), dtype=np.float32)


def _find_matched_pairs(tiles_dir: Path, limit: int, seed: int) -> list[str]:
    """Find sorted matched filenames present in both tiles_dir/A and tiles_dir/B."""
    dir_a = tiles_dir / "A"
    dir_b = tiles_dir / "B"
    if not dir_a.is_dir() or not dir_b.is_dir():
        raise FileNotFoundError(f"Expected both '{dir_a}' and '{dir_b}' directories to exist.")

    names_a = {
        p.name for p in dir_a.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    names_b = {
        p.name for p in dir_b.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    matched = sorted(names_a & names_b)
    if not matched:
        raise ValueError(f"No matched image pairs found between '{dir_a}' and '{dir_b}'.")

    if limit > 0 and len(matched) > limit:
        matched = sorted(random.Random(seed).sample(matched, limit))
    return matched


def _derive_scene_id(stem: str) -> str:
    """Extract scene prefix from a tile stem when present, otherwise return the stem."""
    without_tile_suffix = re.sub(r"_r\d+_c\d+$", "", stem)
    if without_tile_suffix != stem:
        return without_tile_suffix
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def _placeholder_bbox(idx: int, cols: int = 20, step: float = 0.005) -> list[float]:
    """Generate a deterministic placeholder WGS84 bounding box on a small grid."""
    row = idx // cols
    col = idx % cols
    min_lon = round(-97.8 + col * step, 6)
    min_lat = round(30.2 + row * step, 6)
    max_lon = round(min_lon + step, 6)
    max_lat = round(min_lat + step, 6)
    return [min_lon, min_lat, max_lon, max_lat]


def _relative_uri(path: Path, tiles_dir: Path) -> str:
    """Return a forward-slash relative path for tile URIs."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().relative_to(tiles_dir.resolve().parent).as_posix()


def _load_manifest(manifest_path: str | Path | None) -> dict[str, dict[str, str]]:
    """Load optional CSV manifest keyed by tile_id."""
    if manifest_path is None:
        return {}
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    records: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            tile_id = (row.get("tile_id") or "").strip()
            if tile_id:
                records[tile_id] = row
    return records


def _build_metadata_record(
    idx: int,
    filename: str,
    tiles_dir: Path,
    manifest: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Construct metadata record aligned with a FAISS row."""
    stem = Path(filename).stem
    image_a_uri = _relative_uri(tiles_dir / "A" / filename, tiles_dir)
    image_b_uri = _relative_uri(tiles_dir / "B" / filename, tiles_dir)

    row = manifest.get(stem)
    if row is not None:
        acq = (row.get("acquisition_date") or "").strip() or None
        cloud_raw = (row.get("cloud_cover") or "").strip()
        cloud = float(cloud_raw) if cloud_raw != "" else None
        scene_id = (row.get("scene_id") or "").strip() or _derive_scene_id(stem)
        sensor = (row.get("sensor") or "").strip() or "Sentinel-2"
        bbox = [
            float(row["min_lon"]),
            float(row["min_lat"]),
            float(row["max_lon"]),
            float(row["max_lat"]),
        ]
        return {
            "tile_id": stem,
            "scene_id": scene_id,
            "acquisition_date": acq,
            "sensor": sensor,
            "cloud_cover": cloud,
            "bbox": bbox,
            "image_a_uri": image_a_uri,
            "image_b_uri": image_b_uri,
        }

    return {
        "tile_id": stem,
        "scene_id": _derive_scene_id(stem),
        "acquisition_date": None,
        "sensor": "LEVIR-CD+",
        "cloud_cover": None,
        "bbox": _placeholder_bbox(idx),
        "placeholder_geo": True,
        "image_a_uri": image_a_uri,
        "image_b_uri": image_b_uri,
    }


def _encode_images(
    image_paths: list[Path],
    model: Any,
    preprocess: Any,
    device: torch.device,
) -> np.ndarray:
    """Encode images in batches of 32 into L2-normalized float32 embeddings."""
    chunks: list[np.ndarray] = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        tensors = []
        for img_path in batch_paths:
            with Image.open(img_path) as img:
                tensors.append(preprocess(img.convert("RGB")))
        batch_tensor = torch.stack(tensors, dim=0).to(device)
        with torch.no_grad():
            features = model.encode_image(batch_tensor)
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        chunks.append(features.detach().cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(chunks, axis=0)
    return np.ascontiguousarray(embeddings, dtype=np.float32)


def build_index(
    tiles_dir: str | Path = "data/tiles",
    out_dir: str | Path = "data",
    weights: str | Path = DEFAULT_WEIGHTS_PATH,
    limit: int = 500,
    manifest: str | Path | None = None,
    seed: int = 0,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Build FAISS IndexFlatIP and aligned metadata JSON from paired tiles."""
    t_start = time.perf_counter()
    tiles_path = Path(tiles_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model, preprocess, _, device = load_remoteclip(weights)
    matched = _find_matched_pairs(tiles_path, limit=limit, seed=seed)
    manifest_map = _load_manifest(manifest)

    image_b_paths = [tiles_path / "B" / name for name in matched]
    embeddings = _encode_images(image_b_paths, model, preprocess, device)

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_path = out_path / "tiles.faiss"
    meta_path = out_path / "tiles_meta.json"
    faiss.write_index(index, str(faiss_path))

    metadata = [
        _build_metadata_record(idx, name, tiles_path, manifest_map)
        for idx, name in enumerate(matched)
    ]
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    faiss_size = faiss_path.stat().st_size
    meta_size = meta_path.stat().st_size
    print(
        f"Indexed {index.ntotal} tiles | dim={dim} | "
        f"tiles.faiss={faiss_size} bytes ({faiss_size / 1024:.1f} KB) | "
        f"tiles_meta.json={meta_size} bytes ({meta_size / 1024:.1f} KB) | "
        f"time={elapsed:.2f}s"
    )
    return index, metadata


def load_index(out_dir: str | Path = "data") -> tuple[faiss.Index, list[dict[str, Any]]]:
    """Load persisted FAISS index and aligned metadata from out_dir."""
    base = Path(out_dir)
    faiss_path = base / "tiles.faiss"
    meta_path = base / "tiles_meta.json"
    if not faiss_path.is_file():
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Tile metadata file not found: {meta_path}")

    index = faiss.read_index(str(faiss_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return index, meta


def build_search_index(
    tiles_dir: str | Path,
    index_output_path: str | Path,
    model_name: str = MODEL_NAME,
) -> None:
    """Compatibility wrapper to build FAISS index and metadata in index_output_path's parent."""
    _ = model_name
    out_dir = Path(index_output_path).parent
    build_index(tiles_dir=tiles_dir, out_dir=out_dir)


def query_search_index(
    query_text: str,
    index_path: str | Path,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Query a persisted FAISS index and return top_k metadata records with scores."""
    out_dir = Path(index_path).parent
    index, meta = load_index(out_dir)
    query_vec = encode_text(query_text).reshape(1, -1)
    k = min(top_k, index.ntotal)
    if k <= 0:
        return []
    scores, indices = index.search(query_vec, k)
    results: list[dict[str, Any]] = []
    for score, row_idx in zip(scores[0], indices[0]):
        if row_idx < 0:
            continue
        item = dict(meta[int(row_idx)])
        item["score"] = float(score)
        results.append(item)
    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building the RemoteCLIP FAISS index."""
    parser = argparse.ArgumentParser(description="Build RemoteCLIP + FAISS search index.")
    parser.add_argument("--tiles-dir", type=str, default="data/tiles", help="Directory with A/ and B/ tiles.")
    parser.add_argument("--out-dir", type=str, default="data", help="Output directory for tiles.faiss and tiles_meta.json.")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS_PATH), help="Path to RemoteCLIP ViT-B-32 checkpoint.")
    parser.add_argument("--limit", type=int, default=500, help="Maximum number of tile pairs to index.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional CSV manifest for Sentinel-2 metadata.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling when pairs exceed --limit.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    build_index(
        tiles_dir=args.tiles_dir,
        out_dir=args.out_dir,
        weights=args.weights,
        limit=args.limit,
        manifest=args.manifest,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
