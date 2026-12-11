"""Tests for RemoteCLIP + FAISS search index building and querying."""

from pathlib import Path
import sys

import numpy as np
import open_clip
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.search_index import DEFAULT_WEIGHTS_PATH, build_index, load_index, load_weights_into_model

WEIGHTS_DIR = PROJECT_ROOT / "weights"


def _find_weights() -> Path | None:
    if DEFAULT_WEIGHTS_PATH.is_file():
        return DEFAULT_WEIGHTS_PATH
    for pattern in ("*RemoteCLIP*.pt", "*RemoteCLIP*.pth", "*RemoteCLIP*.safetensors", "*.pt"):
        matches = sorted(
            path
            for path in WEIGHTS_DIR.glob(pattern)
            if path.is_file() and not path.name.lower().startswith("siamese_unet")
        )
        if matches:
            return matches[0]
    return None


WEIGHTS_PATH = _find_weights()
REQUIRED_KEYS = {
    "tile_id",
    "scene_id",
    "acquisition_date",
    "sensor",
    "cloud_cover",
    "bbox",
    "image_a_uri",
    "image_b_uri",
}


@pytest.mark.skipif(WEIGHTS_PATH is None, reason="RemoteCLIP ViT-B-32 weights not present in weights/")
def test_build_and_query_search_index(tmp_path: Path) -> None:
    """Build index from 12 synthetic 256x256 pairs and verify vectors, scores, and metadata."""
    tiles_dir = tmp_path / "tiles"
    dir_a = tiles_dir / "A"
    dir_b = tiles_dir / "B"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    rng = np.random.default_rng(42)
    expected_ids: list[str] = []
    for idx in range(12):
        fname = f"synth_scene_{idx:02d}.png"
        expected_ids.append(f"synth_scene_{idx:02d}")
        arr_a = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        arr_b = np.zeros((256, 256, 3), dtype=np.uint8)
        arr_b[:, :, idx % 3] = (idx * 20 + 20) % 256
        arr_b[idx * 16 : idx * 16 + 48, idx * 16 : idx * 16 + 48, :] = 255
        Image.fromarray(arr_a).save(dir_a / fname)
        Image.fromarray(arr_b).save(dir_b / fname)

    expected_ids.sort()
    out_dir = tmp_path / "out"
    build_index(
        tiles_dir=tiles_dir,
        out_dir=out_dir,
        weights=WEIGHTS_PATH,
        limit=500,
        seed=0,
    )

    index, meta = load_index(out_dir)
    assert index.ntotal == len(meta) == 12

    norms: list[float] = []
    top1_scores: list[float] = []
    for row_idx in range(index.ntotal):
        vec = index.reconstruct(row_idx).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        norms.append(norm)
        assert abs(norm - 1.0) < 1e-4

        scores, indices = index.search(vec.reshape(1, -1), 1)
        top1_idx = int(indices[0][0])
        top1_score = float(scores[0][0])
        top1_scores.append(top1_score)
        assert top1_idx == row_idx
        assert abs(top1_score - 1.0) < 1e-4

    print(
        f"\n[search_index] ntotal={index.ntotal}, dim={index.d}, "
        f"norm_min={min(norms):.6f}, norm_max={max(norms):.6f}, "
        f"self_score_min={min(top1_scores):.6f}, self_score_max={max(top1_scores):.6f}"
    )

    assert [item["tile_id"] for item in meta] == expected_ids
    for item in meta:
        assert REQUIRED_KEYS.issubset(item.keys())
        assert item["sensor"] == "LEVIR-CD+"
        assert item["acquisition_date"] is None
        assert item["cloud_cover"] is None
        assert item["placeholder_geo"] is True
        assert len(item["bbox"]) == 4
        assert item["image_b_uri"].endswith(f"{item['tile_id']}.png")


@pytest.mark.skipif(WEIGHTS_PATH is None, reason="RemoteCLIP ViT-B-32 weights not present in weights/")
def test_weights_actually_modify_parameters() -> None:
    """Verify loading RemoteCLIP weights changes visual and text parameters."""
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32")
    visual_before = model.visual.conv1.weight.detach().clone()
    text_before = model.token_embedding.weight.detach().clone()

    missing_keys, unexpected_keys = load_weights_into_model(model, WEIGHTS_PATH)
    assert missing_keys == []

    visual_after = model.visual.conv1.weight.detach().clone()
    text_after = model.token_embedding.weight.detach().clone()

    visual_diff = float((visual_after - visual_before).abs().max().item())
    text_diff = float((text_after - text_before).abs().max().item())
    print(
        f"\n[weights_verify] missing={len(missing_keys)}, unexpected={len(unexpected_keys)}, "
        f"visual_conv1_max_diff={visual_diff:.6f}, token_emb_max_diff={text_diff:.6f}"
    )

    assert not torch.equal(visual_before, visual_after)
    assert not torch.equal(text_before, text_after)
    assert visual_diff > 0.0
    assert text_diff > 0.0
