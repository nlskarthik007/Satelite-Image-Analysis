"""Inference utilities for bi-temporal satellite change detection."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import torch

from ml.model import SiameseUNet

DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "siamese_unet.pth"
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_MODEL_CACHE: dict[tuple[str, str], tuple[SiameseUNet, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Clear the cached SiameseUNet models (primarily for testing)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _resolve_device(device: str | None = None) -> torch.device:
    """Select the target inference device."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_cached_model(
    weights_path: Path,
    device: torch.device,
) -> tuple[SiameseUNet, dict[str, Any]]:
    """Load and cache SiameseUNet weights once per (resolved_path, device)."""
    resolved = weights_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"SiameseUNet checkpoint not found at '{resolved}'. "
            "Train via ml/train_cd.py or place siamese_unet.pth in weights/."
        )

    cache_key = (str(resolved), str(device))
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        ckpt = torch.load(resolved, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            config = dict(ckpt.get("model_config", {}))
        else:
            state_dict = ckpt
            config = {}

        in_channels = int(config.get("in_channels", 3))
        num_classes = int(config.get("num_classes", 1))
        model = SiameseUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained_backbone=False,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        meta = {
            "norm_mean": tuple(config.get("norm_mean", IMAGENET_MEAN)),
            "norm_std": tuple(config.get("norm_std", IMAGENET_STD)),
            "patch_size": int(config.get("patch_size", 256)),
        }
        _MODEL_CACHE[cache_key] = (model, meta)
        return model, meta


def _scale_non_uint8_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale uint16/float GeoTIFF RGB bands into uint8 [0, 255] via 2-98% stretch."""
    arr_f = arr.astype(np.float32)
    valid = np.isfinite(arr_f)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo = float(np.percentile(arr_f[valid], 2.0))
    hi = float(np.percentile(arr_f[valid], 98.0))
    if hi <= lo:
        return np.clip(arr_f, 0, 255).astype(np.uint8)
    scaled = np.clip((arr_f - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def _load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load an aligned satellite image (PNG/JPEG/GeoTIFF) as (H, W, 3) uint8 RGB."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: '{path}'.")

    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio

            with rasterio.open(path) as src:
                band_count = min(3, src.count)
                data = src.read(list(range(1, band_count + 1)))  # (C, H, W)
                if band_count == 1:
                    data = np.repeat(data, 3, axis=0)
                elif band_count == 2:
                    data = np.concatenate([data, data[:1]], axis=0)
                hwc = np.transpose(data, (1, 2, 0))
                if hwc.dtype == np.uint8:
                    return hwc
                return _scale_non_uint8_to_uint8(hwc)
        except ImportError:
            pass

    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _prepare_tensor(
    rgb: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    """Normalize an (H, W, 3) uint8 array into a (1, 3, H, W) float32 tensor."""
    arr = rgb.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr = np.array(std, dtype=np.float32)
    arr = (arr - mean_arr) / std_arr
    chw = np.ascontiguousarray(arr.transpose(2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def _compute_tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Return sliding-window start offsets covering [0, length) cleanly."""
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


@torch.no_grad()
def _infer_prob_map(
    model: SiameseUNet,
    img_a: np.ndarray,
    img_b: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    tile_size: int = 256,
    tile_overlap: int = 32,
) -> np.ndarray:
    """Run SiameseUNet inference with fast-path for 256x256 and tiled inference otherwise."""
    h, w, _ = img_a.shape

    if h == tile_size and w == tile_size:
        t1 = _prepare_tensor(img_a, mean, std).to(device)
        t2 = _prepare_tensor(img_b, mean, std).to(device)
        probs = torch.sigmoid(model(t1, t2))[0, 0].detach().cpu().numpy()
        return np.clip(probs.astype(np.float32), 0.0, 1.0)

    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        pad_mode = "reflect" if h > 1 and w > 1 else "edge"
        img_a_pad = np.pad(img_a, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
        img_b_pad = np.pad(img_b, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
    else:
        img_a_pad = img_a
        img_b_pad = img_b

    hp, wp, _ = img_a_pad.shape
    stride = max(1, tile_size - tile_overlap)
    y_starts = _compute_tile_starts(hp, tile_size, stride)
    x_starts = _compute_tile_starts(wp, tile_size, stride)

    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    weight_sum = np.zeros((hp, wp), dtype=np.float32)

    for y in y_starts:
        for x in x_starts:
            patch_a = img_a_pad[y : y + tile_size, x : x + tile_size]
            patch_b = img_b_pad[y : y + tile_size, x : x + tile_size]
            t1 = _prepare_tensor(patch_a, mean, std).to(device)
            t2 = _prepare_tensor(patch_b, mean, std).to(device)
            patch_prob = torch.sigmoid(model(t1, t2))[0, 0].detach().cpu().numpy()
            prob_sum[y : y + tile_size, x : x + tile_size] += patch_prob.astype(np.float32)
            weight_sum[y : y + tile_size, x : x + tile_size] += 1.0

    prob_map = prob_sum / np.maximum(weight_sum, 1.0)
    return np.clip(prob_map[:h, :w].astype(np.float32), 0.0, 1.0)


def _apply_morphological_cleanup(mask: np.ndarray, min_area_px: int = 16) -> np.ndarray:
    """Remove isolated speckle noise using 3x3 opening/closing and min-area filtering."""
    import cv2

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    if min_area_px <= 1:
        return (cleaned > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    filtered = np.zeros_like(cleaned, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area_px:
            filtered[labels == label_id] = 1
    return filtered


def predict_change(
    img_a_path: str | Path,
    img_b_path: str | Path,
    weights_path: str | Path | float | None = None,
    threshold: float = 0.5,
    *,
    clean_mask: bool = False,
    min_area_px: int = 16,
    tile_size: int = 256,
    tile_overlap: int = 32,
    device: str | None = None,
) -> dict[str, Any]:
    """Run SiameseUNet change detection on an aligned image pair.

    Accepts both the 2-path Member 1 Guide signature ``predict_change(a, b, threshold=0.5)``
    and the 3-arg backend signature ``predict_change(a, b, weights_path, threshold=0.5)``.

    Returns:
        Dictionary matching the backend contract:
        - ``binary_mask``: ``np.ndarray`` of shape ``(H, W)``, ``uint8`` in ``{0, 1}``
        - ``prob_map``: ``np.ndarray`` of shape ``(H, W)``, ``float32`` in ``[0.0, 1.0]``
        - ``confidence``: ``float``, mean probability over detected change pixels (0.0 if none)
    """
    # Support positional 3rd argument when a caller passes threshold as 3rd arg.
    if isinstance(weights_path, (int, float)) and not isinstance(weights_path, bool):
        threshold = float(weights_path)
        resolved_weights = DEFAULT_WEIGHTS_PATH
    elif weights_path is None:
        resolved_weights = DEFAULT_WEIGHTS_PATH
    else:
        resolved_weights = Path(weights_path)

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")

    img_a = _load_rgb_image(img_a_path)
    img_b = _load_rgb_image(img_b_path)
    if img_a.shape != img_b.shape:
        raise ValueError(
            f"Aligned image pair required, got shapes {img_a.shape} vs {img_b.shape}."
        )

    target_device = _resolve_device(device)
    model, meta = _load_cached_model(resolved_weights, target_device)

    prob_map = _infer_prob_map(
        model=model,
        img_a=img_a,
        img_b=img_b,
        mean=meta["norm_mean"],
        std=meta["norm_std"],
        device=target_device,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )

    binary_mask = (prob_map >= threshold).astype(np.uint8)
    if clean_mask:
        binary_mask = _apply_morphological_cleanup(binary_mask, min_area_px=min_area_px)

    changed_pixels = prob_map[binary_mask == 1]
    confidence = float(changed_pixels.mean()) if changed_pixels.size > 0 else 0.0
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return {
        "binary_mask": binary_mask,
        "prob_map": prob_map,
        "confidence": confidence,
    }


def predict_change_mask(
    t1_path: str | Path,
    t2_path: str | Path,
    weights_path: str | Path | None = None,
    threshold: float = 0.5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Alias for ``predict_change`` matching the initial ml/infer_cd.py stub."""
    return predict_change(
        img_a_path=t1_path,
        img_b_path=t2_path,
        weights_path=weights_path,
        threshold=threshold,
        **kwargs,
    )


def predict_change_detailed(
    img_a_path: str | Path,
    img_b_path: str | Path,
    weights_path: str | Path | None = None,
    threshold: float = 0.5,
    *,
    clean_mask: bool = True,
    min_area_px: int = 16,
    device: str | None = None,
) -> dict[str, Any]:
    """Extended diagnostic inference with region stats, confidence tier, and plain-diff baseline."""
    import cv2

    base = predict_change(
        img_a_path=img_a_path,
        img_b_path=img_b_path,
        weights_path=weights_path,
        threshold=threshold,
        clean_mask=clean_mask,
        min_area_px=min_area_px,
        device=device,
    )
    binary_mask = base["binary_mask"]
    changed_pixel_count = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)
    changed_fraction = float(changed_pixel_count / max(1, total_pixels))

    num_labels, _ = cv2.connectedComponents(binary_mask, connectivity=8)
    region_count = max(0, int(num_labels - 1))

    conf = base["confidence"]
    if changed_pixel_count == 0 or conf < 0.65:
        tier = "low"
    elif conf < 0.80 or changed_pixel_count < 40:
        tier = "medium"
    else:
        tier = "high"

    # Simple classical RGB baseline for visual/demo comparison ("plain subtraction").
    img_a = _load_rgb_image(img_a_path).astype(np.float32) / 255.0
    img_b = _load_rgb_image(img_b_path).astype(np.float32) / 255.0
    rgb_dist = np.linalg.norm(img_b - img_a, axis=-1)
    med = float(np.median(rgb_dist))
    mad = float(np.median(np.abs(rgb_dist - med))) + 1e-6
    robust_z = (rgb_dist - med) / (1.4826 * mad)
    plain_diff_mask = (robust_z > 3.0).astype(np.uint8)

    return {
        **base,
        "changed_pixel_count": changed_pixel_count,
        "changed_fraction": changed_fraction,
        "region_count": region_count,
        "confidence_tier": tier,
        "plain_diff_mask": plain_diff_mask,
    }
