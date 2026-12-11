"""Inference utilities for binary and semantic bi-temporal satellite change detection."""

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
import torch.nn as nn

from ml.model import SECOND_CLASSES, SemanticSiameseUNet, SiameseUNet

DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "weights" / "siamese_unet.pth"
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_MODEL_CACHE: dict[tuple[str, str], tuple[nn.Module, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Clear the cached change detection models (primarily for testing)."""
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
) -> tuple[nn.Module, dict[str, Any]]:
    """Load and cache SiameseUNet or SemanticSiameseUNet once per (resolved_path, device)."""
    resolved = weights_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Change detection checkpoint not found at '{resolved}'. "
            "Train via ml/train_cd.py or ml/train_scd.py, or place weights in weights/."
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
        is_semantic = (
            config.get("arch") == "SemanticSiameseUNet"
            or any(k.startswith("semantic_decoder.") for k in state_dict)
        )

        if is_semantic:
            sem_classes = tuple(config.get("semantic_classes", SECOND_CLASSES))
            model: nn.Module = SemanticSiameseUNet(
                in_channels=in_channels,
                num_semantic_classes=int(config.get("num_semantic_classes", len(sem_classes))),
                pretrained_backbone=False,
            )
        else:
            sem_classes = ()
            model = SiameseUNet(
                in_channels=in_channels,
                num_classes=int(config.get("num_classes", 1)),
                pretrained_backbone=False,
            )

        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        meta = {
            "is_semantic": is_semantic,
            "semantic_classes": sem_classes,
            "norm_mean": tuple(config.get("norm_mean", IMAGENET_MEAN)),
            "norm_std": tuple(config.get("norm_std", IMAGENET_STD)),
            "patch_size": int(config.get("patch_size", 256)),
            "best_threshold": float(config.get("best_threshold", 0.5)),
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
                data = src.read(list(range(1, band_count + 1)))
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


def _forward_patch(
    model: nn.Module,
    t1: torch.Tensor,
    t2: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Run one forward pass returning prob_map (H, W) and optional semantic prob maps."""
    out = model(t1, t2)
    if isinstance(out, tuple):
        c_logits, sa_logits, sb_logits = out
        prob = torch.sigmoid(c_logits)[0, 0].detach().cpu().numpy().astype(np.float32)
        sa_prob = torch.softmax(sa_logits[0], dim=0).detach().cpu().numpy().astype(np.float32)
        sb_prob = torch.softmax(sb_logits[0], dim=0).detach().cpu().numpy().astype(np.float32)
        return np.clip(prob, 0.0, 1.0), sa_prob, sb_prob

    prob = torch.sigmoid(out)[0, 0].detach().cpu().numpy().astype(np.float32)
    return np.clip(prob, 0.0, 1.0), None, None


@torch.no_grad()
def _infer_maps(
    model: nn.Module,
    img_a: np.ndarray,
    img_b: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    tile_size: int = 256,
    tile_overlap: int = 32,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Run inference with fast-path for exact tile_size and overlapping tiling otherwise."""
    h, w, _ = img_a.shape

    if h == tile_size and w == tile_size:
        t1 = _prepare_tensor(img_a, mean, std).to(device)
        t2 = _prepare_tensor(img_b, mean, std).to(device)
        prob, sa_prob, sb_prob = _forward_patch(model, t1, t2)
        sem_from = (sa_prob[1:].argmax(axis=0) + 1).astype(np.uint8) if sa_prob is not None else None
        sem_to = (sb_prob[1:].argmax(axis=0) + 1).astype(np.uint8) if sb_prob is not None else None
        return prob, sem_from, sem_to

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
    sa_sum: np.ndarray | None = None
    sb_sum: np.ndarray | None = None

    for y in y_starts:
        for x in x_starts:
            patch_a = img_a_pad[y : y + tile_size, x : x + tile_size]
            patch_b = img_b_pad[y : y + tile_size, x : x + tile_size]
            t1 = _prepare_tensor(patch_a, mean, std).to(device)
            t2 = _prepare_tensor(patch_b, mean, std).to(device)
            p_prob, p_sa, p_sb = _forward_patch(model, t1, t2)
            prob_sum[y : y + tile_size, x : x + tile_size] += p_prob
            weight_sum[y : y + tile_size, x : x + tile_size] += 1.0
            if p_sa is not None and p_sb is not None:
                if sa_sum is None:
                    num_cls = p_sa.shape[0]
                    sa_sum = np.zeros((num_cls, hp, wp), dtype=np.float32)
                    sb_sum = np.zeros((num_cls, hp, wp), dtype=np.float32)
                sa_sum[:, y : y + tile_size, x : x + tile_size] += p_sa
                sb_sum[:, y : y + tile_size, x : x + tile_size] += p_sb

    denom = np.maximum(weight_sum, 1.0)
    prob_map = np.clip((prob_sum / denom)[:h, :w].astype(np.float32), 0.0, 1.0)

    sem_from: np.ndarray | None = None
    sem_to: np.ndarray | None = None
    if sa_sum is not None and sb_sum is not None:
        sa_avg = (sa_sum / denom[None, :, :])[:, :h, :w]
        sb_avg = (sb_sum / denom[None, :, :])[:, :h, :w]
        sem_from = (sa_avg[1:].argmax(axis=0) + 1).astype(np.uint8)
        sem_to = (sb_avg[1:].argmax(axis=0) + 1).astype(np.uint8)

    return prob_map, sem_from, sem_to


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


def _resolve_weights_and_threshold(
    weights_path: str | Path | float | None,
    threshold: float | None,
) -> tuple[Path, float | None]:
    """Normalize optional positional threshold or weights_path arguments."""
    if isinstance(weights_path, (int, float)) and not isinstance(weights_path, bool):
        return DEFAULT_WEIGHTS_PATH, float(weights_path)
    if weights_path is None:
        return DEFAULT_WEIGHTS_PATH, threshold
    return Path(weights_path), threshold


def predict_change(
    img_a_path: str | Path,
    img_b_path: str | Path,
    weights_path: str | Path | float | None = None,
    threshold: float | None = None,
    *,
    clean_mask: bool = False,
    min_area_px: int = 16,
    tile_size: int | None = None,
    tile_overlap: int = 32,
    device: str | None = None,
) -> dict[str, Any]:
    """Run SiameseUNet or SemanticSiameseUNet change detection on an aligned pair.

    Accepts both ``predict_change(a, b, threshold=0.5)`` and the backend's
    ``predict_change(a, b, weights_path, threshold=0.5)`` call signatures.

    Returns:
        Dictionary matching the backend contract:
        - ``binary_mask``: ``np.ndarray`` of shape ``(H, W)``, ``uint8`` in ``{0, 1}``
        - ``prob_map``: ``np.ndarray`` of shape ``(H, W)``, ``float32`` in ``[0.0, 1.0]``
        - ``confidence``: ``float``, mean probability over detected change pixels (0.0 if none)
    """
    resolved_weights, resolved_threshold = _resolve_weights_and_threshold(weights_path, threshold)
    img_a = _load_rgb_image(img_a_path)
    img_b = _load_rgb_image(img_b_path)
    if img_a.shape != img_b.shape:
        raise ValueError(
            f"Aligned image pair required, got shapes {img_a.shape} vs {img_b.shape}."
        )

    target_device = _resolve_device(device)
    model, meta = _load_cached_model(resolved_weights, target_device)

    cutoff = meta["best_threshold"] if resolved_threshold is None else float(resolved_threshold)
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {cutoff}.")

    eff_tile_size = int(tile_size if tile_size is not None else meta["patch_size"])
    prob_map, _, _ = _infer_maps(
        model=model,
        img_a=img_a,
        img_b=img_b,
        mean=meta["norm_mean"],
        std=meta["norm_std"],
        device=target_device,
        tile_size=eff_tile_size,
        tile_overlap=tile_overlap,
    )

    binary_mask = (prob_map >= cutoff).astype(np.uint8)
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
    threshold: float | None = None,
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


def _compute_tta_uncertainty(
    model: nn.Module,
    img_a: np.ndarray,
    img_b: np.ndarray,
    base_prob: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    tile_size: int,
    tile_overlap: int,
    binary_mask: np.ndarray,
) -> float:
    """Estimate prediction spread across original + horizontal/vertical flip TTA."""
    p_hf, _, _ = _infer_maps(
        model, np.fliplr(img_a).copy(), np.fliplr(img_b).copy(),
        mean, std, device, tile_size=tile_size, tile_overlap=tile_overlap,
    )
    p_vf, _, _ = _infer_maps(
        model, np.flipud(img_a).copy(), np.flipud(img_b).copy(),
        mean, std, device, tile_size=tile_size, tile_overlap=tile_overlap,
    )
    stack = np.stack([base_prob, np.fliplr(p_hf), np.flipud(p_vf)], axis=0)
    pixel_std = np.std(stack, axis=0)
    if binary_mask.any():
        return float(pixel_std[binary_mask == 1].mean())
    return float(pixel_std.mean())


def _summarize_transitions(
    binary_mask: np.ndarray,
    sem_from: np.ndarray,
    sem_to: np.ndarray,
    class_names: tuple[str, ...],
) -> tuple[dict[str, int], str | None]:
    """Summarize 'from -> to' land-cover transitions over changed pixels."""
    if not binary_mask.any():
        return {}, None
    from_vals = sem_from[binary_mask == 1]
    to_vals = sem_to[binary_mask == 1]
    pairs = np.stack([from_vals, to_vals], axis=1)
    unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)

    transitions: dict[str, int] = {}
    for (c_from, c_to), cnt in sorted(
        zip(unique_pairs, counts), key=lambda item: int(item[1]), reverse=True
    ):
        name_a = class_names[int(c_from)] if int(c_from) < len(class_names) else str(c_from)
        name_b = class_names[int(c_to)] if int(c_to) < len(class_names) else str(c_to)
        transitions[f"{name_a} -> {name_b}"] = int(cnt)

    dominant = next(iter(transitions), None)
    return transitions, dominant


def predict_change_detailed(
    img_a_path: str | Path,
    img_b_path: str | Path,
    weights_path: str | Path | None = None,
    threshold: float | None = None,
    *,
    clean_mask: bool = True,
    min_area_px: int = 16,
    tile_size: int | None = None,
    tile_overlap: int = 32,
    use_tta: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Diagnostic inference with confidence reasons, TTA uncertainty, baseline & SECOND transitions."""
    import cv2

    resolved_weights, resolved_threshold = _resolve_weights_and_threshold(weights_path, threshold)
    img_a = _load_rgb_image(img_a_path)
    img_b = _load_rgb_image(img_b_path)
    if img_a.shape != img_b.shape:
        raise ValueError(
            f"Aligned image pair required, got shapes {img_a.shape} vs {img_b.shape}."
        )

    target_device = _resolve_device(device)
    model, meta = _load_cached_model(resolved_weights, target_device)
    cutoff = meta["best_threshold"] if resolved_threshold is None else float(resolved_threshold)
    eff_tile_size = int(tile_size if tile_size is not None else meta["patch_size"])

    prob_map, sem_from, sem_to = _infer_maps(
        model=model,
        img_a=img_a,
        img_b=img_b,
        mean=meta["norm_mean"],
        std=meta["norm_std"],
        device=target_device,
        tile_size=eff_tile_size,
        tile_overlap=tile_overlap,
    )

    binary_mask = (prob_map >= cutoff).astype(np.uint8)
    if clean_mask:
        binary_mask = _apply_morphological_cleanup(binary_mask, min_area_px=min_area_px)

    changed_pixel_count = int(binary_mask.sum())
    changed_fraction = float(changed_pixel_count / max(1, binary_mask.size))
    changed_probs = prob_map[binary_mask == 1]
    confidence = float(np.clip(changed_probs.mean(), 0.0, 1.0)) if changed_probs.size > 0 else 0.0

    num_labels, _ = cv2.connectedComponents(binary_mask, connectivity=8)
    region_count = max(0, int(num_labels - 1))

    # Classical RGB robust z-score baseline ("plain subtraction" comparison).
    rgb_dist = np.linalg.norm((img_b.astype(np.float32) - img_a.astype(np.float32)) / 255.0, axis=-1)
    med = float(np.median(rgb_dist))
    mad = float(np.median(np.abs(rgb_dist - med))) + 1e-6
    plain_diff_mask = (((rgb_dist - med) / (1.4826 * mad)) > 3.0).astype(np.uint8)
    inter = int(((binary_mask == 1) & (plain_diff_mask == 1)).sum())
    union = int(((binary_mask == 1) | (plain_diff_mask == 1)).sum())
    baseline_agreement = float(inter / union) if union > 0 else 1.0

    tta_uncertainty = (
        _compute_tta_uncertainty(
            model, img_a, img_b, prob_map,
            meta["norm_mean"], meta["norm_std"], target_device,
            eff_tile_size, tile_overlap, binary_mask,
        )
        if use_tta
        else 0.0
    )

    # Weakest-link confidence tier + explicit reasons.
    reasons: list[str] = []
    if changed_pixel_count == 0:
        tier = "low"
        reasons.append("No pixels exceeded change threshold.")
    else:
        if confidence < 0.65:
            reasons.append(f"Low mean change probability ({confidence:.2f} < 0.65)")
        if changed_pixel_count < 40:
            reasons.append(f"Very small changed area ({changed_pixel_count} px < 40 px)")
        if use_tta and tta_uncertainty > 0.12:
            reasons.append(f"High flip-TTA prediction variance ({tta_uncertainty:.3f})")
        if baseline_agreement < 0.15:
            reasons.append(f"Low overlap with classical RGB diff (IoU {baseline_agreement:.2f})")

        if confidence < 0.65 or (use_tta and tta_uncertainty > 0.18):
            tier = "low"
        elif confidence < 0.80 or changed_pixel_count < 40 or (use_tta and tta_uncertainty > 0.10):
            tier = "medium"
        else:
            tier = "high"

        if not reasons:
            reasons.append(
                f"Strong model confidence ({confidence:.2f}), low TTA variance ({tta_uncertainty:.3f})"
            )

    result: dict[str, Any] = {
        "binary_mask": binary_mask,
        "prob_map": prob_map,
        "confidence": confidence,
        "threshold_used": cutoff,
        "changed_pixel_count": changed_pixel_count,
        "changed_fraction": changed_fraction,
        "region_count": region_count,
        "confidence_tier": tier,
        "confidence_reasons": reasons,
        "tta_uncertainty": tta_uncertainty,
        "plain_diff_mask": plain_diff_mask,
        "baseline_agreement": baseline_agreement,
    }

    if sem_from is not None and sem_to is not None:
        masked_from = (sem_from * binary_mask).astype(np.uint8)
        masked_to = (sem_to * binary_mask).astype(np.uint8)
        transitions, dominant = _summarize_transitions(
            binary_mask, masked_from, masked_to, meta["semantic_classes"]
        )
        result["semantic_from"] = masked_from
        result["semantic_to"] = masked_to
        result["transitions"] = transitions
        result["dominant_transition"] = dominant

    return result
