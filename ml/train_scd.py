"""Training and evaluation pipeline for SemanticSiameseUNet on the SECOND dataset."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ml.model import SECOND_CLASSES, SemanticSiameseUNet
from ml.train_cd import (
    BCEDiceLoss,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _apply_mild_color_jitter,
    _compute_metrics_from_counts,
    _list_image_files,
    _normalize_rgb,
    seed_everything,
)

# Official SECOND dataset RGB colormap -> class IDs (0..6).
SECOND_RGB_TO_CLASS: dict[tuple[int, int, int], int] = {
    (255, 255, 255): 0,  # unchanged / background
    (0, 0, 0): 0,        # unchanged / background (alt)
    (128, 128, 128): 1,  # non_veg_ground
    (0, 128, 0): 2,      # tree
    (34, 139, 34): 2,    # tree (alt)
    (0, 100, 0): 2,      # tree (alt)
    (0, 255, 0): 3,      # low_vegetation
    (0, 0, 255): 4,      # water
    (128, 0, 0): 5,      # building
    (255, 0, 0): 6,      # playground
    (255, 165, 0): 6,    # playground (alt)
    (255, 192, 203): 6,  # playground (alt)
}

SECOND_CLASS_TO_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),        # 0: unchanged
    (128, 128, 128),  # 1: non_veg_ground
    (0, 128, 0),      # 2: tree
    (0, 255, 0),      # 3: low_vegetation
    (0, 0, 255),      # 4: water
    (128, 0, 0),      # 5: building
    (255, 0, 0),      # 6: playground
)


def decode_second_label(mask_img: Image.Image) -> np.ndarray:
    """Decode a SECOND label1/label2 image (indexed 0..6 or RGB colormap) to int64 (H, W)."""
    if mask_img.mode in {"L", "P", "I"}:
        arr = np.asarray(mask_img, dtype=np.int64)
        return np.clip(arr, 0, len(SECOND_CLASSES) - 1)

    rgb = np.asarray(mask_img.convert("RGB"), dtype=np.uint8)
    # Fast path when RGB grayscale channels already hold class IDs 0..6.
    if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]):
        max_val = int(rgb[..., 0].max())
        if max_val < len(SECOND_CLASSES):
            return rgb[..., 0].astype(np.int64)

    out = np.zeros(rgb.shape[:2], dtype=np.int64)
    packed = (
        (rgb[..., 0].astype(np.int32) << 16)
        | (rgb[..., 1].astype(np.int32) << 8)
        | rgb[..., 2].astype(np.int32)
    )
    for (r, g, b), cls_id in SECOND_RGB_TO_CLASS.items():
        if cls_id == 0:
            continue
        key = (r << 16) | (g << 8) | b
        out[packed == key] = cls_id
    return out


def _encode_semantic_rgb(label_map: np.ndarray) -> np.ndarray:
    """Convert an integer semantic class map (H, W) into an RGB visualization."""
    lut = np.array(SECOND_CLASS_TO_RGB, dtype=np.uint8)
    safe = np.clip(label_map, 0, len(SECOND_CLASS_TO_RGB) - 1)
    return lut[safe]


def _find_subdir(parent: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        p = parent / name
        if p.is_dir():
            return p
    return None


def collect_second_samples(split_dir: Path) -> list[tuple[Path, Path, Path, Path]]:
    """Collect aligned (im1, im2, label1, label2) paths inside a SECOND split folder."""
    d1 = _find_subdir(split_dir, ("im1", "A", "image1"))
    d2 = _find_subdir(split_dir, ("im2", "B", "image2"))
    l1 = _find_subdir(split_dir, ("label1", "label_1", "mask1"))
    l2 = _find_subdir(split_dir, ("label2", "label_2", "mask2"))
    if not all((d1, d2, l1, l2)):
        return []

    f1 = _list_image_files(d1)  # type: ignore[arg-type]
    f2 = _list_image_files(d2)  # type: ignore[arg-type]
    fl1 = _list_image_files(l1)  # type: ignore[arg-type]
    fl2 = _list_image_files(l2)  # type: ignore[arg-type]
    stems = sorted(set(f1) & set(f2) & set(fl1) & set(fl2))
    return [(f1[s], f2[s], fl1[s], fl2[s]) for s in stems]


class SecondDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]]):
    """Bi-temporal SECOND semantic change detection dataset."""

    def __init__(
        self,
        samples: list[tuple[Path, Path, Path, Path]],
        augment: bool = False,
        patch_size: int = 512,
        temporal_swap_prob: float = 0.5,
    ) -> None:
        if not samples:
            raise FileNotFoundError("No aligned im1/im2/label1/label2 SECOND samples found.")
        self.samples = samples
        self.augment = augment
        self.patch_size = patch_size
        self.temporal_swap_prob = temporal_swap_prob

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        p1, p2, pl1, pl2 = self.samples[idx]
        with Image.open(p1) as f1, Image.open(p2) as f2, Image.open(pl1) as fl1, Image.open(pl2) as fl2:
            img_a = f1.convert("RGB")
            img_b = f2.convert("RGB")
            lbl_a = fl1.copy()
            lbl_b = fl2.copy()

        if img_a.size != (self.patch_size, self.patch_size):
            img_a = img_a.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            img_b = img_b.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            lbl_a = lbl_a.resize((self.patch_size, self.patch_size), Image.Resampling.NEAREST)
            lbl_b = lbl_b.resize((self.patch_size, self.patch_size), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < self.temporal_swap_prob:
                img_a, img_b = img_b, img_a
                lbl_a, lbl_b = lbl_b, lbl_a
            if random.random() < 0.5:
                img_a = img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                img_b = img_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                lbl_a = lbl_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                lbl_b = lbl_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img_a = img_a.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                img_b = img_b.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                lbl_a = lbl_a.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                lbl_b = lbl_b.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rot_k = random.randint(0, 3)
            if rot_k > 0:
                angle = rot_k * 90
                img_a = img_a.rotate(angle)
                img_b = img_b.rotate(angle)
                lbl_a = lbl_a.rotate(angle)
                lbl_b = lbl_b.rotate(angle)
            img_a = _apply_mild_color_jitter(img_a)
            img_b = _apply_mild_color_jitter(img_b)

        t1 = _normalize_rgb(img_a)
        t2 = _normalize_rgb(img_b)
        y1 = torch.from_numpy(decode_second_label(lbl_a))
        y2 = torch.from_numpy(decode_second_label(lbl_b))
        return t1, t2, y1, y2, p1.stem


class SemanticChangeLoss(nn.Module):
    """Combined binary change loss + semantic CE loss + unchanged consistency loss."""

    def __init__(self, sem_weight: float = 1.0, consistency_weight: float = 0.25) -> None:
        super().__init__()
        self.binary_loss = BCEDiceLoss()
        self.sem_ce = nn.CrossEntropyLoss(ignore_index=0)
        self.sem_weight = sem_weight
        self.consistency_weight = consistency_weight

    def forward(
        self,
        change_logits: torch.Tensor,
        sem_a: torch.Tensor,
        sem_b: torch.Tensor,
        label_a: torch.Tensor,
        label_b: torch.Tensor,
    ) -> torch.Tensor:
        binary_gt = ((label_a > 0) | (label_b > 0)).float().unsqueeze(1)
        loss = self.binary_loss(change_logits, binary_gt)

        if (label_a > 0).any():
            loss = loss + 0.5 * self.sem_weight * self.sem_ce(sem_a, label_a)
        if (label_b > 0).any():
            loss = loss + 0.5 * self.sem_weight * self.sem_ce(sem_b, label_b)

        unchanged = (label_a == 0) & (label_b == 0)
        if unchanged.any() and self.consistency_weight > 0:
            pa = F.softmax(sem_a[:, 1:], dim=1).permute(0, 2, 3, 1)[unchanged]
            pb = F.softmax(sem_b[:, 1:], dim=1).permute(0, 2, 3, 1)[unchanged]
            cons_loss = (1.0 - F.cosine_similarity(pa, pb, dim=-1)).mean()
            loss = loss + self.consistency_weight * cons_loss

        return loss


@torch.no_grad()
def evaluate_second(
    model: SemanticSiameseUNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]],
    criterion: SemanticChangeLoss,
    device: torch.device,
    threshold: float = 0.5,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate binary change metrics + semantic mIoU over the 6 land-cover classes."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    tp = fp = fn = 0

    num_fg = len(SECOND_CLASSES) - 1  # classes 1..6
    sem_inter = np.zeros(num_fg, dtype=np.int64)
    sem_union = np.zeros(num_fg, dtype=np.int64)

    for batch_idx, (t1, t2, label_a, label_b, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        label_a = label_a.to(device, non_blocking=True)
        label_b = label_b.to(device, non_blocking=True)

        change_logits, sem_a, sem_b = model(t1, t2)
        loss = criterion(change_logits, sem_a, sem_b, label_a, label_b)
        total_loss += float(loss.item())
        num_batches += 1

        preds = (torch.sigmoid(change_logits[:, 0]) >= threshold).to(torch.int64)
        gt_bin = ((label_a > 0) | (label_b > 0)).to(torch.int64)
        tp += int(((preds == 1) & (gt_bin == 1)).sum().item())
        fp += int(((preds == 1) & (gt_bin == 0)).sum().item())
        fn += int(((preds == 0) & (gt_bin == 1)).sum().item())

        # Semantic predictions over classes 1..6 on changed pixels.
        pred_cls_a = (sem_a[:, 1:].argmax(dim=1) + 1) * preds
        pred_cls_b = (sem_b[:, 1:].argmax(dim=1) + 1) * preds
        for cls_idx in range(1, len(SECOND_CLASSES)):
            for pred_map, gt_map in ((pred_cls_a, label_a), (pred_cls_b, label_b)):
                p_mask = pred_map == cls_idx
                g_mask = gt_map == cls_idx
                sem_inter[cls_idx - 1] += int((p_mask & g_mask).sum().item())
                sem_union[cls_idx - 1] += int((p_mask | g_mask).sum().item())

    metrics = _compute_metrics_from_counts(tp, fp, fn)
    valid_classes = sem_union > 0
    sem_miou = float((sem_inter[valid_classes] / sem_union[valid_classes]).mean()) if valid_classes.any() else 0.0
    metrics["sem_miou"] = sem_miou
    metrics["scd_score"] = 0.3 * metrics["iou"] + 0.7 * sem_miou
    metrics["loss"] = total_loss / max(1, num_batches)
    return metrics


@torch.no_grad()
def tune_best_threshold(
    model: SemanticSiameseUNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]],
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Sweep probability thresholds on val split to select the F1-optimal cutoff."""
    model.eval()
    probs_list: list[np.ndarray] = []
    gt_list: list[np.ndarray] = []

    for batch_idx, (t1, t2, label_a, label_b, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        change_logits, _, _ = model(t1.to(device), t2.to(device))
        probs = torch.sigmoid(change_logits[:, 0]).cpu().numpy()
        gt_bin = ((label_a > 0) | (label_b > 0)).numpy()
        probs_list.append(probs.reshape(-1))
        gt_list.append(gt_bin.reshape(-1))

    all_probs = np.concatenate(probs_list)
    all_gt = np.concatenate(gt_list)

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.30, 0.70, 9):
        preds = all_probs >= thresh
        tp = int((preds & all_gt).sum())
        fp = int((preds & ~all_gt).sum())
        fn = int((~preds & all_gt).sum())
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(round(float(thresh), 2))
    return best_thresh, float(best_f1)


@torch.no_grad()
def save_second_visuals(
    model: SemanticSiameseUNet,
    dataset: SecondDataset,
    device: torch.device,
    output_dir: Path,
    threshold: float = 0.5,
    num_examples: int = 5,
) -> list[Path]:
    """Save Before | After | Pred Binary | Pred Sem A | Pred Sem B panels."""
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    saved: list[Path] = []
    for idx in range(min(num_examples, len(dataset))):
        t1, t2, _, _, stem = dataset[idx]
        c_logits, sa_logits, sb_logits = model(
            t1.unsqueeze(0).to(device), t2.unsqueeze(0).to(device)
        )
        prob = torch.sigmoid(c_logits)[0, 0].cpu().numpy()
        mask = (prob >= threshold).astype(np.uint8)
        sem_a = ((sa_logits[0, 1:].argmax(dim=0).cpu().numpy() + 1) * mask).astype(np.int64)
        sem_b = ((sb_logits[0, 1:].argmax(dim=0).cpu().numpy() + 1) * mask).astype(np.int64)

        img_a = np.clip((t1.numpy().transpose(1, 2, 0) * std + mean) * 255.0, 0, 255).astype(np.uint8)
        img_b = np.clip((t2.numpy().transpose(1, 2, 0) * std + mean) * 255.0, 0, 255).astype(np.uint8)
        bin_rgb = np.stack([mask * 255] * 3, axis=-1)
        sem_a_rgb = _encode_semantic_rgb(sem_a)
        sem_b_rgb = _encode_semantic_rgb(sem_b)

        panel = np.concatenate([img_a, img_b, bin_rgb, sem_a_rgb, sem_b_rgb], axis=1)
        out_path = output_dir / f"second_example_{idx + 1}_{stem}.png"
        Image.fromarray(panel).save(out_path)
        saved.append(out_path)
    return saved


def _resolve_second_splits(
    data_dir: Path, seed: int
) -> tuple[list[tuple[Path, Path, Path, Path]], list[tuple[Path, Path, Path, Path]], list[tuple[Path, Path, Path, Path]]]:
    """Resolve train, val, and test splits from either pre-split or unsplit SECOND folders."""
    train_samples = collect_second_samples(data_dir / "train")
    if train_samples:
        val_samples = collect_second_samples(data_dir / "val")
        test_samples = collect_second_samples(data_dir / "test")
        if not val_samples and test_samples:
            val_samples = test_samples
        elif not val_samples:
            rng = random.Random(seed)
            shuffled = list(train_samples)
            rng.shuffle(shuffled)
            split_idx = max(1, int(len(shuffled) * 0.9))
            train_samples, val_samples = shuffled[:split_idx], shuffled[split_idx:]
        return train_samples, val_samples, test_samples

    all_samples = collect_second_samples(data_dir)
    if not all_samples:
        raise FileNotFoundError(
            f"No SECOND im1/im2/label1/label2 folders found in {data_dir}."
        )
    rng = random.Random(seed)
    shuffled = list(all_samples)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(0.8 * n))
    n_val = max(1, int(0.1 * n))
    train_s = shuffled[:n_train]
    val_s = shuffled[n_train : n_train + n_val] or shuffled[-1:]
    test_s = shuffled[n_train + n_val :] or val_s
    return train_s, val_s, test_s


def _create_synthetic_second_dataset(root: Path, patch_size: int = 256) -> Path:
    """Create a tiny synthetic SECOND dataset for fast local verification."""
    rng = np.random.default_rng(7)
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        for sub in ("im1", "im2", "label1", "label2"):
            (root / split / sub).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            a = rng.integers(30, 100, size=(patch_size, patch_size, 3), dtype=np.uint8)
            b = a.copy()
            l1 = np.zeros((patch_size, patch_size), dtype=np.uint8)
            l2 = np.zeros((patch_size, patch_size), dtype=np.uint8)
            y1, x1 = 48 + i * 12, 48 + i * 12
            b[y1 : y1 + 64, x1 : x1 + 64] = np.array([200, 180, 170], dtype=np.uint8)
            l1[y1 : y1 + 64, x1 : x1 + 64] = 2  # tree ->
            l2[y1 : y1 + 64, x1 : x1 + 64] = 5  # building
            name = f"scd_smoke_{i:02d}.png"
            Image.fromarray(a).save(root / split / "im1" / name)
            Image.fromarray(b).save(root / split / "im2" / name)
            Image.fromarray(l1).save(root / split / "label1" / name)
            Image.fromarray(l2).save(root / split / "label2" / name)
    return root


def train_and_evaluate_second(args: argparse.Namespace) -> Path:
    """Run SECOND semantic change detection training, threshold tuning, and evaluation."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[SECOND Setup] Device: {device} | Patch size: {args.patch_size}")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.smoke_test:
            temp_ctx = tempfile.TemporaryDirectory()
            data_root = _create_synthetic_second_dataset(Path(temp_ctx.name), patch_size=args.patch_size)
        else:
            data_root = Path(args.data_dir)

        train_samples, val_samples, test_samples = _resolve_second_splits(data_root, args.seed)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "second_siamese_unet.pth"
        vis_dir = Path(args.vis_dir)

        model = SemanticSiameseUNet(
            in_channels=3,
            num_semantic_classes=len(SECOND_CLASSES),
            pretrained_backbone=not args.no_pretrained and not args.eval_only,
        ).to(device)

        if args.init_siamese and Path(args.init_siamese).is_file():
            init_ckpt = torch.load(args.init_siamese, map_location=device, weights_only=True)
            sd = init_ckpt["model_state_dict"] if isinstance(init_ckpt, dict) and "model_state_dict" in init_ckpt else init_ckpt
            model.load_binary_siamese_weights(sd)
            print(f"[Init] Warm-started encoder/change decoder from {args.init_siamese}")

        criterion = SemanticChangeLoss()
        val_ds = SecondDataset(val_samples, augment=False, patch_size=args.patch_size)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        best_score = -1.0
        best_threshold = args.threshold

        if not args.eval_only:
            train_ds = SecondDataset(
                train_samples,
                augment=True,
                patch_size=args.patch_size,
                temporal_swap_prob=0.5,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs), eta_min=1e-6
            )
            use_amp = device.type == "cuda"
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            print(
                f"[SECOND Train] train={len(train_ds)}, val={len(val_ds)}, "
                f"epochs={args.epochs}, batch_size={args.batch_size}"
            )
            for epoch in range(1, args.epochs + 1):
                t0 = time.perf_counter()
                model.train()
                train_loss = 0.0
                num_batches = 0

                for batch_idx, (t1, t2, l1, l2, _) in enumerate(train_loader):
                    if args.max_batches is not None and batch_idx >= args.max_batches:
                        break
                    t1 = t1.to(device, non_blocking=True)
                    t2 = t2.to(device, non_blocking=True)
                    l1 = l1.to(device, non_blocking=True)
                    l2 = l2.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
                    with amp_ctx:
                        c_logits, sa_logits, sb_logits = model(t1, t2)
                        loss = criterion(c_logits, sa_logits, sb_logits, l1, l2)

                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()

                    train_loss += float(loss.item())
                    num_batches += 1

                scheduler.step()
                val_metrics = evaluate_second(
                    model, val_loader, criterion, device, threshold=args.threshold, max_batches=args.max_batches
                )
                elapsed = time.perf_counter() - t0
                print(
                    f"Epoch [{epoch:02d}/{args.epochs:02d}] "
                    f"train_loss={train_loss / max(1, num_batches):.4f} "
                    f"IoU={val_metrics['iou']:.4f} F1={val_metrics['f1']:.4f} "
                    f"Sem_mIoU={val_metrics['sem_miou']:.4f} SCD={val_metrics['scd_score']:.4f} "
                    f"({elapsed:.1f}s)"
                )

                if val_metrics["scd_score"] >= best_score:
                    best_score = val_metrics["scd_score"]
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "model_config": {
                                "arch": "SemanticSiameseUNet",
                                "backbone": "resnet18",
                                "in_channels": 3,
                                "num_classes": 1,
                                "num_semantic_classes": len(SECOND_CLASSES),
                                "semantic_classes": SECOND_CLASSES,
                                "patch_size": args.patch_size,
                                "norm_mean": IMAGENET_MEAN,
                                "norm_std": IMAGENET_STD,
                                "best_threshold": args.threshold,
                            },
                            "epoch": epoch,
                            "val_metrics": val_metrics,
                        },
                        checkpoint_path,
                    )
                    print(f"  -> Saved best SECOND checkpoint to {checkpoint_path} (SCD={best_score:.4f})")

        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            best_threshold, tuned_f1 = tune_best_threshold(
                model, val_loader, device, max_batches=args.max_batches
            )
            ckpt["model_config"]["best_threshold"] = best_threshold
            ckpt["tuned_val_f1"] = tuned_f1
            torch.save(ckpt, checkpoint_path)
            print(f"[Threshold] Tuned on val split -> best_threshold={best_threshold:.2f} (val F1={tuned_f1:.4f})")

        if test_samples:
            test_ds = SecondDataset(test_samples, augment=False, patch_size=args.patch_size)
            test_loader = DataLoader(
                test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
            )
            test_metrics = evaluate_second(
                model, test_loader, criterion, device, threshold=best_threshold, max_batches=args.max_batches
            )
            test_metrics["threshold_used"] = best_threshold
            print(
                f"[SECOND Test @ {best_threshold:.2f}] IoU={test_metrics['iou']:.4f} "
                f"F1={test_metrics['f1']:.4f} Sem_mIoU={test_metrics['sem_miou']:.4f} "
                f"SCD={test_metrics['scd_score']:.4f}"
            )
            vis_dir.mkdir(parents=True, exist_ok=True)
            (vis_dir / "second_test_metrics.json").write_text(
                json.dumps(test_metrics, indent=2), encoding="utf-8"
            )
            save_second_visuals(
                model, test_ds, device, vis_dir, threshold=best_threshold, num_examples=5
            )

        return checkpoint_path
    finally:
        if temp_ctx is not None:
            shutil.rmtree(temp_ctx.name, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for SECOND semantic change detection training."""
    parser = argparse.ArgumentParser(description="Train SemanticSiameseUNet on SECOND.")
    parser.add_argument("--data-dir", type=str, default="data/second", help="Path to SECOND dataset root.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--patch-size", type=int, default=512, help="Square patch size (512 native SECOND or 256).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Initial validation threshold.")
    parser.add_argument("--output-dir", type=str, default="weights", help="Checkpoint directory.")
    parser.add_argument("--vis-dir", type=str, default="data/eval_outputs_second", help="Eval outputs directory.")
    parser.add_argument("--init-siamese", type=str, default=None, help="Optional SiameseUNet .pth to warm-start from.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretraining.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing SECOND checkpoint.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--max-batches", type=int, default=None, help="Cap batches per epoch for debugging.")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic SECOND smoke test.")
    return parser.parse_args(argv)


def main() -> None:
    """Run SECOND training pipeline."""
    args = parse_args()
    train_and_evaluate_second(args)


if __name__ == "__main__":
    main()
