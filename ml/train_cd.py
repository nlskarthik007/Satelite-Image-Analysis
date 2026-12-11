"""Training and evaluation pipeline for SiameseUNet on LEVIR-CD change detection."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from io import BytesIO
import json
import random
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.model import SiameseUNet

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def seed_everything(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _list_image_files(directory: Path) -> dict[str, Path]:
    """Map file stem -> Path for supported image files in a directory."""
    if not directory.exists():
        return {}
    return {
        p.stem: p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }


def resolve_levir_root(data_dir: Path) -> Path:
    """Resolve LEVIR-CD root directory whether user passed data/ or data/levir-cd/."""
    if (data_dir / "train").is_dir():
        return data_dir
    nested = data_dir / "levir-cd"
    if (nested / "train").is_dir():
        return nested
    upper_nested = data_dir / "LEVIR-CD"
    if (upper_nested / "train").is_dir():
        return upper_nested
    return data_dir


def _collect_split_samples(split_dir: Path) -> list[tuple[Path, Path, Path]]:
    """Collect aligned (A, B, label) file paths for a dataset split."""
    a_files = _list_image_files(split_dir / "A")
    b_files = _list_image_files(split_dir / "B")
    label_dir = split_dir / "label"
    if not label_dir.is_dir():
        label_dir = split_dir / "labels"
    l_files = _list_image_files(label_dir)

    common_stems = sorted(set(a_files) & set(b_files) & set(l_files))
    return [(a_files[s], b_files[s], l_files[s]) for s in common_stems]


def download_oscd_rgb(target_root: Path, val_count: int = 2) -> Path:
    """Download 10m Sentinel-2 OSCD_RGB (14 train + 10 test) from Hugging Face Hub."""
    marker = target_root / ".oscd_ready.json"
    if marker.exists() and (target_root / "train" / "A").is_dir():
        return target_root

    print(f"[Data] Downloading 10m Sentinel-2 OSCD_RGB into {target_root}...")
    for hf_split in ("train", "test"):
        api_url = (
            "https://datasets-server.huggingface.co/first-rows"
            f"?dataset=blanchon%2FOSCD_RGB&config=default&split={hf_split}"
        )
        with urllib.request.urlopen(api_url, timeout=30) as resp:
            rows = json.loads(resp.read().decode()).get("rows", [])
        if not rows:
            raise RuntimeError(f"Failed to fetch OSCD_RGB rows for split '{hf_split}'.")

        for idx, entry in enumerate(rows):
            row = entry["row"]
            if hf_split == "train" and idx >= max(1, len(rows) - val_count):
                out_split = "val"
            else:
                out_split = hf_split

            for sub in ("A", "B", "label"):
                (target_root / out_split / sub).mkdir(parents=True, exist_ok=True)

            stem = f"oscd_{hf_split}_{idx:02d}.png"
            for key, sub, mode in (("image1", "A", "RGB"), ("image2", "B", "RGB")):
                with urllib.request.urlopen(row[key]["src"], timeout=30) as img_resp:
                    Image.open(BytesIO(img_resp.read())).convert(mode).save(
                        target_root / out_split / sub / stem
                    )
            with urllib.request.urlopen(row["mask"]["src"], timeout=30) as m_resp:
                mask_arr = np.asarray(Image.open(BytesIO(m_resp.read())).convert("L"), dtype=np.uint8)
                mask_bin = ((mask_arr > 0) if mask_arr.max() <= 1 else (mask_arr >= 128)).astype(np.uint8) * 255
                Image.fromarray(mask_bin, mode="L").save(target_root / out_split / "label" / stem)

        print(f"  - fetched HF '{hf_split}' ({len(rows)} scenes)")

    target_root.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"source": "blanchon/OSCD_RGB"}, indent=2), encoding="utf-8")
    return target_root


def _compute_crop_offsets(length: int, patch_size: int, stride: int) -> list[int]:
    """Compute crop start offsets covering [0, length) including the trailing edge."""
    if length <= patch_size:
        return [0]
    offsets = list(range(0, length - patch_size + 1, stride))
    if offsets[-1] + patch_size < length:
        offsets.append(length - patch_size)
    return offsets


def prepare_levir_patches(
    raw_root: Path,
    patch_root: Path,
    patch_size: int = 256,
    splits: tuple[str, ...] = ("train", "val", "test"),
    stride: int | None = None,
) -> Path:
    """Slice large scenes into patch_size x patch_size PNGs with configurable stride."""
    effective_stride = stride if stride is not None else patch_size
    needs_slicing = False
    for split in splits:
        samples = _collect_split_samples(raw_root / split)
        if samples:
            with Image.open(samples[0][0]) as img:
                if img.size != (patch_size, patch_size) or effective_stride != patch_size:
                    needs_slicing = True
            break

    if not needs_slicing:
        return raw_root

    done_marker = patch_root / ".patches_ready.json"
    if done_marker.exists():
        try:
            meta = json.loads(done_marker.read_text(encoding="utf-8"))
            if (
                meta.get("patch_size") == patch_size
                and meta.get("stride") == effective_stride
                and meta.get("source") == str(raw_root.resolve())
            ):
                return patch_root
        except (OSError, ValueError):
            pass

    print(
        f"[Data] Slicing scenes in {raw_root} -> {patch_size}x{patch_size} "
        f"(stride={effective_stride}) at {patch_root}..."
    )
    for split in splits:
        samples = _collect_split_samples(raw_root / split)
        if not samples:
            continue
        out_a = patch_root / split / "A"
        out_b = patch_root / split / "B"
        out_l = patch_root / split / "label"
        out_a.mkdir(parents=True, exist_ok=True)
        out_b.mkdir(parents=True, exist_ok=True)
        out_l.mkdir(parents=True, exist_ok=True)

        # Keep val/test non-overlapping unless scene is smaller than patch_size.
        split_stride = effective_stride if split == "train" else patch_size

        patch_count = 0
        for a_path, b_path, l_path in samples:
            with Image.open(a_path) as img_a, Image.open(b_path) as img_b, Image.open(l_path) as img_l:
                img_a_rgb = img_a.convert("RGB")
                img_b_rgb = img_b.convert("RGB")
                img_l_gray = img_l.convert("L")
                w, h = img_a_rgb.size

                if w < patch_size or h < patch_size:
                    pad_w = max(0, patch_size - w)
                    pad_h = max(0, patch_size - h)
                    arr_a = np.pad(np.asarray(img_a_rgb), ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                    arr_b = np.pad(np.asarray(img_b_rgb), ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                    arr_l = np.pad(np.asarray(img_l_gray), ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
                    img_a_rgb = Image.fromarray(arr_a, mode="RGB")
                    img_b_rgb = Image.fromarray(arr_b, mode="RGB")
                    img_l_gray = Image.fromarray(arr_l, mode="L")
                    w, h = img_a_rgb.size

                if w == patch_size and h == patch_size:
                    stem = a_path.stem
                    img_a_rgb.save(out_a / f"{stem}.png")
                    img_b_rgb.save(out_b / f"{stem}.png")
                    img_l_gray.save(out_l / f"{stem}.png")
                    patch_count += 1
                    continue

                for top in _compute_crop_offsets(h, patch_size, split_stride):
                    for left in _compute_crop_offsets(w, patch_size, split_stride):
                        box = (left, top, left + patch_size, top + patch_size)
                        patch_name = f"{a_path.stem}_y{top}_x{left}.png"
                        img_a_rgb.crop(box).save(out_a / patch_name)
                        img_b_rgb.crop(box).save(out_b / patch_name)
                        img_l_gray.crop(box).save(out_l / patch_name)
                        patch_count += 1
        print(f"  - {split}: {len(samples)} scenes -> {patch_count} patches")

    patch_root.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(
        json.dumps(
            {
                "patch_size": patch_size,
                "stride": effective_stride,
                "source": str(raw_root.resolve()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return patch_root


def _apply_mild_color_jitter(img: Image.Image) -> Image.Image:
    """Apply mild brightness/contrast/color jitter to simulate illumination shifts."""
    if random.random() < 0.7:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.88, 1.12))
    if random.random() < 0.7:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.88, 1.12))
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.90, 1.10))
    return img


def _normalize_rgb(img: Image.Image) -> torch.Tensor:
    """Convert RGB PIL Image to ImageNet-normalized float32 tensor (3, H, W)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _mask_to_tensor(mask_img: Image.Image) -> torch.Tensor:
    """Convert grayscale change mask image to binary float32 tensor (1, H, W)."""
    arr = np.asarray(mask_img, dtype=np.uint8)
    binary = (arr > 0) if arr.max() <= 1 else (arr >= 128)
    return torch.from_numpy(binary.astype(np.float32)).unsqueeze(0)


class ChangeDetectionDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]):
    """Paired bi-temporal satellite change detection dataset."""

    def __init__(
        self,
        split_dir: Path,
        augment: bool = False,
        patch_size: int = 256,
        temporal_swap_prob: float = 0.5,
    ) -> None:
        self.samples = _collect_split_samples(split_dir)
        if not self.samples:
            raise FileNotFoundError(
                f"No aligned A/, B/, label/ samples found inside {split_dir}."
            )
        self.augment = augment
        self.patch_size = patch_size
        self.temporal_swap_prob = temporal_swap_prob

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        a_path, b_path, l_path = self.samples[idx]
        with Image.open(a_path) as fa, Image.open(b_path) as fb, Image.open(l_path) as fl:
            img_a = fa.convert("RGB")
            img_b = fb.convert("RGB")
            mask = fl.convert("L")

        if img_a.size != (self.patch_size, self.patch_size):
            img_a = img_a.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            img_b = img_b.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.patch_size, self.patch_size), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < self.temporal_swap_prob:
                img_a, img_b = img_b, img_a
            if random.random() < 0.5:
                img_a = img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                img_b = img_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img_a = img_a.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                img_b = img_b.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rot_k = random.randint(0, 3)
            if rot_k > 0:
                angle = rot_k * 90
                img_a = img_a.rotate(angle)
                img_b = img_b.rotate(angle)
                mask = mask.rotate(angle)
            img_a = _apply_mild_color_jitter(img_a)
            img_b = _apply_mild_color_jitter(img_b)

        return _normalize_rgb(img_a), _normalize_rgb(img_b), _mask_to_tensor(mask), a_path.stem


class BCEDiceLoss(nn.Module):
    """Combined BCEWithLogitsLoss and soft Dice loss for imbalanced change masks."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        pw = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight != 1.0 else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def _compute_metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute IoU, F1, Precision, and Recall from global confusion counts."""
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    return {
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate model over a dataset split and return loss, IoU, F1, precision, recall."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    tp = 0
    fp = 0
    fn = 0

    for batch_idx, (t1, t2, targets, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(t1, t2)
        loss = criterion(logits, targets)
        total_loss += float(loss.item())
        num_batches += 1

        preds = (torch.sigmoid(logits) >= threshold).to(torch.int64)
        gt = (targets >= 0.5).to(torch.int64)
        tp += int(((preds == 1) & (gt == 1)).sum().item())
        fp += int(((preds == 1) & (gt == 0)).sum().item())
        fn += int(((preds == 0) & (gt == 1)).sum().item())

    metrics = _compute_metrics_from_counts(tp, fp, fn)
    metrics["loss"] = total_loss / max(1, num_batches)
    return metrics


@torch.no_grad()
def save_visual_examples(
    model: nn.Module,
    dataset: ChangeDetectionDataset,
    device: torch.device,
    output_dir: Path,
    num_examples: int = 5,
    threshold: float = 0.5,
) -> list[Path]:
    """Save side-by-side Before | After | Ground Truth | Predicted Mask panels."""
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prefer samples containing positive change pixels for informative visual panels.
    scored_indices: list[tuple[int, int]] = []
    scan_limit = min(len(dataset), 200)
    for idx in range(scan_limit):
        _, _, mask_path = dataset.samples[idx]
        with Image.open(mask_path) as m:
            arr = np.asarray(m.convert("L"))
            pos_pixels = int((arr > 0).sum()) if arr.max() <= 1 else int((arr >= 128).sum())
        scored_indices.append((pos_pixels, idx))
    scored_indices.sort(key=lambda item: item[0], reverse=True)

    chosen = [idx for _, idx in scored_indices[:num_examples]]
    saved_paths: list[Path] = []
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    for rank, idx in enumerate(chosen, start=1):
        t1, t2, gt_tensor, stem = dataset[idx]
        logits = model(t1.unsqueeze(0).to(device), t2.unsqueeze(0).to(device))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        pred_mask = (prob >= threshold).astype(np.uint8) * 255
        gt_mask = (gt_tensor[0].numpy() >= 0.5).astype(np.uint8) * 255

        img_a = np.clip((t1.numpy().transpose(1, 2, 0) * std + mean) * 255.0, 0, 255).astype(np.uint8)
        img_b = np.clip((t2.numpy().transpose(1, 2, 0) * std + mean) * 255.0, 0, 255).astype(np.uint8)
        gt_rgb = np.stack([gt_mask, gt_mask, gt_mask], axis=-1)
        pred_rgb = np.stack([pred_mask, pred_mask, pred_mask], axis=-1)

        panel = np.concatenate([img_a, img_b, gt_rgb, pred_rgb], axis=1)
        out_path = output_dir / f"example_{rank}_{stem}.png"
        Image.fromarray(panel).save(out_path)
        saved_paths.append(out_path)

    return saved_paths


def _create_synthetic_smoke_dataset(root: Path, patch_size: int = 256) -> Path:
    """Create a tiny synthetic LEVIR-CD-like dataset for end-to-end smoke testing."""
    rng = np.random.default_rng(42)
    split_counts = {"train": 4, "val": 2, "test": 2}
    for split, count in split_counts.items():
        for sub in ("A", "B", "label"):
            (root / split / sub).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            base = rng.integers(40, 120, size=(patch_size, patch_size, 3), dtype=np.uint8)
            after = base.copy()
            mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
            y1, x1 = 48 + i * 16, 48 + i * 12
            y2, x2 = y1 + 64, x1 + 64
            after[y1:y2, x1:x2] = np.array([220, 210, 195], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255

            name = f"smoke_{i:02d}.png"
            Image.fromarray(base).save(root / split / "A" / name)
            Image.fromarray(after).save(root / split / "B" / name)
            Image.fromarray(mask).save(root / split / "label" / name)
    return root


def train_and_evaluate(args: argparse.Namespace) -> Path:
    """Run training, validation checkpointing, and optional test-set evaluation."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Setup] Device: {device} | Patch size: {args.patch_size}")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.smoke_test:
            temp_ctx = tempfile.TemporaryDirectory()
            dataset_root = _create_synthetic_smoke_dataset(Path(temp_ctx.name), patch_size=args.patch_size)
            print(f"[Smoke Test] Created temporary synthetic dataset at {dataset_root}")
        else:
            raw_root = Path(args.data_dir)
            if args.dataset == "oscd" or args.download_oscd:
                if args.data_dir == "data/levir-cd":
                    raw_root = Path("data/oscd_rgb")
                download_oscd_rgb(raw_root)
            else:
                raw_root = resolve_levir_root(raw_root)

            effective_stride = args.stride
            if effective_stride is None:
                effective_stride = 96 if (args.dataset == "oscd" or args.download_oscd) else args.patch_size
            patch_root = raw_root.parent / f"{raw_root.name}_patches_{args.patch_size}_s{effective_stride}"
            dataset_root = prepare_levir_patches(
                raw_root, patch_root, patch_size=args.patch_size, stride=effective_stride
            )

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "siamese_unet.pth"
        vis_dir = Path(args.vis_dir)

        model = SiameseUNet(
            in_channels=3,
            num_classes=1,
            pretrained_backbone=not args.no_pretrained and not args.eval_only and not args.init_weights,
        ).to(device)
        if args.init_weights and Path(args.init_weights).is_file() and not args.eval_only:
            init_ckpt = torch.load(args.init_weights, map_location=device, weights_only=True)
            init_sd = init_ckpt["model_state_dict"] if isinstance(init_ckpt, dict) and "model_state_dict" in init_ckpt else init_ckpt
            model.load_state_dict(init_sd)
            print(f"[Init] Warm-started SiameseUNet from {args.init_weights}")

        criterion = BCEDiceLoss(pos_weight=args.pos_weight).to(device)

        test_split = dataset_root / "test"
        val_split = dataset_root / "val" if (dataset_root / "val").is_dir() else test_split

        if not args.eval_only:
            train_ds = ChangeDetectionDataset(
                dataset_root / "train", augment=True, patch_size=args.patch_size
            )
            val_ds = ChangeDetectionDataset(
                val_split, augment=False, patch_size=args.patch_size
            )
            pin_memory = device.type == "cuda"
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
            )

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs), eta_min=1e-6
            )
            use_amp = device.type == "cuda"
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            best_f1 = -1.0
            print(
                f"[Train] train={len(train_ds)} patches, val={len(val_ds)} patches, "
                f"epochs={args.epochs}, batch_size={args.batch_size}"
            )

            for epoch in range(1, args.epochs + 1):
                epoch_start = time.perf_counter()
                model.train()
                train_loss = 0.0
                num_batches = 0

                for batch_idx, (t1, t2, targets, _) in enumerate(train_loader):
                    if args.max_batches is not None and batch_idx >= args.max_batches:
                        break
                    t1 = t1.to(device, non_blocking=True)
                    t2 = t2.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
                    with amp_ctx:
                        logits = model(t1, t2)
                        loss = criterion(logits, targets)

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
                avg_train_loss = train_loss / max(1, num_batches)
                val_metrics = evaluate_split(
                    model,
                    val_loader,
                    criterion,
                    device,
                    threshold=args.threshold,
                    max_batches=args.max_batches,
                )
                elapsed = time.perf_counter() - epoch_start
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch:02d}/{args.epochs:02d}] "
                    f"train_loss={avg_train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
                    f"IoU={val_metrics['iou']:.4f} F1={val_metrics['f1']:.4f} "
                    f"Prec={val_metrics['precision']:.4f} Rec={val_metrics['recall']:.4f} "
                    f"lr={lr_now:.2e} ({elapsed:.1f}s)"
                )

                if val_metrics["f1"] >= best_f1:
                    best_f1 = val_metrics["f1"]
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "model_config": {
                                "arch": "SiameseUNet",
                                "backbone": "resnet18",
                                "in_channels": 3,
                                "num_classes": 1,
                                "patch_size": args.patch_size,
                                "norm_mean": IMAGENET_MEAN,
                                "norm_std": IMAGENET_STD,
                            },
                            "epoch": epoch,
                            "val_metrics": val_metrics,
                        },
                        checkpoint_path,
                    )
                    print(f"  -> Saved best checkpoint to {checkpoint_path} (F1={best_f1:.4f})")

        # Load best checkpoint for held-out evaluation and pitch-deck visuals.
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)

        if test_split.is_dir():
            test_ds = ChangeDetectionDataset(
                test_split, augment=False, patch_size=args.patch_size
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
            )
            test_metrics = evaluate_split(
                model,
                test_loader,
                criterion,
                device,
                threshold=args.threshold,
                max_batches=args.max_batches,
            )
            print(
                f"[Test] loss={test_metrics['loss']:.4f} IoU={test_metrics['iou']:.4f} "
                f"F1={test_metrics['f1']:.4f} Prec={test_metrics['precision']:.4f} "
                f"Rec={test_metrics['recall']:.4f}"
            )
            vis_dir.mkdir(parents=True, exist_ok=True)
            (vis_dir / "test_metrics.json").write_text(
                json.dumps(test_metrics, indent=2), encoding="utf-8"
            )
            saved_imgs = save_visual_examples(
                model, test_ds, device, vis_dir, num_examples=5, threshold=args.threshold
            )
            print(f"[Visuals] Saved {len(saved_imgs)} comparison panels to {vis_dir}")

        return checkpoint_path
    finally:
        if temp_ctx is not None:
            # Remove temporary dataset cleanly; checkpoint saved to output_dir if requested.
            shutil.rmtree(temp_ctx.name, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for change detection training."""
    parser = argparse.ArgumentParser(description="Train SiameseUNet for satellite change detection.")
    parser.add_argument("--data-dir", type=str, default="data/levir-cd", help="Path to dataset directory.")
    parser.add_argument("--dataset", type=str, default="auto", choices=("auto", "levir-cd", "oscd"), help="Dataset preset.")
    parser.add_argument("--download-oscd", action="store_true", help="Download 10m Sentinel-2 OSCD_RGB from Hugging Face.")
    parser.add_argument("--init-weights", type=str, default=None, help="Optional existing checkpoint .pth to fine-tune from.")
    parser.add_argument("--stride", type=int, default=None, help="Patch slicing stride for train split.")
    parser.add_argument("--pos-weight", type=float, default=1.0, help="Positive class weight for BCEWithLogitsLoss.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--patch-size", type=int, default=256, help="Square patch size for slicing and training.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for validation metrics.")
    parser.add_argument("--output-dir", type=str, default="weights", help="Directory to save model weights.")
    parser.add_argument("--vis-dir", type=str, default="data/eval_outputs", help="Directory for test metrics and visual examples.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretraining on ResNet-18 backbone.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing checkpoint on test split.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution even when CUDA is available.")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional cap on batches per epoch for debugging.")
    parser.add_argument("--smoke-test", action="store_true", help="Run an end-to-end synthetic smoke test.")
    return parser.parse_args(argv)


def main() -> None:
    """Run training pipeline."""
    args = parse_args()
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
