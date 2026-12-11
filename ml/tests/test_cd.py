"""Unit and smoke tests for SiameseUNet model, training pipeline, and inference."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from ml.infer_cd import (
    clear_model_cache,
    predict_change,
    predict_change_detailed,
    predict_change_mask,
)
from ml.model import SECOND_CLASSES, SemanticSiameseUNet, SiameseUNet
from ml.train_cd import BCEDiceLoss, parse_args, prepare_levir_patches, train_and_evaluate
from ml.train_scd import (
    decode_second_label,
    parse_args as parse_scd_args,
    train_and_evaluate_second,
)


class SiameseUNetModelTests(unittest.TestCase):
    """Verify SiameseUNet forward pass, shapes, and input validation."""

    def test_forward_pass_standard_256(self) -> None:
        model = SiameseUNet(in_channels=3, num_classes=1, pretrained_backbone=False)
        model.eval()
        t1 = torch.randn(2, 3, 256, 256)
        t2 = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            out = model(t1, t2)
        self.assertEqual(tuple(out.shape), (2, 1, 256, 256))
        self.assertTrue(torch.isfinite(out).all())

    def test_forward_pass_non_divisible_spatial_dims(self) -> None:
        model = SiameseUNet(in_channels=3, num_classes=1, pretrained_backbone=False)
        model.eval()
        t1 = torch.randn(1, 3, 250, 270)
        t2 = torch.randn(1, 3, 250, 270)
        with torch.no_grad():
            out = model(t1, t2)
        self.assertEqual(tuple(out.shape), (1, 1, 250, 270))

    def test_symmetry_and_shape_mismatch_guard(self) -> None:
        model = SiameseUNet(in_channels=3, num_classes=1, pretrained_backbone=False)
        model.eval()
        t1 = torch.randn(1, 3, 128, 128)
        t2 = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out_ab = model(t1, t2)
            out_ba = model(t2, t1)
        self.assertTrue(torch.allclose(out_ab, out_ba, atol=1e-6))

        with self.assertRaises(ValueError):
            model(t1, torch.randn(1, 3, 64, 64))


class TrainingAndInferenceTests(unittest.TestCase):
    """Verify patch slicing, training checkpoint creation, contract, and CPU latency."""

    def tearDown(self) -> None:
        clear_model_cache()

    def test_bce_dice_loss_backward(self) -> None:
        criterion = BCEDiceLoss(pos_weight=2.5)
        logits = torch.randn(2, 1, 64, 64, requires_grad=True)
        targets = torch.randint(0, 2, (2, 1, 64, 64)).float()
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_prepare_levir_patches_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir) / "raw"
            patch_root = Path(tmpdir) / "patches"
            for sub in ("A", "B", "label"):
                (raw_root / "train" / sub).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (512, 512), (20, 40, 60)).save(raw_root / "train" / "A" / "scene_1.png")
            Image.new("RGB", (512, 512), (80, 90, 100)).save(raw_root / "train" / "B" / "scene_1.png")
            Image.new("L", (512, 512), 255).save(raw_root / "train" / "label" / "scene_1.png")

            resolved = prepare_levir_patches(raw_root, patch_root, patch_size=256, splits=("train",))
            patches = sorted((resolved / "train" / "A").glob("*.png"))
            self.assertEqual(len(patches), 4)
            with Image.open(patches[0]) as p:
                self.assertEqual(p.size, (256, 256))

    def test_strided_oscd_patch_slicing_non_multiple_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = Path(tmpdir) / "raw_oscd"
            patch_root = Path(tmpdir) / "patches_oscd"
            for sub in ("A", "B", "label"):
                (raw_root / "train" / sub).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (582, 522), (30, 50, 70)).save(raw_root / "train" / "A" / "city.png")
            Image.new("RGB", (582, 522), (90, 100, 110)).save(raw_root / "train" / "B" / "city.png")
            Image.new("L", (582, 522), 255).save(raw_root / "train" / "label" / "city.png")

            resolved = prepare_levir_patches(
                raw_root, patch_root, patch_size=256, splits=("train",), stride=192
            )
            patches = sorted((resolved / "train" / "A").glob("*.png"))
            self.assertEqual(len(patches), 9)  # 3x3 covering trailing edges
            with Image.open(patches[-1]) as p:
                self.assertEqual(p.size, (256, 256))

    def test_smoke_training_and_cpu_inference_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_dir = tmp / "weights"
            vis_dir = tmp / "vis"

            args = parse_args([])
            args.smoke_test = True
            args.epochs = 2
            args.batch_size = 2
            args.no_pretrained = True
            args.cpu = True
            args.output_dir = str(out_dir)
            args.vis_dir = str(vis_dir)

            ckpt_path = train_and_evaluate(args)
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue((vis_dir / "test_metrics.json").is_file())
            self.assertGreaterEqual(len(list(vis_dir.glob("example_*.png"))), 1)

            # Create aligned 256x256 and 320x300 test pairs
            img_a_256 = tmp / "a_256.png"
            img_b_256 = tmp / "b_256.png"
            arr_a = np.full((256, 256, 3), 60, dtype=np.uint8)
            arr_b = arr_a.copy()
            arr_b[64:144, 64:144] = 220
            Image.fromarray(arr_a).save(img_a_256)
            Image.fromarray(arr_b).save(img_b_256)

            # Warm up cache once, then measure CPU inference latency
            _ = predict_change(str(img_a_256), str(img_b_256), ckpt_path, threshold=0.5, device="cpu")
            t0 = time.perf_counter()
            res = predict_change(str(img_a_256), str(img_b_256), ckpt_path, threshold=0.5, device="cpu")
            elapsed = time.perf_counter() - t0

            self.assertLess(elapsed, 2.0, f"CPU inference took {elapsed:.3f}s (>= 2.0s)")
            self.assertEqual(set(res.keys()), {"binary_mask", "prob_map", "confidence"})
            self.assertEqual(res["binary_mask"].shape, (256, 256))
            self.assertEqual(res["binary_mask"].dtype, np.uint8)
            self.assertTrue(set(np.unique(res["binary_mask"])).issubset({0, 1}))
            self.assertEqual(res["prob_map"].shape, (256, 256))
            self.assertEqual(res["prob_map"].dtype, np.float32)
            self.assertGreaterEqual(float(res["prob_map"].min()), 0.0)
            self.assertLessEqual(float(res["prob_map"].max()), 1.0)
            self.assertIsInstance(res["confidence"], float)
            self.assertGreaterEqual(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 1.0)

            # Verify 2-arg and positional-threshold calls against DEFAULT_WEIGHTS_PATH
            with mock.patch("ml.infer_cd.DEFAULT_WEIGHTS_PATH", ckpt_path):
                two_arg = predict_change(str(img_a_256), str(img_b_256), threshold=0.5, device="cpu")
                pos_res = predict_change(str(img_a_256), str(img_b_256), 0.5, device="cpu")
                self.assertTrue(np.array_equal(two_arg["binary_mask"], res["binary_mask"]))
                self.assertTrue(np.array_equal(pos_res["binary_mask"], res["binary_mask"]))

            alias_res = predict_change_mask(img_a_256, img_b_256, ckpt_path, threshold=0.5, device="cpu")
            self.assertTrue(np.array_equal(alias_res["binary_mask"], res["binary_mask"]))

            detailed = predict_change_detailed(img_a_256, img_b_256, ckpt_path, threshold=0.5, device="cpu")
            self.assertIn(detailed["confidence_tier"], {"low", "medium", "high"})
            self.assertIsInstance(detailed["confidence_reasons"], list)
            self.assertGreaterEqual(len(detailed["confidence_reasons"]), 1)
            self.assertGreaterEqual(detailed["tta_uncertainty"], 0.0)
            self.assertEqual(detailed["plain_diff_mask"].shape, (256, 256))

            img_a_320 = tmp / "a_320.png"
            img_b_320 = tmp / "b_320.png"
            Image.fromarray(np.full((300, 320, 3), 50, dtype=np.uint8)).save(img_a_320)
            Image.fromarray(np.full((300, 320, 3), 180, dtype=np.uint8)).save(img_b_320)
            tiled = predict_change(img_a_320, img_b_320, ckpt_path, threshold=0.5, clean_mask=True, device="cpu")
            self.assertEqual(tiled["binary_mask"].shape, (300, 320))
            self.assertEqual(tiled["prob_map"].shape, (300, 320))

            # Verify GeoTIFF loading via rasterio
            import rasterio
            from rasterio.transform import from_bounds

            tif_a = tmp / "a.tif"
            tif_b = tmp / "b.tif"
            transform = from_bounds(77.58, 12.96, 77.60, 12.98, 256, 256)
            profile = {
                "driver": "GTiff",
                "height": 256,
                "width": 256,
                "count": 3,
                "dtype": "uint8",
                "crs": "EPSG:4326",
                "transform": transform,
            }
            with rasterio.open(tif_a, "w", **profile) as dst:
                dst.write(np.transpose(arr_a, (2, 0, 1)))
            with rasterio.open(tif_b, "w", **profile) as dst:
                dst.write(np.transpose(arr_b, (2, 0, 1)))
            tif_res = predict_change(tif_a, tif_b, ckpt_path, threshold=0.5, device="cpu")
            self.assertEqual(tif_res["binary_mask"].shape, (256, 256))

            with self.assertRaises(FileNotFoundError):
                predict_change(img_a_256, img_b_256, tmp / "missing.pth")


class SemanticSecondTests(unittest.TestCase):
    """Verify SemanticSiameseUNet, SECOND training, and semantic inference outputs."""

    def tearDown(self) -> None:
        clear_model_cache()

    def test_semantic_model_forward_and_warmstart(self) -> None:
        bin_model = SiameseUNet(in_channels=3, num_classes=1, pretrained_backbone=False)
        sem_model = SemanticSiameseUNet(
            in_channels=3, num_semantic_classes=len(SECOND_CLASSES), pretrained_backbone=False
        )
        sem_model.load_binary_siamese_weights(bin_model.state_dict())
        sem_model.eval()

        t1 = torch.randn(2, 3, 256, 256)
        t2 = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            c_logits, sa_logits, sb_logits = sem_model(t1, t2)
        self.assertEqual(tuple(c_logits.shape), (2, 1, 256, 256))
        self.assertEqual(tuple(sa_logits.shape), (2, len(SECOND_CLASSES), 256, 256))
        self.assertEqual(tuple(sb_logits.shape), (2, len(SECOND_CLASSES), 256, 256))

    def test_decode_second_rgb_and_indexed_labels(self) -> None:
        rgb = np.full((8, 8, 3), 255, dtype=np.uint8)
        rgb[0:4, 0:4] = [0, 128, 0]     # tree (2)
        rgb[4:8, 4:8] = [128, 0, 0]     # building (5)
        decoded_rgb = decode_second_label(Image.fromarray(rgb, mode="RGB"))
        self.assertEqual(int(decoded_rgb[1, 1]), 2)
        self.assertEqual(int(decoded_rgb[6, 6]), 5)
        self.assertEqual(int(decoded_rgb[0, 6]), 0)

        idx_img = np.zeros((8, 8), dtype=np.uint8)
        idx_img[2:5, 2:5] = 4  # water
        decoded_idx = decode_second_label(Image.fromarray(idx_img, mode="L"))
        self.assertEqual(int(decoded_idx[3, 3]), 4)

    def test_second_smoke_training_and_semantic_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_dir = tmp / "weights"
            vis_dir = tmp / "vis_second"

            args = parse_scd_args([])
            args.smoke_test = True
            args.epochs = 2
            args.batch_size = 2
            args.patch_size = 256
            args.no_pretrained = True
            args.cpu = True
            args.output_dir = str(out_dir)
            args.vis_dir = str(vis_dir)

            ckpt_path = train_and_evaluate_second(args)
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue((vis_dir / "second_test_metrics.json").is_file())
            self.assertGreaterEqual(len(list(vis_dir.glob("second_example_*.png"))), 1)

            img_a = tmp / "scd_a.png"
            img_b = tmp / "scd_b.png"
            arr_a = np.full((256, 256, 3), 40, dtype=np.uint8)
            arr_b = arr_a.copy()
            arr_b[64:144, 64:144] = 210
            Image.fromarray(arr_a).save(img_a)
            Image.fromarray(arr_b).save(img_b)

            base = predict_change(img_a, img_b, ckpt_path, device="cpu")
            self.assertEqual(set(base.keys()), {"binary_mask", "prob_map", "confidence"})
            self.assertEqual(base["binary_mask"].shape, (256, 256))

            detailed = predict_change_detailed(
                img_a, img_b, ckpt_path, threshold=0.0, clean_mask=False, device="cpu"
            )
            self.assertIn("semantic_from", detailed)
            self.assertIn("semantic_to", detailed)
            self.assertIn("transitions", detailed)
            self.assertGreaterEqual(len(detailed["transitions"]), 1)
            self.assertIsInstance(detailed["dominant_transition"], str)


if __name__ == "__main__":
    unittest.main()
