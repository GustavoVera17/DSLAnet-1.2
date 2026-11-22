import csv
import math
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.dslanet_v2 import DSLAnetV2
from utils.dashboard import VisualDashboardGenerator
from utils.dataset_v2 import CAVE_ROOT, VAL_SCENES, CASSIDualDatasetV2
from utils.logger import CSVLogger, format_eta
from utils.metrics_v2 import compute_cube_metrics, sam_deg_fp32, sam_rad_fp32
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2, get_cave_crf, get_standard_mask


def _ref_shift_forward_loop(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    mask_exp = mask.expand(b, c, h, w)
    xm = x * mask_exp
    out = torch.zeros(b, h, w + c - 1, dtype=x.dtype, device=x.device)
    for k in range(c):
        out[:, :, k : k + w] = out[:, :, k : k + w] + xm[:, k, :, :]
    return out.unsqueeze(1)


def _ref_shift_back_loop(meas: torch.Tensor, num_bands: int = 31) -> torch.Tensor:
    meas2 = meas.squeeze(1)
    b, h, w_ext = meas2.shape
    w = w_ext - (num_bands - 1)
    return torch.stack([meas2[:, :, k : k + w] for k in range(num_bands)], dim=1)


class TestDSLAnet12Suite(unittest.TestCase):
    def test_01_physics_vectorized_equivalence(self):
        torch.manual_seed(0)
        mask = get_standard_mask(256, seed=42)
        crf = get_cave_crf()
        physics = CASSiPhysicsV2(mask, crf)

        x = torch.rand(2, 31, 256, 256, dtype=torch.float32)
        y_vec = physics.shift_forward(x)
        y_ref = _ref_shift_forward_loop(x, mask)
        self.assertLess(float((y_vec - y_ref).abs().max()), 1e-6)

        sb_vec = physics.shift_back(y_vec)
        sb_ref = _ref_shift_back_loop(y_vec, 31)
        self.assertLess(float((sb_vec - sb_ref).abs().max()), 1e-6)

    def test_02_loss_v2_balanced_and_curvature(self):
        mask = get_standard_mask(64, seed=42)
        crf = get_cave_crf()
        physics = CASSiPhysicsV2(mask, crf)
        loss_fn = SelfSupervisedLossV2(
            physics=physics,
            mode="v2_balanced",
            lambda_rgb=2.0,
            lambda_smooth=0.0,
            lambda_curv=0.25,
        )

        # Smooth spectrum vs oscillatory spectrum matching identical RGB projection
        gt_smooth = torch.full((1, 31, 64, 64), 0.5, dtype=torch.float32)
        cassi_gt = physics.shift_forward(gt_smooth)
        rgb_gt = physics.project_rgb(gt_smooth)

        lt_gt, lc_gt, lr_gt, lcurv_gt = loss_fn(gt_smooth, cassi_gt, rgb_gt)
        self.assertLess(float(lc_gt), 1e-10)
        self.assertLess(float(lr_gt), 1e-10)
        self.assertLess(float(lcurv_gt), 1e-10)
        self.assertLess(float(lt_gt), 1e-10)

        jitter = torch.zeros_like(gt_smooth)
        jitter[:, ::2] = 0.05
        jitter[:, 1::2] = -0.05
        noisy = torch.clamp(gt_smooth + jitter, 0.0, 1.0)
        _, _, _, lcurv_noisy = loss_fn(noisy, cassi_gt, rgb_gt)
        self.assertGreater(float(lcurv_noisy), 1e-3)

    def test_03_dslanet_v2_depths_size_and_forward_backward(self):
        mask = get_standard_mask(64, seed=42)
        crf = get_cave_crf()
        physics = CASSiPhysicsV2(mask, crf)

        variants = [
            ("baseline", False, False),
            ("spatcab", True, False),
            ("speccab", False, True),
            ("fullcab", True, True),
        ]
        expected_cuts = {4: 0, 8: 1, 12: 2, 16: 3, 20: 4}
        for vname, use_sp, use_sc in variants:
            for blocks in (4, 8, 12, 16, 20):
                model = DSLAnetV2(
                    num_blocks=blocks,
                    use_spatcab=use_sp,
                    use_speccab=use_sc,
                    use_mask_init=True,
                    use_physics_feedback=True,
                    use_prism_dilation=True,
                    use_bn=False,
                    use_ste_clamp=True,
                    use_checkpoint=False,
                    use_cab_residual=True,
                    stage_mode="per_4",
                )
                n_params = sum(p.numel() for p in model.parameters())
                size_mb = (n_params * 4.0) / (1024.0 ** 2)
                self.assertLess(size_mb, 1.5, f"{vname} {blocks}b exceeded 1.5 MB: {size_mb:.4f} MB")
                self.assertEqual(len(model.stage_cuts), expected_cuts[blocks])

        model12 = DSLAnetV2(
            num_blocks=12,
            use_spatcab=True,
            use_speccab=True,
            use_bn=False,
            use_ste_clamp=True,
            use_cab_residual=True,
            stage_mode="per_4",
        )
        x = torch.rand(1, 31, 64, 64, dtype=torch.float32)
        cassi = physics.shift_forward(x)
        rgb = physics.project_rgb(x)

        out, aux = model12(cassi, rgb, physics, return_aux=True)
        self.assertEqual(tuple(out.shape), (1, 31, 64, 64))
        self.assertEqual(len(aux), 2)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

        loss = out.mean() + 0.25 * sum(a.mean() for a in aux) / len(aux)
        loss.backward()
        has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model12.parameters())
        self.assertTrue(has_grad)

    def test_04_metrics_sam_rad_and_deg_consistency(self):
        torch.manual_seed(1)
        pred = torch.rand(1, 31, 32, 32, dtype=torch.float32) * 0.8 + 0.1
        targ = torch.rand(1, 31, 32, 32, dtype=torch.float32) * 0.8 + 0.1
        rad = sam_rad_fp32(pred, targ)
        deg = sam_deg_fp32(pred, targ)
        self.assertAlmostEqual(deg, math.degrees(rad), places=4)
        cube_m = compute_cube_metrics(pred, targ)
        self.assertIn("sam_rad", cube_m)
        self.assertAlmostEqual(cube_m["sam_rad"], rad, places=5)

    def test_05_csv_logger_format_and_columns(self):
        self.assertEqual(format_eta(0), "00:00:00:00")
        self.assertEqual(format_eta(90165), "01:01:02:45")
        self.assertEqual(format_eta(-5), "00:00:00:00")

        with tempfile.TemporaryDirectory() as tmpdir:
            logger = CSVLogger(results_dir=tmpdir, overwrite=True)
            logger.log_epoch(1, 0.123456, 28.51, 0.8123, 0.2345, 0.001, 3.5, total_epochs=10)
            logger.log_epoch(2, 0.098765, 30.12, 0.8765, 0.1987, 0.0009, 3.5, total_epochs=10)

            self.assertEqual(os.path.basename(logger.log_path), "trainlog.csv")
            with open(logger.log_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                rows[0],
                [
                    "Epoch",
                    "Train_Loss",
                    "Val_PSNR_dB",
                    "Val_SSIM",
                    "Val_SAM_rad",
                    "Learning_Rate",
                    "Epoch_Time_s",
                    "Estimated_Time_Remaining",
                ],
            )
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1][4], "0.2345")
            self.assertEqual(rows[1][7], "00:00:00:32")

    def test_06_dashboard_generator_headless(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gen = VisualDashboardGenerator(output_dir=tmpdir)
            meas = np.random.rand(64, 94).astype(np.float32)
            gt = np.random.rand(31, 64, 64).astype(np.float32)
            pred = np.random.rand(31, 64, 64).astype(np.float32)
            hist = {
                "epoch": [1, 20],
                "train_loss": [0.25, 0.05],
                "val_psnr": [24.0, 31.5],
                "val_ssim": [0.75, 0.91],
                "val_sam": [0.42, 0.21],
            }
            out_png = gen.generate(20, meas, gt, pred, history=hist, scene_name="unit_test")
            self.assertTrue(os.path.exists(out_png))
            self.assertGreater(os.path.getsize(out_png), 10_000)

    @unittest.skipUnless(os.path.isdir(CAVE_ROOT), "Local CAVE_Raw directory not found")
    def test_07_dataset_leak_free_splits(self):
        ds_tr = CASSIDualDatasetV2(CAVE_ROOT, split_mode="train_16", num_patches_per_img=2, augment=True)
        ds_va = CASSIDualDatasetV2(CAVE_ROOT, split_mode="val_4", eval_mode="quadrants")
        ds_t12 = CASSIDualDatasetV2(CAVE_ROOT, split_mode="test_12", eval_mode="v1_patch")
        ds_t11 = CASSIDualDatasetV2(CAVE_ROOT, split_mode="test_11", eval_mode="v1_patch")

        self.assertEqual(len(ds_tr), 32)
        self.assertEqual(len(ds_va), 16)
        self.assertEqual(len(ds_t12), 12)
        self.assertEqual(len(ds_t11), 11)
        self.assertNotIn("watercolors_ms", ds_t11.scene_names)
        self.assertTrue(set(ds_tr.scene_names).isdisjoint(set(VAL_SCENES)))
        self.assertTrue(set(ds_tr.scene_names).isdisjoint(set(ds_t12.scene_names)))
        self.assertTrue(set(VAL_SCENES).isdisjoint(set(ds_t12.scene_names)))

    def test_08_legacy_e2_checkpoint_compat(self):
        from evaluate import build_model_from_args

        cfg_path = os.path.join(REPO_ROOT, "results", "E2_final_800ep", "config.json")
        ckpt_path = os.path.join(REPO_ROOT, "results", "E2_final_800ep", "weights", "best_model.pth")
        self.assertTrue(os.path.exists(cfg_path))
        self.assertTrue(os.path.exists(ckpt_path))

        ns = SimpleNamespace(
            config_json=cfg_path,
            ckpt=ckpt_path,
            model_type="v2",
            blocks=None,
            use_spatcab=None,
            use_speccab=None,
            use_ste_clamp=None,
            use_mask_init=None,
            use_physics_feedback=None,
            use_prism_dilation=None,
            use_bn=None,
            use_cab_residual=None,
            stage_mode=None,
        )
        device = torch.device("cpu")
        model, resolved_type = build_model_from_args(ns, device)
        self.assertEqual(resolved_type, "v2")
        physics = CASSiPhysicsV2(get_standard_mask(256, seed=42), get_cave_crf()).to(device).eval()
        with torch.no_grad():
            pred = model(
                torch.rand(1, 1, 256, 286, dtype=torch.float32),
                torch.rand(1, 3, 256, 256, dtype=torch.float32),
                physics,
            )
        self.assertEqual(tuple(pred.shape), (1, 31, 256, 256))
        self.assertGreaterEqual(float(pred.min()), 0.0)
        self.assertLessEqual(float(pred.max()), 1.0)

    def test_09_onnx_models_valid(self):
        for fname in ("dslanet_v2_fullcab_12blocks.onnx", "dslanet_v2_E2_final_800ep.onnx"):
            onnx_path = os.path.join(REPO_ROOT, "onnx", fname)
            self.assertTrue(os.path.exists(onnx_path), f"Missing ONNX file: {onnx_path}")
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)


if __name__ == "__main__":
    unittest.main()
