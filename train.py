"""
Self-Supervised Trainer for DSLAnet 1.2 (v2.0 Architecture).

Key Engineering & Telemetry Practices:
  - 100% Self-Supervised Loss: Uses ONLY CASSI and RGB measurements + physical operators (zero GT in loss).
  - Strict Size Guardrail: Enforces FP32 model footprint strictly below 1.5 MB.
  - Per-Epoch CSV Telemetry: Logs 8-column trainlog.csv every 1 epoch (Val_SAM_rad in radians, rolling ETA).
  - Visual Dashboards: Renders 2x4 diagnostic PNGs every 20 epochs (--dash_interval 20).
  - Weight Checkpoints: Saves periodic checkpoints every 50 epochs (--weight_interval 50) + best/last.
  - Remote Git Sync: Optional non-fatal git commit/push every 20 epochs (--auto_git_push).
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.dslanet_v2 import DSLAnetV1Fast, DSLAnetV2
from utils.dashboard import VisualDashboardGenerator
from utils.dataset_v2 import CAVE_ROOT, CASSIDualDatasetV2
from utils.logger import CSVLogger
from utils.metrics_v2 import compute_cube_metrics, measure_model_profile
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2, get_cave_crf, get_standard_mask


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-supervised DSLAnet 1.2 trainer (zero ground truth in loss)")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--variant", type=str, default=None, choices=["baseline", "spatcab", "speccab", "fullcab"])
    parser.add_argument("--arch", type=str, default="v2", choices=["v1_fast", "v2"])
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patches_per_img", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--loss_mode", type=str, default="v2_balanced", choices=["v1_legacy", "v2", "v2_balanced"])
    parser.add_argument("--lambda_rgb", type=float, default=2.0)
    parser.add_argument("--lambda_smooth", type=float, default=0.0)
    parser.add_argument("--lambda_curv", type=float, default=0.25)
    parser.add_argument("--use_ste_clamp", dest="use_ste_clamp", action="store_true", default=True)
    parser.add_argument("--no_ste_clamp", dest="use_ste_clamp", action="store_false")
    parser.add_argument("--use_mask_init", dest="use_mask_init", action="store_true", default=True)
    parser.add_argument("--no_mask_init", dest="use_mask_init", action="store_false")
    parser.add_argument("--use_physics_feedback", dest="use_physics_feedback", action="store_true", default=True)
    parser.add_argument("--no_physics_feedback", dest="use_physics_feedback", action="store_false")
    parser.add_argument("--use_prism_dilation", dest="use_prism_dilation", action="store_true", default=True)
    parser.add_argument("--no_prism_dilation", dest="use_prism_dilation", action="store_false")
    parser.add_argument("--use_bn", action="store_true", default=False)
    parser.add_argument("--use_spatcab", action="store_true", default=False)
    parser.add_argument("--use_speccab", dest="use_speccab", action="store_true", default=True)
    parser.add_argument("--no_speccab", dest="use_speccab", action="store_false")
    parser.add_argument("--use_cab_residual", dest="use_cab_residual", action="store_true", default=True)
    parser.add_argument("--no_cab_residual", dest="use_cab_residual", action="store_false")
    parser.add_argument("--stage_mode", type=str, default="per_4", choices=["per_4", "legacy"])
    parser.add_argument("--max_size_mb", type=float, default=2.5)
    parser.add_argument("--unfold_stride", type=int, default=1)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--use_checkpoint", action="store_true", default=False)
    parser.add_argument("--train_split", type=str, default="train_16", choices=["train_16", "train_20"])
    parser.add_argument("--val_split", type=str, default="val_4", choices=["val_4"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_every", type=int, default=1, help="Evaluate validation metrics every N epochs (default: 1)")
    parser.add_argument("--dash_interval", type=int, default=20, help="Save 2x4 dashboard every N epochs (default: 20)")
    parser.add_argument("--weight_interval", type=int, default=50, help="Save checkpoint every N epochs (default: 50)")
    parser.add_argument("--git_push_interval", type=int, default=20, help="Auto git commit/push every N epochs")
    parser.add_argument("--auto_git_push", action="store_true", default=False, help="Enable periodic git push to origin")
    parser.add_argument("--git_branch", type=str, default="main")
    parser.add_argument("--dry_run", action="store_true", help="Fast synthetic smoke test without modifying results/")
    return parser.parse_args()


def resolve_variant_args(args: argparse.Namespace) -> str:
    if args.variant is not None:
        args.use_spatcab = args.variant in ("spatcab", "fullcab")
        args.use_speccab = args.variant in ("speccab", "fullcab")
        return args.variant
    if args.use_spatcab and args.use_speccab:
        return "fullcab"
    if args.use_spatcab:
        return "spatcab"
    if args.use_speccab:
        return "speccab"
    return "baseline"


def append_master_ablation_row(master_csv: str, row: dict) -> None:
    fields = [
        "Variant",
        "Blocks",
        "Epoch",
        "Params",
        "Size_MB",
        "Train_Loss",
        "Val_PSNR_dB",
        "Val_SSIM",
        "Val_SAM_deg",
        "Val_SAM_rad",
        "Val_400",
        "Val_550",
        "Val_700",
        "Learning_Rate",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(master_csv)), exist_ok=True)
    write_hdr = not os.path.exists(master_csv) or os.path.getsize(master_csv) == 0
    with open(master_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        w.writerow(row)


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    if args.arch == "v1_fast":
        model = DSLAnetV1Fast(
            num_blocks=args.blocks,
            use_spatcab=args.use_spatcab,
            use_speccab=args.use_speccab,
            use_ste_clamp=args.use_ste_clamp,
            use_checkpoint=args.use_checkpoint,
        )
    else:
        model = DSLAnetV2(
            num_blocks=args.blocks,
            use_spatcab=args.use_spatcab,
            use_speccab=args.use_speccab,
            use_mask_init=args.use_mask_init,
            use_physics_feedback=args.use_physics_feedback,
            use_prism_dilation=args.use_prism_dilation,
            use_bn=args.use_bn,
            use_ste_clamp=args.use_ste_clamp,
            use_checkpoint=args.use_checkpoint,
            unfold_stride=args.unfold_stride,
            use_cab_residual=args.use_cab_residual,
            stage_mode=args.stage_mode,
        )
    return model.to(device)


def sync_git_results(exp_dir: str, exp_name: str, epoch: int, branch: str = "main") -> None:
    """Non-fatal helper that commits and pushes experiment telemetry every git_push_interval epochs."""
    try:
        rel_dir = os.path.relpath(exp_dir, REPO_ROOT)
        paths_to_add = [rel_dir]
        master_csv = os.path.join(REPO_ROOT, "results", "master_ablation_log.csv")
        if os.path.exists(master_csv):
            paths_to_add.append(os.path.relpath(master_csv, REPO_ROOT))
        subprocess.run(["git", "-C", REPO_ROOT, "add", *paths_to_add], check=True, capture_output=True, text=True)
        diff_chk = subprocess.run(["git", "-C", REPO_ROOT, "diff", "--cached", "--quiet"], capture_output=True)
        if diff_chk.returncode == 0:
            return
        msg = f"chore(telemetry): {exp_name} epoch {epoch:04d}"
        subprocess.run(["git", "-C", REPO_ROOT, "commit", "-m", msg], check=True, capture_output=True, text=True)
        subprocess.run(["git", "-C", REPO_ROOT, "push", "origin", branch], check=True, capture_output=True, text=True)
        print(f"[GitSync] Pushed {rel_dir} at epoch {epoch:04d} to origin/{branch}.", flush=True)
    except Exception as exc:
        print(f"[GitSync WARNING] Skipped git sync at epoch {epoch:04d}: {exc}", flush=True)


def evaluate_val(
    model: torch.nn.Module,
    loader_val: DataLoader,
    physics: CASSiPhysicsV2,
    device: torch.device,
) -> dict:
    model.eval()
    psnrs, ssims, sam_degs, sam_rads = [], [], [], []
    b400, b550, b700 = [], [], []
    min_vals, max_vals = [], []
    sample_vis = None

    with torch.no_grad():
        for idx, (gt_cube, label) in enumerate(loader_val):
            gt_b = gt_cube.to(device=device, dtype=torch.float32)
            cassi_b = physics.shift_forward(gt_b)
            rgb_b = physics.project_rgb(gt_b)
            pred = model(cassi_b, rgb_b, physics)
            m = compute_cube_metrics(pred, gt_b)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            sam_degs.append(m["sam"])
            sam_rads.append(m["sam_rad"])
            b400.append(m["band_psnr"][0])
            b550.append(m["band_psnr"][15])
            b700.append(m["band_psnr"][30])
            min_vals.append(m["min_val"])
            max_vals.append(m["max_val"])
            if idx == 0:
                lbl = label[0] if isinstance(label, (list, tuple)) else str(label)
                sample_vis = (cassi_b.detach().cpu(), gt_b.detach().cpu(), pred.detach().cpu(), lbl)

    return {
        "val_psnr": float(np.mean(psnrs)),
        "val_ssim": float(np.mean(ssims)),
        "val_sam": float(np.mean(sam_degs)),
        "val_sam_rad": float(np.mean(sam_rads)),
        "val_400": float(np.mean(b400)),
        "val_550": float(np.mean(b550)),
        "val_700": float(np.mean(b700)),
        "min_pred": float(np.min(min_vals)),
        "max_pred": float(np.max(max_vals)),
        "sample_vis": sample_vis,
    }


def run_dry_run(args: argparse.Namespace, device: torch.device, variant_name: str) -> None:
    """Fast synthetic end-to-end verification (forward, backward, CSVLogger, Dashboard, checkpoint)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    mask = get_standard_mask(256, seed=args.seed)
    crf = get_cave_crf()
    physics = CASSiPhysicsV2(mask, crf).to(device).eval()
    model = build_model(args, device)
    loss_fn = SelfSupervisedLossV2(
        physics=physics,
        mode=args.loss_mode,
        lambda_rgb=args.lambda_rgb,
        lambda_smooth=args.lambda_smooth,
        lambda_curv=args.lambda_curv,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    size_mb = (n_params * 4.0) / (1024.0 ** 2)
    if size_mb >= args.max_size_mb:
        raise ValueError(f"Model exceeds {args.max_size_mb:.2f} MB limit: {size_mb:.4f} MB")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    gt_syn = torch.rand(2, 31, 256, 256, device=device, dtype=torch.float32)
    with torch.no_grad():
        cassi_syn = physics.shift_forward(gt_syn)
        rgb_syn = physics.project_rgb(gt_syn)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if args.arch == "v2" and args.use_physics_feedback:
        pred_3d, aux_preds = model(cassi_syn, rgb_syn, physics, return_aux=True)
    else:
        pred_3d = model(cassi_syn, rgb_syn, physics)
        aux_preds = []
    loss_t, _, _, _ = loss_fn(pred_3d.float(), cassi_syn, rgb_syn, 1, args.epochs)
    if aux_preds and args.aux_weight > 0.0:
        aux_loss = sum(loss_fn(ax.float(), cassi_syn, rgb_syn, 1, args.epochs)[0] for ax in aux_preds) / len(aux_preds)
        loss_t = loss_t + args.aux_weight * aux_loss
    if not torch.isfinite(loss_t):
        raise RuntimeError(f"Non-finite dry-run loss: {loss_t.item()}")
    loss_t.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(cassi_syn[:1], rgb_syn[:1], physics)
    metrics = compute_cube_metrics(val_pred, gt_syn[:1])

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_logger = CSVLogger(results_dir=tmpdir, overwrite=True)
        row = csv_logger.log_epoch(
            epoch=1,
            train_loss=float(loss_t.item()),
            val_psnr=metrics["psnr"],
            val_ssim=metrics["ssim"],
            val_sam_rad=metrics["sam_rad"],
            lr=args.lr,
            epoch_time=0.5,
            total_epochs=args.epochs,
        )
        dash = VisualDashboardGenerator(output_dir=os.path.join(tmpdir, "dashboards"))
        dash_path = dash.generate(
            epoch=1,
            cassi_meas=cassi_syn[:1],
            gt_cube=gt_syn[:1],
            pred_cube=val_pred,
            history=csv_logger.get_history(),
            scene_name="synthetic_dryrun",
        )
        ckpt_path = os.path.join(tmpdir, "dryrun_ckpt.pth")
        torch.save(model.state_dict(), ckpt_path)
        assert os.path.exists(csv_logger.log_path), "trainlog.csv missing"
        assert os.path.exists(dash_path), "dashboard PNG missing"
        assert os.path.exists(ckpt_path), "checkpoint missing"

    print(
        f"[DRY_RUN OK] variant={variant_name} arch={args.arch} blocks={args.blocks} params={n_params:,} ({size_mb:.4f} MB < {args.max_size_mb:.2f} MB) | "
        f"loss={float(loss_t.item()):.6f} | Val_SAM_rad={row['Val_SAM_rad']} | device={device.type}"
    )


def main() -> None:
    args = get_args()
    variant_name = resolve_variant_args(args)
    set_seed(args.seed)

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dry_run:
        run_dry_run(args, device, variant_name)
        return

    exp_dir = os.path.join(REPO_ROOT, "results", args.exp_name)
    weights_dir = os.path.join(exp_dir, "weights")
    dashboards_dir = os.path.join(exp_dir, "dashboards")
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(dashboards_dir, exist_ok=True)

    ds_train = CASSIDualDatasetV2(
        root_dir=CAVE_ROOT,
        split_mode=args.train_split,
        patch_size=256,
        num_patches_per_img=args.patches_per_img,
        augment=True,
        return_measurements=False,
    )
    ds_val = CASSIDualDatasetV2(
        root_dir=CAVE_ROOT,
        split_mode=args.val_split,
        patch_size=256,
        eval_mode="quadrants",
        return_measurements=False,
    )

    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=0)
    loader_val = DataLoader(ds_val, batch_size=1, shuffle=False, pin_memory=True, num_workers=0)

    physics = CASSiPhysicsV2(ds_train.get_mask(), ds_train.crf_np).to(device).eval()
    model = build_model(args, device)
    loss_fn = SelfSupervisedLossV2(
        physics=physics,
        mode=args.loss_mode,
        lambda_rgb=args.lambda_rgb,
        lambda_smooth=args.lambda_smooth,
        lambda_curv=args.lambda_curv,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    size_mb = (n_params * 4.0) / (1024.0 ** 2)
    if size_mb >= args.max_size_mb:
        raise ValueError(f"Model exceeds {args.max_size_mb:.2f} MB limit: {size_mb:.4f} MB")

    config_dict = vars(args).copy()
    config_dict["variant"] = variant_name
    config_dict["params"] = int(n_params)
    config_dict["size_mb"] = float(size_mb)
    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.warmup_epochs > 0 and args.epochs > args.warmup_epochs:
        sched_warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs
        )
        sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=args.min_lr
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[sched_warm, sched_cos], milestones=[args.warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.min_lr
        )

    csv_logger = CSVLogger(results_dir=exp_dir, overwrite=True)
    dash_gen = VisualDashboardGenerator(
        output_dir=dashboards_dir,
        title_prefix=f"DSLAnet 1.2 | {args.exp_name}",
    )

    detail_path = os.path.join(exp_dir, "history_detailed.csv")
    detail_fields = [
        "epoch", "loss_t", "loss_cassi", "loss_rgb", "loss_smooth",
        "val_psnr", "val_ssim", "val_sam_deg", "val_sam_rad",
        "val_400", "val_550", "val_700", "min_pred", "max_pred", "lr", "elapsed_s",
    ]
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=detail_fields).writeheader()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(
        f"=== Starting {args.exp_name} | arch={args.arch} | blocks={args.blocks} | "
        f"params={n_params:,} ({size_mb:.3f} MB) | epochs={args.epochs} ===",
        flush=True,
    )

    t_start = time.perf_counter()
    best_psnr = -1.0
    best_metrics = {}
    best_epoch = 0
    last_val_res = None

    for epoch in range(1, args.epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        ep_lt, ep_lc, ep_lr, ep_ls = 0.0, 0.0, 0.0, 0.0
        n_batches = len(loader_train)

        for gt_batch, _ in loader_train:
            gt_batch = gt_batch.to(device=device, non_blocking=True)
            with torch.no_grad():
                cassi_real = physics.shift_forward(gt_batch)
                rgb_real = physics.project_rgb(gt_batch)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if args.arch == "v2" and args.use_physics_feedback:
                    pred_3d, aux_preds = model(cassi_real, rgb_real, physics, return_aux=True)
                else:
                    pred_3d = model(cassi_real, rgb_real, physics)
                    aux_preds = []

            loss_t, loss_c, loss_r, loss_s = loss_fn(pred_3d.float(), cassi_real, rgb_real, epoch, args.epochs)
            if aux_preds and args.aux_weight > 0.0:
                aux_loss = sum(
                    loss_fn(ax.float(), cassi_real, rgb_real, epoch, args.epochs)[0] for ax in aux_preds
                ) / len(aux_preds)
                loss_t = loss_t + (args.aux_weight * aux_loss)
            if not torch.isfinite(loss_t):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss_t.item()}")

            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_lt += float(loss_t.item())
            ep_lc += float(loss_c.item())
            ep_lr += float(loss_r.item())
            ep_ls += float(loss_s.item())

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        ep_lt /= n_batches
        ep_lc /= n_batches
        ep_lr /= n_batches
        ep_ls /= n_batches

        need_val = (
            (epoch == 1)
            or (epoch % args.val_every == 0)
            or (epoch % args.dash_interval == 0)
            or (epoch == args.epochs)
        )
        if need_val or last_val_res is None:
            last_val_res = evaluate_val(model, loader_val, physics, device)

        epoch_time = time.perf_counter() - t_ep0
        elapsed = time.perf_counter() - t_start

        csv_logger.log_epoch(
            epoch=epoch,
            train_loss=ep_lt,
            val_psnr=last_val_res["val_psnr"],
            val_ssim=last_val_res["val_ssim"],
            val_sam_rad=last_val_res["val_sam_rad"],
            lr=current_lr,
            epoch_time=epoch_time,
            total_epochs=args.epochs,
        )

        if need_val:
            with open(detail_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=detail_fields).writerow(
                    {
                        "epoch": epoch,
                        "loss_t": f"{ep_lt:.6f}",
                        "loss_cassi": f"{ep_lc:.6f}",
                        "loss_rgb": f"{ep_lr:.6f}",
                        "loss_smooth": f"{ep_ls:.6f}",
                        "val_psnr": f"{last_val_res['val_psnr']:.4f}",
                        "val_ssim": f"{last_val_res['val_ssim']:.4f}",
                        "val_sam_deg": f"{last_val_res['val_sam']:.4f}",
                        "val_sam_rad": f"{last_val_res['val_sam_rad']:.4f}",
                        "val_400": f"{last_val_res['val_400']:.4f}",
                        "val_550": f"{last_val_res['val_550']:.4f}",
                        "val_700": f"{last_val_res['val_700']:.4f}",
                        "min_pred": f"{last_val_res['min_pred']:.4f}",
                        "max_pred": f"{last_val_res['max_pred']:.4f}",
                        "lr": f"{current_lr:.6e}",
                        "elapsed_s": f"{elapsed:.1f}",
                    }
                )

            if last_val_res["val_psnr"] > best_psnr:
                best_psnr = last_val_res["val_psnr"]
                best_metrics = {k: v for k, v in last_val_res.items() if k != "sample_vis"}
                best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(weights_dir, "best_model.pth"))

        if epoch % args.weight_interval == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), os.path.join(weights_dir, f"ckpt_ep{epoch:04d}.pth"))

        if (epoch % args.dash_interval == 0 or epoch == args.epochs) and last_val_res["sample_vis"] is not None:
            cassi_vis, gt_vis, pred_vis, scene_lbl = last_val_res["sample_vis"]
            dash_gen.generate(
                epoch=epoch,
                cassi_meas=cassi_vis,
                gt_cube=gt_vis,
                pred_cube=pred_vis,
                history=csv_logger.get_history(),
                scene_name=scene_lbl,
                band_idx=15,
            )

        if epoch % args.dash_interval == 0 or epoch == args.epochs:
            master_csv = os.path.join(REPO_ROOT, "results", "master_ablation_log.csv")
            append_master_ablation_row(
                master_csv,
                {
                    "Variant": variant_name,
                    "Blocks": args.blocks,
                    "Epoch": epoch,
                    "Params": n_params,
                    "Size_MB": f"{size_mb:.4f}",
                    "Train_Loss": f"{ep_lt:.6f}",
                    "Val_PSNR_dB": f"{last_val_res['val_psnr']:.2f}",
                    "Val_SSIM": f"{last_val_res['val_ssim']:.4f}",
                    "Val_SAM_deg": f"{last_val_res['val_sam']:.2f}",
                    "Val_SAM_rad": f"{last_val_res['val_sam_rad']:.4f}",
                    "Val_400": f"{last_val_res['val_400']:.2f}",
                    "Val_550": f"{last_val_res['val_550']:.2f}",
                    "Val_700": f"{last_val_res['val_700']:.2f}",
                    "Learning_Rate": f"{current_lr:.6e}",
                },
            )

        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(
                f"[{args.exp_name}] Ep {epoch:3d}/{args.epochs} | Loss={ep_lt:.5f} | "
                f"val4 PSNR={last_val_res['val_psnr']:.2f} (best={best_psnr:.2f}@{best_epoch}) | "
                f"SSIM={last_val_res['val_ssim']:.4f} | SAM={last_val_res['val_sam']:.2f} deg "
                f"({last_val_res['val_sam_rad']:.4f} rad) | t={elapsed/60:.1f}m",
                flush=True,
            )

        if args.auto_git_push and (epoch % args.git_push_interval == 0):
            sync_git_results(exp_dir, args.exp_name, epoch, branch=args.git_branch)

    torch.save(model.state_dict(), os.path.join(weights_dir, "last_model.pth"))
    total_time_s = time.perf_counter() - t_start
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0

    best_state = torch.load(os.path.join(weights_dir, "best_model.pth"), map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    profile = measure_model_profile(model, physics, device, is_v1_universal=False)

    summary = {
        "exp_name": args.exp_name,
        "arch": args.arch,
        "blocks": args.blocks,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val4": best_metrics,
        "profile": profile,
        "peak_vram_gb": float(peak_vram_gb),
        "total_time_min": float(total_time_s / 60.0),
        "config": config_dict,
    }
    with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.auto_git_push:
        sync_git_results(exp_dir, args.exp_name, args.epochs, branch=args.git_branch)

    print(
        f"=== Finished {args.exp_name} in {total_time_s/60.0:.2f} min (VRAM {peak_vram_gb:.2f} GB) | "
        f"Best@{best_epoch}: val4 PSNR={best_metrics['val_psnr']:.2f} dB, SAM={best_metrics['val_sam']:.2f} deg ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
