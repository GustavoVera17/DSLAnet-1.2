import argparse
import copy
import csv
import json
import os
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluate import build_model_from_args
from utils.dataset_v2 import CAVE_ROOT, CASSIDualDatasetV2
from utils.metrics_v2 import WAVELENGTHS_NM, compute_cube_metrics
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2


def get_args():
    parser = argparse.ArgumentParser(description="Phase 3: Self-supervised Test-Time Fine-Tuning (TTFT, zero GT)")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--config_json", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="v2")
    parser.add_argument("--blocks", type=int, default=None)
    parser.add_argument("--use_spatcab", type=bool, default=None)
    parser.add_argument("--use_speccab", type=bool, default=None)
    parser.add_argument("--use_ste_clamp", type=bool, default=None)
    parser.add_argument("--use_mask_init", type=bool, default=None)
    parser.add_argument("--use_physics_feedback", type=bool, default=None)
    parser.add_argument("--use_prism_dilation", type=bool, default=None)
    parser.add_argument("--use_bn", type=bool, default=None)
    parser.add_argument("--split", type=str, default="val_4", choices=["val_4", "test_12", "test_11"])
    parser.add_argument("--eval_mode", type=str, default="v1_patch", choices=["v1_patch", "quadrants"])
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--lambda_rgb", type=float, default=2.0)
    parser.add_argument("--lambda_curv", type=float, default=0.05)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--checkpoints", type=str, default="0,50,100,200")
    parser.add_argument(
        "--out_csv",
        type=str,
        default=os.path.join(REPO_ROOT, "results", "benchmarks", "ttft_results.csv"),
    )
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--tag", type=str, default="ttft")
    return parser.parse_args()


def summarize_records(records: list, step: int) -> dict:
    sub = [r for r in records if r["step"] == step]
    band_mean = np.mean([r["band_psnr"] for r in sub], axis=0).tolist()
    return {
        "step": int(step),
        "n_patches": len(sub),
        "elapsed_s_mean": float(np.mean([r["elapsed_s"] for r in sub])),
        "psnr": float(np.mean([r["psnr"] for r in sub])),
        "ssim": float(np.mean([r["ssim"] for r in sub])),
        "sam": float(np.mean([r["sam"] for r in sub])),
        "psnr_400": float(band_mean[0]),
        "psnr_550": float(band_mean[15]),
        "psnr_680": float(band_mean[28]),
        "psnr_690": float(band_mean[29]),
        "psnr_700": float(band_mean[30]),
        "loss_t": float(np.mean([r["loss_t"] for r in sub])),
        "band_psnr": band_mean,
    }


def main():
    args = get_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_steps = sorted({int(s.strip()) for s in args.checkpoints.split(",") if s.strip()})
    dataset = CASSIDualDatasetV2(
        root_dir=CAVE_ROOT,
        split_mode=args.split,
        patch_size=256,
        eval_mode=args.eval_mode,
        return_measurements=False,
    )
    physics = CASSiPhysicsV2(dataset.get_mask(), dataset.crf_np).to(device).eval()
    base_model, _ = build_model_from_args(args, device)
    base_state = copy.deepcopy(base_model.state_dict())

    loss_fn = SelfSupervisedLossV2(
        physics=physics,
        mode="v2_balanced",
        lambda_rgb=args.lambda_rgb,
        lambda_curv=args.lambda_curv,
    ).to(device)

    all_records = []
    for idx in range(len(dataset)):
        gt_cube, label = dataset[idx]
        gt_b = gt_cube.unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            cassi_real = physics.shift_forward(gt_b)
            rgb_real = physics.project_rgb(gt_b)

        # Fresh clone of pretrained weights for every scene (zero cross-contamination)
        base_model.load_state_dict(copy.deepcopy(base_state))
        base_model.train()
        optimizer = torch.optim.Adam(base_model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.steps), eta_min=args.lr * 0.1
        )

        elapsed_opt = 0.0

        def record_checkpoint(step_num: int, pred_tensor: torch.Tensor, losses_tuple):
            lt_val, lc_val, lr_val, lcurv_val = losses_tuple
            m = compute_cube_metrics(pred_tensor, gt_b)
            all_records.append({
                "tag": args.tag,
                "label": label,
                "step": int(step_num),
                "elapsed_s": float(elapsed_opt),
                "psnr": m["psnr"],
                "ssim": m["ssim"],
                "sam": m["sam"],
                "psnr_400": float(m["band_psnr"][0]),
                "psnr_550": float(m["band_psnr"][15]),
                "psnr_680": float(m["band_psnr"][28]),
                "psnr_690": float(m["band_psnr"][29]),
                "psnr_700": float(m["band_psnr"][30]),
                "loss_t": float(lt_val),
                "loss_cassi": float(lc_val),
                "loss_rgb": float(lr_val),
                "loss_curv": float(lcurv_val),
                "band_psnr": m["band_psnr"],
            })

        # Step 0 (zero-shot forward)
        with torch.no_grad():
            pred0 = base_model(cassi_real, rgb_real, physics)
            lt0, lc0, lr0, lcv0 = loss_fn(pred0, cassi_real, rgb_real)
        best_lt = float(lt0.item())
        best_pred = pred0.detach().clone()
        best_state_scene = copy.deepcopy(base_model.state_dict())
        best_losses = (best_lt, float(lc0.item()), float(lr0.item()), float(lcv0.item()))

        if 0 in ckpt_steps:
            record_checkpoint(0, best_pred, best_losses)

        for step in range(1, args.steps + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            if args.model_type == "v2":
                pred_s, aux_preds = base_model(cassi_real, rgb_real, physics, return_aux=True)
            else:
                pred_s = base_model(cassi_real, rgb_real, physics)
                aux_preds = []

            loss_main, loss_c, loss_r, loss_cv = loss_fn(pred_s, cassi_real, rgb_real)
            lt_main_val = float(loss_main.item())
            loss_total = loss_main
            if aux_preds and args.aux_weight > 0.0:
                aux_loss = sum(loss_fn(ax, cassi_real, rgb_real)[0] for ax in aux_preds) / len(aux_preds)
                loss_total = loss_total + (args.aux_weight * aux_loss)

            if not torch.isfinite(loss_total) or lt_main_val > 2.5 * best_lt:
                base_model.load_state_dict(copy.deepcopy(best_state_scene))
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.5
                scheduler.base_lrs = [bl * 0.5 for bl in scheduler.base_lrs]
                optimizer.state.clear()
                scheduler.step()
            else:
                if lt_main_val < best_lt:
                    best_lt = lt_main_val
                    best_pred = pred_s.detach().clone()
                    best_state_scene = copy.deepcopy(base_model.state_dict())
                    best_losses = (lt_main_val, float(loss_c.item()), float(loss_r.item()), float(loss_cv.item()))
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

            if step in ckpt_steps:
                with torch.no_grad():
                    pred_post = base_model(cassi_real, rgb_real, physics)
                    lt_p, lc_p, lr_p, lcv_p = loss_fn(pred_post, cassi_real, rgb_real)
                    lt_p_val = float(lt_p.item())
                    if torch.isfinite(lt_p) and lt_p_val < best_lt:
                        best_lt = lt_p_val
                        best_pred = pred_post.detach().clone()
                        best_state_scene = copy.deepcopy(base_model.state_dict())
                        best_losses = (lt_p_val, float(lc_p.item()), float(lr_p.item()), float(lcv_p.item()))

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_opt += time.perf_counter() - t0

            if step in ckpt_steps:
                record_checkpoint(step, best_pred, best_losses)

        s200 = [r for r in all_records if r["label"] == label and r["step"] == args.steps]
        s0 = [r for r in all_records if r["label"] == label and r["step"] == 0]
        if s0 and s200:
            print(
                f"  [{label:28s}] 0->{args.steps} steps ({elapsed_opt:.2f}s): "
                f"PSNR {s0[0]['psnr']:.2f}->{s200[0]['psnr']:.2f} dB | "
                f"SAM {s0[0]['sam']:.2f}->{s200[0]['sam']:.2f} deg | "
                f"700nm {s0[0]['psnr_700']:.2f}->{s200[0]['psnr_700']:.2f} dB",
                flush=True,
            )

    # Save per-scene/step CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    csv_fields = [
        "tag",
        "split",
        "eval_mode",
        "lr",
        "lambda_rgb",
        "lambda_curv",
        "label",
        "step",
        "elapsed_s",
        "psnr",
        "ssim",
        "sam",
        "psnr_400",
        "psnr_550",
        "psnr_680",
        "psnr_690",
        "psnr_700",
        "loss_t",
        "loss_cassi",
        "loss_rgb",
        "loss_curv",
    ]
    write_hdr = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        if write_hdr:
            w.writeheader()
        for r in all_records:
            w.writerow({
                "tag": r["tag"],
                "split": args.split,
                "eval_mode": args.eval_mode,
                "lr": args.lr,
                "lambda_rgb": args.lambda_rgb,
                "lambda_curv": args.lambda_curv,
                "label": r["label"],
                "step": r["step"],
                "elapsed_s": f"{r['elapsed_s']:.4f}",
                "psnr": f"{r['psnr']:.4f}",
                "ssim": f"{r['ssim']:.4f}",
                "sam": f"{r['sam']:.4f}",
                "psnr_400": f"{r['psnr_400']:.4f}",
                "psnr_550": f"{r['psnr_550']:.4f}",
                "psnr_680": f"{r['psnr_680']:.4f}",
                "psnr_690": f"{r['psnr_690']:.4f}",
                "psnr_700": f"{r['psnr_700']:.4f}",
                "loss_t": f"{r['loss_t']:.6f}",
                "loss_cassi": f"{r['loss_cassi']:.6f}",
                "loss_rgb": f"{r['loss_rgb']:.6f}",
                "loss_curv": f"{r['loss_curv']:.6f}",
            })

    summaries_all = [summarize_records(all_records, st) for st in ckpt_steps]
    unseen_records = [r for r in all_records if not r["label"].startswith("watercolors_ms")]
    summaries_unseen = (
        [summarize_records(unseen_records, st) for st in ckpt_steps]
        if len(unseen_records) < len(all_records)
        else None
    )

    print(f"\n=== SUMMARY [{args.tag}] split={args.split}/{args.eval_mode} lr={args.lr} curv={args.lambda_curv} ===")
    for s in summaries_all:
        print(
            f"  Step {s['step']:3d} ({s['elapsed_s_mean']:5.2f}s/scene): "
            f"PSNR={s['psnr']:.2f} dB | SSIM={s['ssim']:.4f} | SAM={s['sam']:.2f} deg | "
            f"400/550/680/690/700={s['psnr_400']:.2f}/{s['psnr_550']:.2f}/{s['psnr_680']:.2f}/{s['psnr_690']:.2f}/{s['psnr_700']:.2f}"
        )
    if summaries_unseen:
        print(f"--- Strictly 11 Unseen (excl. watercolors_ms) ---")
        for s in summaries_unseen:
            print(
                f"  Step {s['step']:3d} ({s['elapsed_s_mean']:5.2f}s/scene): "
                f"PSNR={s['psnr']:.2f} dB | SSIM={s['ssim']:.4f} | SAM={s['sam']:.2f} deg | "
                f"400/550/680/690/700={s['psnr_400']:.2f}/{s['psnr_550']:.2f}/{s['psnr_680']:.2f}/{s['psnr_690']:.2f}/{s['psnr_700']:.2f}"
            )

    out_json = args.out_json or os.path.join(
        REPO_ROOT, "results", "benchmarks", f"{args.tag}_{args.split}_{args.eval_mode}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tag": args.tag,
                "split": args.split,
                "eval_mode": args.eval_mode,
                "lr": args.lr,
                "lambda_rgb": args.lambda_rgb,
                "lambda_curv": args.lambda_curv,
                "wavelengths_nm": WAVELENGTHS_NM,
                "summaries_all": summaries_all,
                "summaries_unseen_11": summaries_unseen,
                "records": all_records,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
