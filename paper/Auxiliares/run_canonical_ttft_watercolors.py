"""Run exact canonical 200-step zero-GT TTFT (lr=1e-4) on watercolors_ms v1_patch (matching refine_ttft.py)."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

AUX_DIR = Path(__file__).resolve().parent
PAPER_DIR = AUX_DIR.parent
REPO_V2 = PAPER_DIR.parent
WATERCOLORS_MAT = Path(r"C:\Users\gusta\Downloads\CAVE\cave_data\Data\test\watercolors_ms.mat")

if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from models.dslanet_v2 import DSLAnetV2
from utils.metrics_v2 import compute_cube_metrics
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2, get_cave_crf, get_standard_mask


def local_sam_deg(pred_vec: np.ndarray, gt_vec: np.ndarray) -> float:
    dot = float(np.dot(pred_vec, gt_vec))
    denom = float(np.linalg.norm(pred_vec) * np.linalg.norm(gt_vec) + 1e-8)
    cos_v = np.clip(dot / denom, -1.0 + 1e-8, 1.0 - 1e-8)
    return float(np.degrees(np.arccos(cos_v)))


def main():
    torch.manual_seed(42)
    torch.set_num_threads(8)
    device = torch.device("cpu")

    # Load E2_final_800ep cleanly
    e2_dir = REPO_V2 / "results" / "E2_final_800ep"
    cfg = json.loads((e2_dir / "config.json").read_text(encoding="utf-8"))
    model = DSLAnetV2(
        num_blocks=cfg.get("blocks", 12),
        use_spatcab=cfg.get("use_spatcab", False),
        use_speccab=cfg.get("use_speccab", True),
        use_mask_init=cfg.get("use_mask_init", True),
        use_physics_feedback=cfg.get("use_physics_feedback", True),
        use_prism_dilation=cfg.get("use_prism_dilation", True),
        use_bn=cfg.get("use_bn", False),
        use_ste_clamp=cfg.get("use_ste_clamp", True),
        use_checkpoint=False,
        unfold_stride=cfg.get("unfold_stride", 1),
        use_cab_residual=cfg.get("use_cab_residual", False),
        stage_mode=cfg.get("stage_mode", "legacy"),
    )
    state = torch.load(str(e2_dir / "weights" / "best_model.pth"), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    # Load exact v1_patch of watercolors_ms (RandomState(11) -> 153, 191)
    raw = sio.loadmat(str(WATERCOLORS_MAT))["cube"]
    cube_full = np.clip(raw.transpose(2, 0, 1).astype(np.float32) / 255.0, 0.0, 1.0)
    rng_v1 = np.random.RandomState(11)
    sh_v1 = int(rng_v1.randint(0, 256))
    sw_v1 = int(rng_v1.randint(0, 256))
    patch_np = np.ascontiguousarray(cube_full[:, sh_v1 : sh_v1 + 256, sw_v1 : sw_v1 + 256])
    gt_b = torch.from_numpy(patch_np).unsqueeze(0).to(device=device, dtype=torch.float32)

    crf_np = get_cave_crf()
    mask_256 = get_standard_mask(256, seed=42)
    physics = CASSiPhysicsV2(mask_256, crf_np).to(device).eval()

    with torch.no_grad():
        cassi_real = physics.shift_forward(gt_b)
        rgb_real = physics.project_rgb(gt_b)

    steps = 200
    lr = 1e-4
    aux_weight = 0.25
    ckpt_steps = {0, 50, 100, 200}

    loss_fn = SelfSupervisedLossV2(
        physics=physics,
        mode="v2_balanced",
        lambda_rgb=2.0,
        lambda_curv=0.0,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    model.eval()
    with torch.no_grad():
        pred0 = model(cassi_real, rgb_real, physics)
        lt0, _, _, _ = loss_fn(pred0, cassi_real, rgb_real)
    best_lt = float(lt0.item())
    best_pred = pred0.detach().clone()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    checkpoints_log = []
    m0 = compute_cube_metrics(best_pred, gt_b)
    checkpoints_log.append({"step": 0, "elapsed_s": 0.0, "psnr": m0["psnr"], "ssim": m0["ssim"], "sam": m0["sam"]})
    print(f"[TTFT 200] v1_patch({sh_v1},{sw_v1}) step=0 PSNR={m0['psnr']:.4f} SAM={m0['sam']:.4f}", flush=True)

    model.train()
    elapsed_opt = 0.0
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        pred_s, aux_preds = model(cassi_real, rgb_real, physics, return_aux=True)
        loss_main, _, _, _ = loss_fn(pred_s, cassi_real, rgb_real)
        lt_main_val = float(loss_main.item())
        loss_total = loss_main
        if aux_preds and aux_weight > 0.0:
            aux_loss = sum(loss_fn(ax, cassi_real, rgb_real)[0] for ax in aux_preds) / len(aux_preds)
            loss_total = loss_total + (aux_weight * aux_loss)

        if not torch.isfinite(loss_total) or lt_main_val > 2.5 * best_lt:
            model.load_state_dict({k: v.detach().clone() for k, v in best_state.items()})
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.5
            scheduler.base_lrs = [bl * 0.5 for bl in scheduler.base_lrs]
            optimizer.state.clear()
            scheduler.step()
        else:
            if lt_main_val < best_lt:
                best_lt = lt_main_val
                best_pred = pred_s.detach().clone()
                if step % 10 == 0 or step in ckpt_steps:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        if step in ckpt_steps:
            was_train = model.training
            model.eval()
            with torch.no_grad():
                pred_post = model(cassi_real, rgb_real, physics)
                lt_p, _, _, _ = loss_fn(pred_post, cassi_real, rgb_real)
                lt_p_val = float(lt_p.item())
                if torch.isfinite(lt_p) and lt_p_val < best_lt:
                    best_lt = lt_p_val
                    best_pred = pred_post.detach().clone()
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if was_train:
                model.train()

        elapsed_opt += time.perf_counter() - t0

        if step in ckpt_steps or step % 25 == 0:
            ms = compute_cube_metrics(best_pred, gt_b)
            print(
                f"  step={step:3d}/{steps} ({elapsed_opt:6.1f}s): PSNR={ms['psnr']:.4f} dB | "
                f"SSIM={ms['ssim']:.4f} | SAM={ms['sam']:.4f} deg | loss={best_lt:.3e}",
                flush=True,
            )
            if step in ckpt_steps:
                checkpoints_log.append({
                    "step": step,
                    "elapsed_s": round(elapsed_opt, 2),
                    "psnr": ms["psnr"],
                    "ssim": ms["ssim"],
                    "sam": ms["sam"],
                })

    final_metrics = compute_cube_metrics(best_pred, gt_b)
    arr_tt = torch.clamp(best_pred[0], 0.0, 1.0).cpu().numpy().astype(np.float32)

    # Update watercolors_reconstructions.npz
    npz_path = AUX_DIR / "watercolors_reconstructions.npz"
    npz_old = dict(np.load(str(npz_path)))
    npz_old["patch_ttft"] = arr_tt
    tmp_npz = AUX_DIR / "watercolors_reconstructions_tmp.npz"
    np.savez_compressed(str(tmp_npz), **npz_old)
    tmp_npz.replace(npz_path)

    # Update computed_metrics.json
    cm_path = AUX_DIR / "computed_metrics.json"
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    cm["watercolors_v1_patch"]["ttft_steps"] = 200
    cm["watercolors_v1_patch"]["ttft_lr"] = 1e-4
    cm["watercolors_v1_patch"]["ttft_cpu_elapsed_s"] = round(elapsed_opt, 2)
    cm["watercolors_v1_patch"]["metrics"]["v2_ttft"] = {
        "psnr": float(final_metrics["psnr"]),
        "psnr_clamped": float(final_metrics["psnr_clamped"]),
        "ssim": float(final_metrics["ssim"]),
        "sam": float(final_metrics["sam"]),
        "sam_rad": float(math.radians(final_metrics["sam"])),
        "band_psnr": [float(v) for v in final_metrics["band_psnr"]],
        "min_val": float(arr_tt.min()),
        "max_val": float(arr_tt.max()),
    }

    point_logs = []
    for pt in cm["spectral_points"]:
        xp, yp = int(pt["x_patch"]), int(pt["y_patch"])
        gt_s = np.asarray(pt["gt"], dtype=np.float32)
        tt_s = arr_tt[:, yp, xp]
        sam_tt = round(local_sam_deg(tt_s, gt_s), 3)
        pt["v2_ttft"] = [float(v) for v in tt_s]
        pt["sam_ttft_deg"] = sam_tt
        point_logs.append({"id": pt["id"], "x_patch": xp, "y_patch": yp, "sam_e2": pt["sam_e2_deg"], "sam_b20": pt["sam_b20_deg"], "sam_ttft_200": sam_tt})
        print(f"  Point {pt['id']} ({xp},{yp}): E2={pt['sam_e2_deg']:.2f} | B20={pt['sam_b20_deg']:.2f} | TTFT-200={sam_tt:.2f} deg", flush=True)

    cm_path.write_text(json.dumps(cm, indent=2), encoding="utf-8")

    summary = {
        "scene": "watercolors_ms",
        "v1_patch": [sh_v1, sw_v1],
        "steps": steps,
        "lr": lr,
        "num_threads": 8,
        "elapsed_s": round(elapsed_opt, 2),
        "checkpoints": checkpoints_log,
        "final": {"psnr": final_metrics["psnr"], "ssim": final_metrics["ssim"], "sam": final_metrics["sam"]},
        "points": point_logs,
    }
    (AUX_DIR / "canonical_ttft_watercolors.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE] Updated watercolors_reconstructions.npz, computed_metrics.json, and canonical_ttft_watercolors.json", flush=True)


if __name__ == "__main__":
    main()
