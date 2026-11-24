"""Reproducible calibration mismatch, multi-seed AWGN, and crop-offset sensitivity probes on watercolors_ms."""

from __future__ import annotations

import argparse
import json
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
from utils.physics_v2 import CASSiPhysicsV2, get_cave_crf, get_standard_mask


def load_model(exp_dir: Path, device: torch.device) -> DSLAnetV2:
    cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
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
    state = torch.load(str(exp_dir / "weights" / "best_model.pth"), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def psnr_sam_torch(pred_b: torch.Tensor, gt_b: torch.Tensor) -> tuple[list[float], list[float]]:
    pred_c = pred_b.clamp(0.0, 1.0).float()
    gt_f = gt_b.float()
    mse_b = ((pred_c - gt_f) ** 2).mean(dim=(1, 2, 3))
    psnrs = [float(-10.0 * np.log10(max(float(m), 1e-12))) for m in mse_b.cpu().numpy()]

    dot = (pred_c * gt_f).sum(dim=1)
    den = pred_c.norm(dim=1) * gt_f.norm(dim=1) + 1e-8
    cos_v = torch.clamp(dot / den, -1.0 + 1e-7, 1.0 - 1e-7)
    sams = [float(s) for s in (torch.acos(cos_v).mean(dim=(1, 2)) * (180.0 / np.pi)).cpu().numpy()]
    return psnrs, sams


def stitch_quadrants(quads_bchw: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((1, 31, 512, 512), dtype=torch.float32)
    coords = [(0, 0), (0, 256), (256, 0), (256, 256)]
    for i, (sh, sw) in enumerate(coords):
        out[0, :, sh : sh + 256, sw : sw + 256] = quads_bchw[i]
    return out


def awgn_by_snr(sig: torch.Tensor, snr_db: float, gen: torch.Generator) -> torch.Tensor:
    pw = sig.pow(2).mean()
    n_std = torch.sqrt(pw / (10.0 ** (snr_db / 10.0)))
    noise = torch.randn(sig.shape, generator=gen, dtype=sig.dtype) * n_std
    return sig + noise


def run_crop_sensitivity(cube_full: np.ndarray, device: torch.device) -> dict:
    crf_np = get_cave_crf()
    mask_256 = get_standard_mask(256, seed=42)
    physics = CASSiPhysicsV2(mask_256, crf_np).to(device).eval()
    e2 = load_model(REPO_V2 / "results" / "E2_final_800ep", device)

    rng_v1 = np.random.RandomState(11)
    sh_v1 = int(rng_v1.randint(0, 256))
    sw_v1 = int(rng_v1.randint(0, 256))

    patches = {
        "v1_patch_153_191": cube_full[:, sh_v1 : sh_v1 + 256, sw_v1 : sw_v1 + 256],
        "centered_128_128": cube_full[:, 128:384, 128:384],
    }
    res = {"scene": "watercolors_ms", "v1_patch_coords": [sh_v1, sw_v1], "centered_coords": [128, 128]}
    with torch.no_grad():
        for name, arr in patches.items():
            gt = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
            pred = e2(physics.shift_forward(gt), physics.project_rgb(gt), physics)
            ps, sa = psnr_sam_torch(pred, gt)
            res[name] = {"psnr_db": round(ps[0], 4), "sam_deg": round(sa[0], 4)}
    res["delta_centered_minus_v1_patch_db"] = round(
        res["centered_128_128"]["psnr_db"] - res["v1_patch_153_191"]["psnr_db"], 4
    )
    res["delta_centered_minus_v1_patch_sam_deg"] = round(
        res["centered_128_128"]["sam_deg"] - res["v1_patch_153_191"]["sam_deg"], 4
    )
    out_path = AUX_DIR / "watercolors_crop_sensitivity.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_full_calibration_and_multiseed(cube_full: np.ndarray, device: torch.device) -> dict:
    crf_np = get_cave_crf()
    mask_256 = get_standard_mask(256, seed=42)
    physics_nom = CASSiPhysicsV2(mask_256, crf_np).to(device).eval()

    coords = [(0, 0), (0, 256), (256, 0), (256, 256)]
    gt_quads = torch.from_numpy(
        np.stack([cube_full[:, sh : sh + 256, sw : sw + 256] for sh, sw in coords], axis=0)
    )
    gt_full = torch.from_numpy(cube_full).unsqueeze(0)

    models = {
        "E2_final_800ep": load_model(REPO_V2 / "results" / "E2_final_800ep", device),
        "spatcab_4blocks": load_model(REPO_V2 / "results" / "spatcab_4blocks", device),
    }

    with torch.no_grad():
        cassi_nom = physics_nom.shift_forward(gt_quads)
        rgb_nom = physics_nom.project_rgb(gt_quads)

    def eval_batch(mod, cassi_in, rgb_in):
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = mod(cassi_in, rgb_in, physics_nom).clamp(0.0, 1.0)
        dt = time.perf_counter() - t0
        ps_q, sa_q = psnr_sam_torch(pred, gt_quads)
        full_pred = stitch_quadrants(pred)
        ps_f, sa_f = psnr_sam_torch(full_pred, gt_full)
        return {
            "full_psnr": ps_f[0],
            "full_sam": sa_f[0],
            "quad_psnr_mean": float(np.mean(ps_q)),
            "quad_psnr_std": float(np.std(ps_q, ddof=1)),
            "quad_sam_mean": float(np.mean(sa_q)),
            "quad_sam_std": float(np.std(sa_q, ddof=1)),
            "dt_s": round(dt, 2),
        }

    # Prebuild CRF-perturbed and 1-px shifted RGB measurements
    rng_crf = np.random.RandomState(42)
    delta_unit = rng_crf.randn(*crf_np.shape).astype(np.float32)
    rgb_shift_1px = torch.roll(rgb_nom, shifts=1, dims=-1)
    rgb_shift_1px[..., 0] = rgb_nom[..., 0]

    calib_out = {}
    for mname, mod in models.items():
        calib_out[mname] = {"nominal": eval_batch(mod, cassi_nom, rgb_nom)}
        for pct in (1, 3, 5):
            crf_pert = np.clip(crf_np * (1.0 + (pct / 100.0) * delta_unit), 0.0, None).astype(np.float32)
            phys_pert = CASSiPhysicsV2(mask_256, crf_pert).to(device).eval()
            with torch.no_grad():
                rgb_pert = phys_pert.project_rgb(gt_quads)
            calib_out[mname][f"crf_{pct}pct"] = eval_batch(mod, cassi_nom, rgb_pert)
        calib_out[mname]["rgb_shift_1px"] = eval_batch(mod, cassi_nom, rgb_shift_1px)

    awgn_out = {}
    for mname, mod in models.items():
        awgn_out[mname] = {}
        for snr in (20, 10):
            full_ps, quad_ps = [], []
            for seed in (1234, 1235, 1236):
                g = torch.Generator().manual_seed(seed)
                c_n = awgn_by_snr(cassi_nom, float(snr), g)
                r_n = awgn_by_snr(rgb_nom, float(snr), g)
                r = eval_batch(mod, c_n, r_n)
                full_ps.append(r["full_psnr"])
                quad_ps.append(r["quad_psnr_mean"])
            awgn_out[mname][f"{snr}dB"] = {
                "full_psnrs": full_ps,
                "full_mean": float(np.mean(full_ps)),
                "full_std": float(np.std(full_ps, ddof=1)),
                "quad_means": quad_ps,
                "quad_mean_of_means": float(np.mean(quad_ps)),
            }

    out = {"calibration_mismatch": calib_out, "awgn_multiseed": awgn_out}
    (AUX_DIR / "calibration_mismatch_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop-only", action="store_true", help="Run only fast watercolors_ms centered vs v1_patch check")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cpu")
    raw = sio.loadmat(str(WATERCOLORS_MAT))["cube"]
    cube_full = np.clip(raw.transpose(2, 0, 1).astype(np.float32) / 255.0, 0.0, 1.0)

    crop_res = run_crop_sensitivity(cube_full, device)
    print("Crop sensitivity:", json.dumps(crop_res))
    if not args.crop_only:
        full_res = run_full_calibration_and_multiseed(cube_full, device)
        print("Saved calibration_mismatch_probe.json:", list(full_res.keys()))


if __name__ == "__main__":
    main()
