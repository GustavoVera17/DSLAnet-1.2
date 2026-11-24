"""Quantitative paper evaluation suite for DSLAnet 1.2 IEEE manuscript.

Runs:
1. Parity sanity check on watercolors_ms.mat (v1_patch img_idx=11 vs official 33.5274 dB).
2. Exact parameter, FP32 MB, GMAC, and GFLOP profiling (256x256 and 512x512) across
   DSLAnet-1.2 (20 sweep models + E2_final_800ep), DSLAnet-1.1, YamawakiNet, and Xie SIR-CNN.
3. Measurement AWGN robustness ablation (SNR in {inf, 40, 30, 20, 10} dB) on watercolors_ms.
4. Full 512x512 quadrant reconstruction, band-wise profiles (400-700 nm), and pointwise
   spectral signatures at P1..P5 for DSLAnet-1.1, DSLAnet-1.2 Instant, and DSLAnet-1.2 + TTFT.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

AUX_DIR = Path(__file__).resolve().parent
PAPER_DIR = AUX_DIR.parent
REPO_V2 = PAPER_DIR.parent
TESIS_ROOT = REPO_V2.parent
REPO_V1 = TESIS_ROOT / "DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network"
REPO_YAMAWAKI = TESIS_ROOT / "Recreating-Lightweight-Hyperspectral-Image-Reconstruction"
REPO_XIE = TESIS_ROOT / "Recreating-Dual-camera-snapshot-hyperspectral-imaging-system"
WATERCOLORS_MAT = Path(r"C:\Users\gusta\Downloads\CAVE\cave_data\Data\test\watercolors_ms.mat")

if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from models.dslanet_v2 import DSLAnetV2, SpecCABFast
from utils.metrics_v2 import WAVELENGTHS_NM, compute_cube_metrics
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2, get_cave_crf, get_standard_mask


def load_module_from_file(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_watercolors_cube() -> np.ndarray:
    """Return [31, 512, 512] float32 reflectance cube in [0, 1]."""
    mat = sio.loadmat(str(WATERCOLORS_MAT))
    raw = mat["cube"]  # (512, 512, 31) uint8
    cube = raw.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.clip(cube, 0.0, 1.0)


def count_macs_model(model: nn.Module, forward_fn, h: int, w: int) -> dict:
    """Count exact MACs using PyTorch hooks + explicit accounting for SpecCABFast F.conv2d."""
    total_macs = 0
    handles = []

    def conv2d_hook(mod: nn.Conv2d, inp, out):
        nonlocal total_macs
        # out shape: [B, Cout, Hout, Wout]
        b, cout, hout, wout = out.shape
        kh, kw = mod.kernel_size
        cin_per_grp = mod.in_channels // mod.groups
        total_macs += b * cout * hout * wout * cin_per_grp * kh * kw

    def conv3d_hook(mod: nn.Conv3d, inp, out):
        nonlocal total_macs
        b, cout, dout, hout, wout = out.shape
        kd, kh, kw = mod.kernel_size
        cin_per_grp = mod.in_channels // mod.groups
        total_macs += b * cout * dout * hout * wout * cin_per_grp * kd * kh * kw

    def linear_hook(mod: nn.Linear, inp, out):
        nonlocal total_macs
        b = out.shape[0] if out.ndim >= 2 else 1
        total_macs += b * mod.in_features * mod.out_features

    def speccab_fast_hook(mod: SpecCABFast, inp, out):
        nonlocal total_macs
        # F.conv2d(x, weight) with 31x31x1x1 kernel + tiny Toeplitz kernel combo (3+5+7)*3
        b, c, hout, wout = out.shape
        total_macs += b * c * c * hout * wout + 45

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Conv3d):
            handles.append(m.register_forward_hook(conv3d_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, SpecCABFast):
            handles.append(m.register_forward_hook(speccab_fast_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        forward_fn()
    for hd in handles:
        hd.remove()
    if was_training:
        model.train()

    num_params = sum(p.numel() for p in model.parameters())
    size_mb = (num_params * 4.0) / (1024.0 ** 2)
    gmacs = total_macs / 1e9
    gflops = 2.0 * gmacs
    return {
        "params": int(num_params),
        "size_mb": float(size_mb),
        "macs": int(total_macs),
        "gmacs": float(gmacs),
        "gflops": float(gflops),
    }


def add_awgn_snr(tensor: torch.Tensor, snr_db: float | None, rng: np.random.Generator) -> torch.Tensor:
    if snr_db is None or math.isinf(snr_db):
        return tensor
    sig_pow = float(torch.mean(tensor ** 2).item())
    sigma = math.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)))
    noise = rng.normal(0.0, sigma, size=tuple(tensor.shape)).astype(np.float32)
    return tensor + torch.from_numpy(noise).to(tensor.device)


def build_v2_from_config(cfg_path: Path, ckpt_path: Path, device: torch.device) -> tuple[DSLAnetV2, dict]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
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
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg


def run_ttft_patch(
    base_model: DSLAnetV2,
    cassi_real: torch.Tensor,
    rgb_real: torch.Tensor,
    physics: CASSiPhysicsV2,
    steps: int = 200,
    lr: float = 1e-4,
    lambda_rgb: float = 2.0,
    lambda_curv: float = 0.0,
    aux_weight: float = 0.25,
) -> torch.Tensor:
    """Zero-GT closed-loop Test-Time Fine-Tuning matching refine_ttft.py protocol."""
    model = copy.deepcopy(base_model).train()
    loss_fn = SelfSupervisedLossV2(
        physics=physics,
        mode="v2_balanced",
        lambda_rgb=lambda_rgb,
        lambda_curv=lambda_curv,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps), eta_min=lr * 0.1
    )

    with torch.no_grad():
        pred0 = model(cassi_real, rgb_real, physics)
        lt0, _, _, _ = loss_fn(pred0, cassi_real, rgb_real)
    best_lt = float(lt0.item())
    best_pred = pred0.detach().clone()
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred_s, aux_preds = model(cassi_real, rgb_real, physics, return_aux=True)
        loss_main, _, _, _ = loss_fn(pred_s, cassi_real, rgb_real)
        lt_main_val = float(loss_main.item())
        loss_total = loss_main
        if aux_preds and aux_weight > 0.0:
            aux_loss = sum(loss_fn(ax, cassi_real, rgb_real)[0] for ax in aux_preds) / len(aux_preds)
            loss_total = loss_total + (aux_weight * aux_loss)

        if not torch.isfinite(loss_total) or lt_main_val > 2.5 * best_lt:
            model.load_state_dict(copy.deepcopy(best_state))
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.5
            scheduler.base_lrs = [bl * 0.5 for bl in scheduler.base_lrs]
            optimizer.state.clear()
            scheduler.step()
            continue

        if lt_main_val < best_lt:
            best_lt = lt_main_val
            best_pred = pred_s.detach().clone()
            best_state = copy.deepcopy(model.state_dict())

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    return best_pred


def local_sam_deg(pred_vec: np.ndarray, gt_vec: np.ndarray) -> float:
    dot = float(np.dot(pred_vec, gt_vec))
    denom = float(np.linalg.norm(pred_vec) * np.linalg.norm(gt_vec) + 1e-8)
    cos_v = np.clip(dot / denom, -1.0 + 1e-8, 1.0 - 1e-8)
    return float(np.degrees(np.arccos(cos_v)))


def main():
    device = torch.device("cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    cube_full = load_watercolors_cube()  # [31, 512, 512]
    crf_np = get_cave_crf()
    mask_256 = get_standard_mask(256, seed=42)
    physics_256 = CASSiPhysicsV2(mask_256, crf_np).to(device).eval()

    # 1. Parity Check against DSLAnet-1.2 official benchmark (watercolors_ms v1_patch = 33.5274 dB)
    e2_cfg_path = REPO_V2 / "results" / "E2_final_800ep" / "config.json"
    e2_ckpt_path = REPO_V2 / "results" / "E2_final_800ep" / "weights" / "best_model.pth"
    e2_model, _ = build_v2_from_config(e2_cfg_path, e2_ckpt_path, device)

    rng_v1 = np.random.RandomState(11)
    sh_v1 = int(rng_v1.randint(0, 256))
    sw_v1 = int(rng_v1.randint(0, 256))
    patch_v1 = torch.from_numpy(
        np.ascontiguousarray(cube_full[:, sh_v1 : sh_v1 + 256, sw_v1 : sw_v1 + 256])
    ).unsqueeze(0)
    with torch.no_grad():
        c_v1 = physics_256.shift_forward(patch_v1)
        r_v1 = physics_256.project_rgb(patch_v1)
        p_v1 = e2_model(c_v1, r_v1, physics_256)
    m_parity = compute_cube_metrics(p_v1, patch_v1)
    parity_diff = abs(m_parity["psnr"] - 33.5274)
    print(f"[PARITY CHECK] watercolors_ms v1_patch (sh={sh_v1}, sw={sw_v1}): PSNR={m_parity['psnr']:.4f} dB (expected 33.5274, diff={parity_diff:.4f})")
    if parity_diff > 0.20:
        raise RuntimeError(f"Parity check failed: diff={parity_diff:.4f} dB > 0.20 dB")

    # 2. Exact MACs / GFLOPs / Params Complexity Profiling
    print("\n=== COMPLEXITY PROFILING (256x256 & 512x512) ===")
    v1_mod = load_module_from_file("v1_dslanet_universal", REPO_V1 / "models" / "dslanet_universal.py")
    yam_mod = load_module_from_file("yamawaki_net_mod", REPO_YAMAWAKI / "models" / "yamawaki_net.py")
    saved_models_mods = {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")}
    for k in list(saved_models_mods.keys()):
        del sys.modules[k]
    sys.path.insert(0, str(REPO_XIE))
    from models.sir_cnn import SpectralImageReconstructionCNN
    sys.path.remove(str(REPO_XIE))
    for k in list(sys.modules.keys()):
        if k == "models" or k.startswith("models."):
            del sys.modules[k]
    sys.modules.update(saved_models_mods)

    mask_512 = get_standard_mask(512, seed=42)
    physics_512 = CASSiPhysicsV2(mask_512, crf_np).to(device).eval()

    complexity_rows = []
    # Profile all 20 DSLAnet-1.2 sweep configs + E2_final_800ep
    variants = [
        ("baseline", False, False),
        ("spatcab", True, False),
        ("speccab", False, True),
        ("fullcab", True, True),
    ]
    for vname, use_sp, use_sc in variants:
        for blk in [4, 8, 12, 16, 20]:
            m2 = DSLAnetV2(
                num_blocks=blk,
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
            ).eval()
            c256 = torch.rand(1, 1, 256, 286)
            r256 = torch.rand(1, 3, 256, 256)
            c512 = torch.rand(1, 1, 512, 542)
            r512 = torch.rand(1, 3, 512, 512)
            prof256 = count_macs_model(m2, lambda: m2(c256, r256, physics_256), 256, 256)
            prof512 = count_macs_model(m2, lambda: m2(c512, r512, physics_512), 512, 512)
            complexity_rows.append({
                "model": f"DSLAnet-1.2_{vname}_{blk}B",
                "family": vname,
                "blocks": blk,
                "params": prof256["params"],
                "size_mb": round(prof256["size_mb"], 4),
                "gmacs_256": round(prof256["gmacs"], 4),
                "gflops_256": round(prof256["gflops"], 4),
                "gmacs_512": round(prof512["gmacs"], 4),
                "gflops_512": round(prof512["gflops"], 4),
            })

    # E2_final_800ep (stage_mode="legacy", use_cab_residual=False, speccab=True, 12B)
    prof_e2_256 = count_macs_model(e2_model, lambda: e2_model(torch.rand(1, 1, 256, 286), torch.rand(1, 3, 256, 256), physics_256), 256, 256)
    prof_e2_512 = count_macs_model(e2_model, lambda: e2_model(torch.rand(1, 1, 512, 542), torch.rand(1, 3, 512, 512), physics_512), 512, 512)
    complexity_rows.append({
        "model": "DSLAnet-1.2_E2_final_800ep_12B",
        "family": "v2_core",
        "blocks": 12,
        "params": prof_e2_256["params"],
        "size_mb": round(prof_e2_256["size_mb"], 4),
        "gmacs_256": round(prof_e2_256["gmacs"], 4),
        "gflops_256": round(prof_e2_256["gflops"], 4),
        "gmacs_512": round(prof_e2_512["gmacs"], 4),
        "gflops_512": round(prof_e2_512["gflops"], 4),
    })

    # DSLAnet-1.1 reference models
    for vname, use_sp, use_sc, blk in [("spatcab", True, False, 4), ("speccab", False, True, 12), ("fullcab", True, True, 20)]:
        m1 = v1_mod.DSLAnet_Universal(num_blocks=blk, use_spatcab=use_sp, use_speccab=use_sc).eval()
        p256 = count_macs_model(m1, lambda: m1(torch.rand(1, 31, 256, 256), torch.rand(1, 3, 256, 256)), 256, 256)
        p512 = count_macs_model(m1, lambda: m1(torch.rand(1, 31, 512, 512), torch.rand(1, 3, 512, 512)), 512, 512)
        complexity_rows.append({
            "model": f"DSLAnet-1.1_{vname}_{blk}B",
            "family": f"v1.1_{vname}",
            "blocks": blk,
            "params": p256["params"],
            "size_mb": round(p256["size_mb"], 4),
            "gmacs_256": round(p256["gmacs"], 4),
            "gflops_256": round(p256["gflops"], 4),
            "gmacs_512": round(p512["gmacs"], 4),
            "gflops_512": round(p512["gflops"], 4),
        })

    # YamawakiNet (LWHRN)
    m_yam = yam_mod.YamawakiNet(in_channels=1, out_channels=31, num_features=512, num_blocks=9, S=2).eval()
    py256 = count_macs_model(m_yam, lambda: m_yam(torch.rand(1, 1, 256, 256)), 256, 256)
    py512 = count_macs_model(m_yam, lambda: m_yam(torch.rand(1, 1, 512, 512)), 512, 512)
    complexity_rows.append({
        "model": "YamawakiNet_LWHRN",
        "family": "single_camera",
        "blocks": 9,
        "params": py256["params"],
        "size_mb": round(py256["size_mb"], 4),
        "gmacs_256": round(py256["gmacs"], 4),
        "gflops_256": round(py256["gflops"], 4),
        "gmacs_512": round(py512["gmacs"], 4),
        "gflops_512": round(py512["gflops"], 4),
    })

    # Xie SIR-CNN (HRNet-W32)
    m_xie = SpectralImageReconstructionCNN(in_channels=1, num_bands=31, hrnet_type="w32", use_checkpoint=False).eval()
    px256 = count_macs_model(m_xie, lambda: m_xie(torch.rand(1, 1, 256, 286)), 256, 256)
    px512 = count_macs_model(m_xie, lambda: m_xie(torch.rand(1, 1, 512, 542)), 512, 512)
    complexity_rows.append({
        "model": "Xie_SIR_CNN_HRNetW32",
        "family": "dual_heavy",
        "blocks": 4,
        "params": px256["params"],
        "size_mb": round(px256["size_mb"], 4),
        "gmacs_256": round(px256["gmacs"], 4),
        "gflops_256": round(px256["gflops"], 4),
        "gmacs_512": round(px512["gmacs"], 4),
        "gflops_512": round(px512["gflops"], 4),
    })

    for row in complexity_rows:
        print(f"  {row['model']:30s} | {row['params']:9d} params ({row['size_mb']:7.4f} MB) | 256: {row['gmacs_256']:6.2f} GMACs ({row['gflops_256']:6.2f} GFLOPs) | 512: {row['gmacs_512']:7.2f} GMACs")

    # 3. Noise Robustness Ablation across all completed DSLAnet-1.2 models + E2_final_800ep + DSLAnet-1.1
    print("\n=== MEASUREMENT NOISE ABLATION (watercolors_ms, 4 quadrants 512x512) ===")
    quad_coords = [(0, 0), (0, 256), (256, 0), (256, 256)]
    quad_gts = [
        torch.from_numpy(np.ascontiguousarray(cube_full[:, sh : sh + 256, sw : sw + 256])).unsqueeze(0)
        for sh, sw in quad_coords
    ]

    snr_levels = [None, 40.0, 30.0, 20.0, 10.0]
    noisy_inputs = {}
    for snr in snr_levels:
        rng = np.random.default_rng(1234 + (0 if snr is None else int(snr)))
        q_list = []
        for gt_b in quad_gts:
            with torch.no_grad():
                c_clean = physics_256.shift_forward(gt_b)
                r_clean = physics_256.project_rgb(gt_b)
            c_in = add_awgn_snr(c_clean, snr, rng)
            r_in = add_awgn_snr(r_clean, snr, rng)
            q_list.append((c_in, r_in, gt_b))
        noisy_inputs["clean" if snr is None else f"{int(snr)}dB"] = q_list

    eval_models = []
    # E2_final_800ep
    eval_models.append(("DSLAnet-1.2", "E2_final_800ep", 12, e2_model, False))

    # All completed sweep models in DSLAnet-1.2/results
    for vname, _, _ in variants:
        for blk in [4, 8, 12, 16, 20]:
            exp = f"{vname}_{blk}blocks"
            ckpt = REPO_V2 / "results" / exp / "weights" / "best_model.pth"
            cfg_p = REPO_V2 / "results" / exp / "config.json"
            if ckpt.exists() and cfg_p.exists():
                m, _ = build_v2_from_config(cfg_p, ckpt, device)
                eval_models.append(("DSLAnet-1.2", exp, blk, m, False))
            else:
                print(f"  [SKIP] Missing weights/config for {exp}")

    # DSLAnet-1.1 reference models
    for vname, use_sp, use_sc, blk in [
        ("baseline", False, False, 12),
        ("spatcab", True, False, 4),
        ("speccab", False, True, 12),
        ("speccab", False, True, 16),
        ("fullcab", True, True, 12),
        ("fullcab", True, True, 20),
    ]:
        ckpt1 = REPO_V1 / "results" / f"{vname}_{blk}blocks" / "pesos" / "mejor_modelo.pth"
        if ckpt1.exists():
            m1 = v1_mod.DSLAnet_Universal(num_blocks=blk, use_spatcab=use_sp, use_speccab=use_sc).to(device).eval()
            m1.load_state_dict(torch.load(str(ckpt1), map_location=device, weights_only=True))
            eval_models.append(("DSLAnet-1.1", f"v1.1_{vname}_{blk}blocks", blk, m1, True))

    noise_rows = []
    for arch_ver, exp_name, blk, mod, is_v1 in eval_models:
        row = {"arch": arch_ver, "exp_name": exp_name, "blocks": blk}
        with torch.no_grad():
            for snr_key, q_list in noisy_inputs.items():
                psnrs, ssims, sams = [], [], []
                for c_in, r_in, gt_b in q_list:
                    pred = mod(physics_256.shift_back(c_in), r_in) if is_v1 else mod(c_in, r_in, physics_256)
                    met = compute_cube_metrics(pred, gt_b)
                    psnrs.append(met["psnr"])
                    ssims.append(met["ssim"])
                    sams.append(met["sam"])
                row[f"psnr_{snr_key}"] = round(float(np.mean(psnrs)), 4)
                row[f"ssim_{snr_key}"] = round(float(np.mean(ssims)), 4)
                row[f"sam_{snr_key}"] = round(float(np.mean(sams)), 4)
        noise_rows.append(row)
        print(f"  {exp_name:24s} | Clean: {row['psnr_clean']:5.2f} dB | 40dB: {row['psnr_40dB']:5.2f} | 30dB: {row['psnr_30dB']:5.2f} | 20dB: {row['psnr_20dB']:5.2f} | 10dB: {row['psnr_10dB']:5.2f}")

    noise_csv = AUX_DIR / "noise_ablation_v2.csv"
    with open(noise_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
        writer.writeheader()
        writer.writerows(noise_rows)

    # 4. Pointwise Spectral Signatures (P1-P5) & Full 512x512 Quadrant Reconstructions
    print("\n=== FULL 512x512 SIGNATURES & BAND PROFILES ON watercolors_ms ===")
    # Pick best completed sweep model in DSLAnet-1.2 on clean watercolors quadrants
    v2_sweep_rows = [r for r in noise_rows if r["arch"] == "DSLAnet-1.2" and r["exp_name"] != "E2_final_800ep"]
    best_sweep_name = max(v2_sweep_rows, key=lambda r: r["psnr_clean"])["exp_name"] if v2_sweep_rows else "E2_final_800ep"
    best_sweep_model = next(m for _, en, _, m, _ in eval_models if en == best_sweep_name)
    v1_speccab12_model = next(m for _, en, _, m, _ in eval_models if en == "v1.1_speccab_12blocks")

    def reconstruct_full_512(model, is_v1: bool = False, ttft_steps: int = 0) -> np.ndarray:
        canvas = np.zeros((31, 512, 512), dtype=np.float32)
        for q_idx, (sh, sw) in enumerate(quad_coords):
            gt_b = quad_gts[q_idx]
            with torch.no_grad():
                c_b = physics_256.shift_forward(gt_b)
                r_b = physics_256.project_rgb(gt_b)
            if ttft_steps > 0:
                t0 = time.perf_counter()
                pred_b = run_ttft_patch(model, c_b, r_b, physics_256, steps=ttft_steps, lr=1e-4, lambda_rgb=2.0, lambda_curv=0.0)
                print(f"    TTFT q{q_idx} ({ttft_steps} steps) finished in {time.perf_counter() - t0:.1f}s")
            else:
                with torch.no_grad():
                    pred_b = model(physics_256.shift_back(c_b), r_b) if is_v1 else model(c_b, r_b, physics_256)
            canvas[:, sh : sh + 256, sw : sw + 256] = torch.clamp(pred_b[0], 0.0, 1.0).cpu().numpy()
        return canvas

    cube_v1 = reconstruct_full_512(v1_speccab12_model, is_v1=True, ttft_steps=0)
    cube_e2 = reconstruct_full_512(e2_model, is_v1=False, ttft_steps=0)
    cube_best = reconstruct_full_512(best_sweep_model, is_v1=False, ttft_steps=0)
    cube_ttft = reconstruct_full_512(e2_model, is_v1=False, ttft_steps=200)

    gt_t = torch.from_numpy(cube_full).unsqueeze(0)
    m_full_v1 = compute_cube_metrics(torch.from_numpy(cube_v1).unsqueeze(0), gt_t)
    m_full_e2 = compute_cube_metrics(torch.from_numpy(cube_e2).unsqueeze(0), gt_t)
    m_full_best = compute_cube_metrics(torch.from_numpy(cube_best).unsqueeze(0), gt_t)
    m_full_ttft = compute_cube_metrics(torch.from_numpy(cube_ttft).unsqueeze(0), gt_t)

    print(f"  Full 512x512 watercolors -> v1.1 SpecCAB_12B: {m_full_v1['psnr']:.2f} dB / {m_full_v1['sam']:.2f} deg")
    print(f"  Full 512x512 watercolors -> v2.0 E2_800ep:     {m_full_e2['psnr']:.2f} dB / {m_full_e2['sam']:.2f} deg")
    print(f"  Full 512x512 watercolors -> v2.0 {best_sweep_name}: {m_full_best['psnr']:.2f} dB / {m_full_best['sam']:.2f} deg")
    print(f"  Full 512x512 watercolors -> v2.0 + TTFT-200:   {m_full_ttft['psnr']:.2f} dB / {m_full_ttft['sam']:.2f} deg")

    # Sampled pixel coordinates (x, y) matching DSLAnet-1.1 figure
    points = [
        {"id": "P1", "desc": "Neutral Dark Reference", "x": 190, "y": 482},
        {"id": "P2", "desc": "Warm Ochre Roof", "x": 179, "y": 368},
        {"id": "P3", "desc": "Olive Foliage", "x": 278, "y": 184},
        {"id": "P4", "desc": "Violet-Tinted Sky", "x": 386, "y": 77},
        {"id": "P5", "desc": "Shadowed Brown Pigment", "x": 479, "y": 329},
    ]
    point_results = []
    for pt in points:
        x, y = pt["x"], pt["y"]
        gt_s = cube_full[:, y, x]
        v1_s = cube_v1[:, y, x]
        e2_s = cube_e2[:, y, x]
        bst_s = cube_best[:, y, x]
        tt_s = cube_ttft[:, y, x]
        entry = {
            **pt,
            "gt": gt_s.tolist(),
            "v1_speccab12": v1_s.tolist(),
            "v2_e2_800ep": e2_s.tolist(),
            "v2_best_sweep": bst_s.tolist(),
            "v2_ttft200": tt_s.tolist(),
            "sam_v1_deg": round(local_sam_deg(v1_s, gt_s), 3),
            "sam_e2_deg": round(local_sam_deg(e2_s, gt_s), 3),
            "sam_best_deg": round(local_sam_deg(bst_s, gt_s), 3),
            "sam_ttft_deg": round(local_sam_deg(tt_s, gt_s), 3),
        }
        point_results.append(entry)
        print(f"  {pt['id']} ({x},{y}) SAM -> v1.1: {entry['sam_v1_deg']:.2f} deg | E2: {entry['sam_e2_deg']:.2f} deg | {best_sweep_name}: {entry['sam_best_deg']:.2f} deg | TTFT200: {entry['sam_ttft_deg']:.2f} deg")

    rgb_gt = np.einsum("rc,chw->hwc", crf_np, cube_full)
    rgb_gt = np.clip(rgb_gt / max(1e-6, float(rgb_gt.max())), 0.0, 1.0)

    np.savez_compressed(
        str(AUX_DIR / "watercolors_reconstructions.npz"),
        gt=cube_full,
        v1=cube_v1,
        e2=cube_e2,
        best_sweep=cube_best,
        ttft=cube_ttft,
        rgb_gt=rgb_gt,
    )

    out_json = {
        "parity_check": {
            "scene": "watercolors_ms",
            "eval_mode": "v1_patch",
            "sh": sh_v1,
            "sw": sw_v1,
            "psnr_measured": m_parity["psnr"],
            "psnr_official": 33.5274,
            "abs_diff_db": parity_diff,
        },
        "complexity": complexity_rows,
        "noise_ablation": noise_rows,
        "watercolors_512_full": {
            "best_sweep_name": best_sweep_name,
            "v1_speccab12": {"psnr": m_full_v1["psnr"], "ssim": m_full_v1["ssim"], "sam": m_full_v1["sam"], "band_psnr": m_full_v1["band_psnr"]},
            "v2_e2_800ep": {"psnr": m_full_e2["psnr"], "ssim": m_full_e2["ssim"], "sam": m_full_e2["sam"], "band_psnr": m_full_e2["band_psnr"]},
            "v2_best_sweep": {"psnr": m_full_best["psnr"], "ssim": m_full_best["ssim"], "sam": m_full_best["sam"], "band_psnr": m_full_best["band_psnr"]},
            "v2_ttft200": {"psnr": m_full_ttft["psnr"], "ssim": m_full_ttft["ssim"], "sam": m_full_ttft["sam"], "band_psnr": m_full_ttft["band_psnr"]},
        },
        "wavelengths_nm": WAVELENGTHS_NM,
        "spectral_points": point_results,
    }
    with open(AUX_DIR / "computed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\n[DONE] Saved {AUX_DIR / 'computed_metrics.json'} and {noise_csv}")


if __name__ == "__main__":
    main()
