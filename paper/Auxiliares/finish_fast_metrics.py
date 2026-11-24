"""Fast completion of complexity profiling, forward watercolors_ms benchmarks, and single-patch TTFT signatures."""

from __future__ import annotations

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
    mat = sio.loadmat(str(WATERCOLORS_MAT))
    raw = mat["cube"]
    cube = raw.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.clip(cube, 0.0, 1.0)


def count_macs_model(model: nn.Module, forward_fn) -> dict:
    total_macs = 0
    handles = []

    def conv2d_hook(mod: nn.Conv2d, inp, out):
        nonlocal total_macs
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


def profile_with_meta_or_cpu(build_fn, run_fn_factory, h: int, w: int) -> dict:
    """Try zero-compute meta device first; fallback cleanly to CPU if an op lacks meta kernel."""
    try:
        with torch.device("meta"):
            m_meta = build_fn()
        return count_macs_model(m_meta, lambda: run_fn_factory(m_meta, torch.device("meta"), h, w))
    except Exception:
        m_cpu = build_fn()
        return count_macs_model(m_cpu, lambda: run_fn_factory(m_cpu, torch.device("cpu"), h, w))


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


def local_sam_deg(pred_vec: np.ndarray, gt_vec: np.ndarray) -> float:
    dot = float(np.dot(pred_vec, gt_vec))
    denom = float(np.linalg.norm(pred_vec) * np.linalg.norm(gt_vec) + 1e-8)
    cos_v = np.clip(dot / denom, -1.0 + 1e-8, 1.0 - 1e-8)
    return float(np.degrees(np.arccos(cos_v)))


def select_diverse_points(cube_chw: np.ndarray, k: int = 5, margin: int = 20, min_dist: int = 40) -> list[dict]:
    """Select k spectrally distinct interior pixels in a [31, H, W] patch."""
    _, h, w = cube_chw.shape
    step = 6
    candidates = []
    for y in range(margin, h - margin, step):
        for x in range(margin, w - margin, step):
            spec = cube_chw[:, y, x]
            norm = float(np.linalg.norm(spec))
            if norm > 0.35:
                candidates.append((y, x, spec / norm, float(spec.mean())))
    # Start with pixel having highest spectral std (chromaticity)
    stds = [float(np.std(cube_chw[:, c[0], c[1]])) for c in candidates]
    chosen = [candidates[int(np.argmax(stds))]]
    while len(chosen) < k:
        best_score = -1.0
        best_cand = None
        for cand in candidates:
            cy, cx, cu, _ = cand
            if any(math.hypot(cy - sy, cx - sx) < min_dist for sy, sx, _, _ in chosen):
                continue
            min_ang = min(float(np.arccos(np.clip(np.dot(cu, su), -1.0, 1.0))) for _, _, su, _ in chosen)
            if min_ang > best_score:
                best_score = min_ang
                best_cand = cand
        if best_cand is None:
            break
        chosen.append(best_cand)
    return [{"id": f"P{i+1}", "y_patch": int(c[0]), "x_patch": int(c[1])} for i, c in enumerate(chosen)]


def run_fast_ttft_single_patch(
    base_model: DSLAnetV2,
    cassi_real: torch.Tensor,
    rgb_real: torch.Tensor,
    physics: CASSiPhysicsV2,
    max_steps: int = 30,
    lr: float = 1.5e-4,
) -> tuple[torch.Tensor, int, float]:
    """Adaptive-budget zero-GT TTFT on 1 patch without per-step state_dict deepcopy."""
    state_init = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    model = DSLAnetV2(
        num_blocks=len(base_model.blocks),
        use_spatcab=base_model.blocks[0].use_spatcab,
        use_speccab=base_model.blocks[0].use_speccab,
        use_mask_init=base_model.use_mask_init,
        use_physics_feedback=base_model.use_physics_feedback,
        use_prism_dilation=True,
        use_bn=False,
        use_ste_clamp=base_model.use_ste_clamp,
        use_checkpoint=False,
        use_cab_residual=base_model.use_cab_residual,
        stage_mode=base_model.stage_mode,
    )
    model.load_state_dict(state_init)
    model.train()

    loss_fn = SelfSupervisedLossV2(physics=physics, mode="v2_balanced", lambda_rgb=2.0, lambda_curv=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    with torch.no_grad():
        pred0 = model(cassi_real, rgb_real, physics)
        lt0, _, _, _ = loss_fn(pred0, cassi_real, rgb_real)
    best_lt = float(lt0.item())
    best_pred = pred0.detach().clone()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Probe 5 steps to cap CPU runtime strictly under ~140s
    t_start = time.perf_counter()
    target_steps = max_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=target_steps, eta_min=lr * 0.1)

    step = 0
    while step < target_steps:
        step += 1
        optimizer.zero_grad(set_to_none=True)
        pred_s = model(cassi_real, rgb_real, physics, return_aux=False)
        loss_main, _, _, _ = loss_fn(pred_s, cassi_real, rgb_real)
        lt_main_val = float(loss_main.item())
        loss_total = loss_main

        if not torch.isfinite(loss_total) or lt_main_val > 2.5 * best_lt:
            model.load_state_dict(best_state)
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.5
            scheduler.base_lrs = [bl * 0.5 for bl in scheduler.base_lrs]
            optimizer.state.clear()
            scheduler.step()
            continue

        if lt_main_val < best_lt:
            best_lt = lt_main_val
            best_pred = pred_s.detach().clone()
            if step % 10 == 0 or step == target_steps:
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 5:
            per_step = (time.perf_counter() - t_start) / 5.0
            print(f"    [TTFT probe] {per_step:.3f} s/step", flush=True)
            if per_step * 50 <= 135.0:
                target_steps = 50
            elif per_step * 30 <= 145.0:
                target_steps = 30
            else:
                target_steps = 20
            print(f"    [TTFT budget] adjusted target_steps={target_steps}", flush=True)
            scheduler.T_max = target_steps

    elapsed = time.perf_counter() - t_start
    print(f"    [TTFT done] {target_steps} steps in {elapsed:.1f}s", flush=True)
    return best_pred, target_steps, elapsed


def main():
    t0_all = time.perf_counter()
    device = torch.device("cpu")
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    cube_full = load_watercolors_cube()
    crf_np = get_cave_crf()
    mask_256 = get_standard_mask(256, seed=42)
    physics_256 = CASSiPhysicsV2(mask_256, crf_np).to(device).eval()

    # 1. Parity Check
    e2_cfg_path = REPO_V2 / "results" / "E2_final_800ep" / "config.json"
    e2_ckpt_path = REPO_V2 / "results" / "E2_final_800ep" / "weights" / "best_model.pth"
    e2_model, _ = build_v2_from_config(e2_cfg_path, e2_ckpt_path, device)

    rng_v1 = np.random.RandomState(11)
    sh_v1 = int(rng_v1.randint(0, 256))
    sw_v1 = int(rng_v1.randint(0, 256))
    patch_v1_np = np.ascontiguousarray(cube_full[:, sh_v1 : sh_v1 + 256, sw_v1 : sw_v1 + 256])
    patch_v1 = torch.from_numpy(patch_v1_np).unsqueeze(0)
    with torch.no_grad():
        c_v1 = physics_256.shift_forward(patch_v1)
        r_v1 = physics_256.project_rgb(patch_v1)
        p_v1 = e2_model(c_v1, r_v1, physics_256)
    m_parity = compute_cube_metrics(p_v1, patch_v1)
    parity_diff = abs(m_parity["psnr"] - 33.5274)
    print(f"[1/4 PARITY] watercolors_ms v1_patch: {m_parity['psnr']:.4f} dB (diff={parity_diff:.4f})", flush=True)

    # 2. Exact Complexity Profiling (256x256 & 512x512 via meta/CPU)
    print("[2/4 COMPLEXITY] Profiling all architectures...", flush=True)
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
    physics_512_cpu = CASSiPhysicsV2(mask_512, crf_np).to(device).eval()

    def run_v2(m, dev, h, w):
        phys = physics_256 if h == 256 else physics_512_cpu
        if dev.type == "meta":
            phys = copy.deepcopy(phys).to("meta")
        return m(torch.empty(1, 1, h, w + 30, device=dev), torch.empty(1, 3, h, w, device=dev), phys)

    complexity_rows = []
    variants = [("baseline", False, False), ("spatcab", True, False), ("speccab", False, True), ("fullcab", True, True)]
    for vname, use_sp, use_sc in variants:
        for blk in [4, 8, 12, 16, 20]:
            def _make(blk=blk, use_sp=use_sp, use_sc=use_sc):
                return DSLAnetV2(
                    num_blocks=blk, use_spatcab=use_sp, use_speccab=use_sc,
                    use_mask_init=True, use_physics_feedback=True, use_prism_dilation=True,
                    use_bn=False, use_ste_clamp=True, use_checkpoint=False,
                    use_cab_residual=True, stage_mode="per_4",
                )
            p256 = profile_with_meta_or_cpu(_make, run_v2, 256, 256)
            p512 = profile_with_meta_or_cpu(_make, run_v2, 512, 512)
            complexity_rows.append({
                "model": f"DSLAnet-1.2_{vname}_{blk}B", "family": vname, "blocks": blk,
                "params": p256["params"], "size_mb": round(p256["size_mb"], 4),
                "gmacs_256": round(p256["gmacs"], 4), "gflops_256": round(p256["gflops"], 4),
                "gmacs_512": round(p512["gmacs"], 4), "gflops_512": round(p512["gflops"], 4),
            })

    # E2_final_800ep
    pe2_256 = count_macs_model(e2_model, lambda: e2_model(torch.empty(1, 1, 256, 286), torch.empty(1, 3, 256, 256), physics_256))
    pe2_512 = count_macs_model(e2_model, lambda: e2_model(torch.empty(1, 1, 512, 542), torch.empty(1, 3, 512, 512), physics_512_cpu))
    complexity_rows.append({
        "model": "DSLAnet-1.2_E2_final_800ep_12B", "family": "v2_core", "blocks": 12,
        "params": pe2_256["params"], "size_mb": round(pe2_256["size_mb"], 4),
        "gmacs_256": round(pe2_256["gmacs"], 4), "gflops_256": round(pe2_256["gflops"], 4),
        "gmacs_512": round(pe2_512["gmacs"], 4), "gflops_512": round(pe2_512["gflops"], 4),
    })

    # DSLAnet-1.1
    for vname, use_sp, use_sc, blk in [("spatcab", True, False, 4), ("speccab", False, True, 12), ("fullcab", True, True, 20)]:
        def _make1(blk=blk, use_sp=use_sp, use_sc=use_sc):
            return v1_mod.DSLAnet_Universal(num_blocks=blk, use_spatcab=use_sp, use_speccab=use_sc)
        run1 = lambda m, dev, h, w: m(torch.empty(1, 31, h, w, device=dev), torch.empty(1, 3, h, w, device=dev))
        p256 = profile_with_meta_or_cpu(_make1, run1, 256, 256)
        p512 = profile_with_meta_or_cpu(_make1, run1, 512, 512)
        complexity_rows.append({
            "model": f"DSLAnet-1.1_{vname}_{blk}B", "family": f"v1.1_{vname}", "blocks": blk,
            "params": p256["params"], "size_mb": round(p256["size_mb"], 4),
            "gmacs_256": round(p256["gmacs"], 4), "gflops_256": round(p256["gflops"], 4),
            "gmacs_512": round(p512["gmacs"], 4), "gflops_512": round(p512["gflops"], 4),
        })

    # YamawakiNet & Xie SIR-CNN on meta device
    py256 = profile_with_meta_or_cpu(
        lambda: yam_mod.YamawakiNet(in_channels=1, out_channels=31, num_features=512, num_blocks=9, S=2),
        lambda m, dev, h, w: m(torch.empty(1, 1, h, w, device=dev)), 256, 256
    )
    py512 = profile_with_meta_or_cpu(
        lambda: yam_mod.YamawakiNet(in_channels=1, out_channels=31, num_features=512, num_blocks=9, S=2),
        lambda m, dev, h, w: m(torch.empty(1, 1, h, w, device=dev)), 512, 512
    )
    complexity_rows.append({
        "model": "YamawakiNet_LWHRN", "family": "single_camera", "blocks": 9,
        "params": py256["params"], "size_mb": round(py256["size_mb"], 4),
        "gmacs_256": round(py256["gmacs"], 4), "gflops_256": round(py256["gflops"], 4),
        "gmacs_512": round(py512["gmacs"], 4), "gflops_512": round(py512["gflops"], 4),
    })

    px256 = profile_with_meta_or_cpu(
        lambda: SpectralImageReconstructionCNN(in_channels=1, num_bands=31, hrnet_type="w32", use_checkpoint=False),
        lambda m, dev, h, w: m(torch.empty(1, 1, h, w + 30, device=dev)), 256, 256
    )
    px512 = profile_with_meta_or_cpu(
        lambda: SpectralImageReconstructionCNN(in_channels=1, num_bands=31, hrnet_type="w32", use_checkpoint=False),
        lambda m, dev, h, w: m(torch.empty(1, 1, h, w + 30, device=dev)), 512, 512
    )
    complexity_rows.append({
        "model": "Xie_SIR_CNN_HRNetW32", "family": "dual_heavy", "blocks": 4,
        "params": px256["params"], "size_mb": round(px256["size_mb"], 4),
        "gmacs_256": round(px256["gmacs"], 4), "gflops_256": round(px256["gflops"], 4),
        "gmacs_512": round(px512["gmacs"], 4), "gflops_512": round(px512["gflops"], 4),
    })

    for r in complexity_rows:
        if r["blocks"] in (4, 12, 20) or r["family"] in ("v2_core", "single_camera", "dual_heavy") or r["family"].startswith("v1.1"):
            print(f"  {r['model']:30s} | {r['params']:9d} ({r['size_mb']:7.4f} MB) | 256: {r['gmacs_256']:7.3f} GMACs | 512: {r['gmacs_512']:7.3f} GMACs", flush=True)

    # 3. Forward watercolors_ms reconstructions + single-patch TTFT
    print("[3/4 RECONSTRUCT & TTFT] Running forward passes and single-patch TTFT...", flush=True)
    v1_speccab12 = v1_mod.DSLAnet_Universal(num_blocks=12, use_spatcab=False, use_speccab=True).to(device).eval()
    v1_speccab12.load_state_dict(torch.load(str(REPO_V1 / "results" / "speccab_12blocks" / "pesos" / "mejor_modelo.pth"), map_location=device, weights_only=True))

    b20_model, _ = build_v2_from_config(
        REPO_V2 / "results" / "baseline_20blocks" / "config.json",
        REPO_V2 / "results" / "baseline_20blocks" / "weights" / "best_model.pth",
        device,
    )
    f20_model, _ = build_v2_from_config(
        REPO_V2 / "results" / "fullcab_20blocks" / "config.json",
        REPO_V2 / "results" / "fullcab_20blocks" / "weights" / "best_model.pth",
        device,
    )
    sc12_model, _ = build_v2_from_config(
        REPO_V2 / "results" / "speccab_12blocks" / "config.json",
        REPO_V2 / "results" / "speccab_12blocks" / "weights" / "best_model.pth",
        device,
    )

    quad_coords = [(0, 0), (0, 256), (256, 0), (256, 256)]
    def forward_512(mod, is_v1=False):
        canvas = np.zeros((31, 512, 512), dtype=np.float32)
        with torch.no_grad():
            for sh, sw in quad_coords:
                gt_b = torch.from_numpy(np.ascontiguousarray(cube_full[:, sh : sh + 256, sw : sw + 256])).unsqueeze(0)
                c_b = physics_256.shift_forward(gt_b)
                r_b = physics_256.project_rgb(gt_b)
                pred_b = mod(physics_256.shift_back(c_b), r_b) if is_v1 else mod(c_b, r_b, physics_256)
                canvas[:, sh : sh + 256, sw : sw + 256] = torch.clamp(pred_b[0], 0.0, 1.0).cpu().numpy()
        return canvas

    cube512_v1 = forward_512(v1_speccab12, is_v1=True)
    cube512_e2 = forward_512(e2_model)
    cube512_b20 = forward_512(b20_model)
    cube512_f20 = forward_512(f20_model)
    cube512_sc12 = forward_512(sc12_model)

    gt512_t = torch.from_numpy(cube_full).unsqueeze(0)
    full512_summary = {}
    for key, arr in [("v1_speccab12", cube512_v1), ("v2_e2_800ep", cube512_e2), ("v2_baseline_20B", cube512_b20), ("v2_fullcab_20B", cube512_f20), ("v2_speccab_12B", cube512_sc12)]:
        met = compute_cube_metrics(torch.from_numpy(arr).unsqueeze(0), gt512_t)
        full512_summary[key] = met
        print(f"  512x512 {key:16s}: PSNR={met['psnr']:.2f} dB | SSIM={met['ssim']:.4f} | SAM={met['sam']:.2f} deg", flush=True)

    # Single-patch forward + fast TTFT on v1_patch
    with torch.no_grad():
        p_v1_v1 = torch.clamp(v1_speccab12(physics_256.shift_back(c_v1), r_v1), 0.0, 1.0)
        p_v1_e2 = torch.clamp(e2_model(c_v1, r_v1, physics_256), 0.0, 1.0)
        p_v1_b20 = torch.clamp(b20_model(c_v1, r_v1, physics_256), 0.0, 1.0)
    p_v1_ttft, ttft_steps_used, ttft_elapsed = run_fast_ttft_single_patch(e2_model, c_v1, r_v1, physics_256, max_steps=30, lr=1.5e-4)

    patch_summary = {}
    for key, t_arr in [("v1_speccab12", p_v1_v1), ("v2_e2_800ep", p_v1_e2), ("v2_baseline_20B", p_v1_b20), ("v2_ttft", p_v1_ttft)]:
        met = compute_cube_metrics(t_arr, patch_v1)
        patch_summary[key] = met
        print(f"  v1_patch {key:16s}: PSNR={met['psnr']:.2f} dB | SSIM={met['ssim']:.4f} | SAM={met['sam']:.2f} deg", flush=True)

    # Select 5 spectrally distinct points inside v1_patch
    pts = select_diverse_points(patch_v1_np, k=5, margin=18, min_dist=38)
    arr_v1_p = p_v1_v1[0].cpu().numpy()
    arr_e2_p = p_v1_e2[0].cpu().numpy()
    arr_b20_p = p_v1_b20[0].cpu().numpy()
    arr_tt_p = p_v1_ttft[0].cpu().numpy()

    point_results = []
    for pt in pts:
        yp, xp = pt["y_patch"], pt["x_patch"]
        gt_s = patch_v1_np[:, yp, xp]
        v1_s = arr_v1_p[:, yp, xp]
        e2_s = arr_e2_p[:, yp, xp]
        b20_s = arr_b20_p[:, yp, xp]
        tt_s = arr_tt_p[:, yp, xp]
        item = {
            "id": pt["id"],
            "x_patch": xp,
            "y_patch": yp,
            "x_full": int(sw_v1 + xp),
            "y_full": int(sh_v1 + yp),
            "gt": gt_s.tolist(),
            "v1_speccab12": v1_s.tolist(),
            "v2_e2_800ep": e2_s.tolist(),
            "v2_baseline_20B": b20_s.tolist(),
            "v2_ttft": tt_s.tolist(),
            "sam_v1_deg": round(local_sam_deg(v1_s, gt_s), 3),
            "sam_e2_deg": round(local_sam_deg(e2_s, gt_s), 3),
            "sam_b20_deg": round(local_sam_deg(b20_s, gt_s), 3),
            "sam_ttft_deg": round(local_sam_deg(tt_s, gt_s), 3),
        }
        point_results.append(item)
        print(f"  {pt['id']} patch({xp},{yp}) / full({item['x_full']},{item['y_full']}) SAM -> v1.1: {item['sam_v1_deg']:.2f} | E2: {item['sam_e2_deg']:.2f} | B20: {item['sam_b20_deg']:.2f} | TTFT({ttft_steps_used}): {item['sam_ttft_deg']:.2f} deg", flush=True)

    # 4. Read existing noise_ablation_v2.csv and write consolidated outputs
    print("[4/4 SAVE] Consolidating noise_ablation_v2.csv & computed_metrics.json...", flush=True)
    with open(AUX_DIR / "noise_ablation_v2.csv", "r", encoding="utf-8") as f:
        noise_rows = list(csv.DictReader(f))

    rgb_patch = np.einsum("rc,chw->hwc", crf_np, patch_v1_np)
    rgb_patch = np.clip(rgb_patch / max(1e-6, float(rgb_patch.max())), 0.0, 1.0)
    rgb_full = np.einsum("rc,chw->hwc", crf_np, cube_full)
    rgb_full = np.clip(rgb_full / max(1e-6, float(rgb_full.max())), 0.0, 1.0)

    np.savez_compressed(
        str(AUX_DIR / "watercolors_reconstructions.npz"),
        patch_gt=patch_v1_np,
        patch_v1=arr_v1_p,
        patch_e2=arr_e2_p,
        patch_b20=arr_b20_p,
        patch_ttft=arr_tt_p,
        rgb_patch=rgb_patch,
        full_gt=cube_full,
        full_v1=cube512_v1,
        full_e2=cube512_e2,
        full_b20=cube512_b20,
        rgb_full=rgb_full,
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
        "watercolors_512_full": full512_summary,
        "watercolors_v1_patch": {
            "ttft_steps": ttft_steps_used,
            "ttft_cpu_elapsed_s": round(ttft_elapsed, 2),
            "metrics": patch_summary,
        },
        "wavelengths_nm": WAVELENGTHS_NM,
        "spectral_points": point_results,
    }
    with open(AUX_DIR / "computed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    print(f"[ALL DONE in {time.perf_counter() - t0_all:.1f}s] Saved computed_metrics.json", flush=True)


if __name__ == "__main__":
    main()
