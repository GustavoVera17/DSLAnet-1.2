"""
Generate Publication-Quality English Summary Figures and Per-Scene Benchmark CSV
for DSLAnet 1.2 (v2.0 Architecture) from existing verified checkpoints & JSONs.
Does NOT launch any model training.
"""

import copy
import csv
import importlib.util
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.dslanet_v2 import DSLAnetV2
from utils.dashboard import VisualDashboardGenerator
from utils.dataset_v2 import CAVE_ROOT, CASSIDualDatasetV2
from utils.metrics_v2 import WAVELENGTHS_NM, compute_cube_metrics
from utils.physics_v2 import CASSiPhysicsV2, SelfSupervisedLossV2

RESULTS_DIR = os.path.join(REPO_ROOT, "results")
BENCH_DIR = os.path.join(RESULTS_DIR, "benchmarks")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
E2_DIR = os.path.join(RESULTS_DIR, "E2_final_800ep")
V1_SIBLING_REPO = os.path.join(
    os.path.dirname(REPO_ROOT),
    "DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network",
)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_v1_universal_model(device: torch.device):
    """Optionally load sibling DSLAnet-1.1 baseline model strictly for side-by-side visual comparison."""
    v1_model_file = os.path.join(V1_SIBLING_REPO, "models", "dslanet_universal.py")
    v1_ckpt_file = os.path.join(V1_SIBLING_REPO, "results", "speccab_12blocks", "pesos", "mejor_modelo.pth")
    if not (os.path.exists(v1_model_file) and os.path.exists(v1_ckpt_file)):
        return None
    spec = importlib.util.spec_from_file_location("v1_dslanet_universal", v1_model_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m1 = mod.DSLAnet_Universal(num_blocks=12, use_spatcab=False, use_speccab=True).to(device)
    m1.load_state_dict(torch.load(v1_ckpt_file, map_location=device, weights_only=True))
    m1.eval()
    return m1


def plot_psnr_by_wavelength() -> str:
    e10 = load_json(os.path.join(BENCH_DIR, "E1.0_v1_baseline_test_12_v1_patch.json"))
    e14 = load_json(os.path.join(BENCH_DIR, "E1.4_loss_balanced_curv_test_12_v1_patch.json"))
    e2f = load_json(os.path.join(BENCH_DIR, "E2_final_800ep_test_12_v1_patch.json"))
    ttft = load_json(os.path.join(BENCH_DIR, "ttft_fortest_test12_v1_patch.json"))
    ttft200 = [s for s in ttft["summaries_all"] if s["step"] == 200][0]

    plt.figure(figsize=(10.5, 5.6), dpi=150)
    plt.plot(
        WAVELENGTHS_NM,
        e10["band_psnr"],
        "o--",
        lw=2,
        markersize=4,
        color="#6c757d",
        label=f"DSLAnet-1.1 Baseline ({e10['summary']['psnr']:.2f} dB)",
    )
    plt.plot(
        WAVELENGTHS_NM,
        e14["band_psnr"],
        "s--",
        lw=2,
        markersize=4,
        color="#d97706",
        label=f"Phase 1: Data + Loss Fix ({e14['summary']['psnr']:.2f} dB)",
    )
    plt.plot(
        WAVELENGTHS_NM,
        e2f["band_psnr"],
        "^-",
        lw=2.5,
        markersize=5,
        color="#2563eb",
        label=f"DSLAnet 2.0 Instant ({e2f['summary']['psnr']:.2f} dB)",
    )
    plt.plot(
        WAVELENGTHS_NM,
        ttft200["band_psnr"],
        "D-",
        lw=2.5,
        markersize=5,
        color="#059669",
        label=f"DSLAnet 2.0 + Closed-Loop TTFT 200 steps ({ttft200['psnr']:.2f} dB)",
    )

    plt.axvspan(400, 425, color="#dbeafe", alpha=0.40, label="Weak RGB Sensitivity Extremes (400 nm / 680-700 nm)")
    plt.axvspan(675, 700, color="#dbeafe", alpha=0.40)
    plt.title("Spectral Reconstruction PSNR by Wavelength — fortest (12 Scenes, 256x256)", fontsize=13, fontweight="bold")
    plt.xlabel("Wavelength (nm)", fontsize=11)
    plt.ylabel("PSNR (dB)", fontsize=11)
    plt.xticks(range(400, 701, 20))
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "psnr_by_wavelength.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")
    return out_path


def plot_ablation_progression() -> str:
    rows = {}
    with open(os.path.join(BENCH_DIR, "fortest_master_comparison.csv"), "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test_12" and r["eval_mode"] == "v1_patch":
                rows[r["exp_name"]] = r

    ttft = load_json(os.path.join(BENCH_DIR, "ttft_fortest_test12_v1_patch.json"))
    tmap = {s["step"]: s for s in ttft["summaries_all"]}

    stages = [
        ("v1.1\nE1.0", float(rows["E1.0_v1_baseline"]["psnr"]), float(rows["E1.0_v1_baseline"]["sam"]), float(rows["E1.0_v1_baseline"]["psnr_700"])),
        ("Data\nE1.1", float(rows["E1.1_data_stability"]["psnr"]), float(rows["E1.1_data_stability"]["sam"]), float(rows["E1.1_data_stability"]["psnr_700"])),
        ("Loss\nE1.4", float(rows["E1.4_loss_balanced_curv"]["psnr"]), float(rows["E1.4_loss_balanced_curv"]["sam"]), float(rows["E1.4_loss_balanced_curv"]["psnr_700"])),
        ("v2.0\n400ep", float(rows["E2.3_multistage_phys"]["psnr"]), float(rows["E2.3_multistage_phys"]["sam"]), float(rows["E2.3_multistage_phys"]["psnr_700"])),
        ("v2.0\n800ep", float(rows["E2_final_800ep"]["psnr"]), float(rows["E2_final_800ep"]["sam"]), float(rows["E2_final_800ep"]["psnr_700"])),
        ("TTFT\n50st", tmap[50]["psnr"], tmap[50]["sam"], tmap[50]["psnr_700"]),
        ("TTFT\n100st", tmap[100]["psnr"], tmap[100]["sam"], tmap[100]["psnr_700"]),
        ("TTFT\n200st", tmap[200]["psnr"], tmap[200]["sam"], tmap[200]["psnr_700"]),
    ]

    labels = [s[0] for s in stages]
    psnrs = [s[1] for s in stages]
    sams = [s[2] for s in stages]
    p700 = [s[3] for s in stages]
    colors = ["#6c757d", "#f59e0b", "#d97706", "#3b82f6", "#1d4ed8", "#10b981", "#059669", "#047857"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)
    x = np.arange(len(labels))

    axes[0].bar(x, psnrs, color=colors)
    axes[0].set_title("Global PSNR (Higher is Better)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(26, max(psnrs) + 2.8)
    for xi, val in zip(x, psnrs):
        axes[0].text(xi, val + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    axes[1].bar(x, sams, color=colors)
    axes[1].set_title("Spectral Angle SAM (Lower is Better)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("SAM (degrees)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, max(sams) + 2.5)
    for xi, val in zip(x, sams):
        axes[1].text(xi, val + 0.25, f"{val:.2f}°", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    axes[2].bar(x, p700, color=colors)
    axes[2].set_title("Extreme Band 700 nm (Higher is Better)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("PSNR at 700 nm (dB)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylim(20, max(p700) + 2.8)
    for xi, val in zip(x, p700):
        axes[2].text(xi, val + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[2].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Ablation & Inference Progression: DSLAnet-1.1 to DSLAnet 2.0 (fortest, 12 Scenes)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(FIG_DIR, "ablation_progression.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")
    return out_path


def run_ttft_single(base_model, base_state, cassi_real, rgb_real, physics, lr=1e-4, lambda_rgb=2.0, steps=200):
    model = base_model
    model.load_state_dict(copy.deepcopy(base_state))
    model.train()
    loss_fn = SelfSupervisedLossV2(physics, mode="v2_balanced", lambda_rgb=lambda_rgb, lambda_curv=0.0).to(cassi_real.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    with torch.no_grad():
        pred0 = model(cassi_real, rgb_real, physics)
        best_lt = float(loss_fn(pred0, cassi_real, rgb_real)[0].item())
        best_pred = pred0.detach().clone()
        best_state = copy.deepcopy(model.state_dict())

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        p, aux = model(cassi_real, rgb_real, physics, return_aux=True)
        lm = loss_fn(p, cassi_real, rgb_real)[0]
        lm_val = float(lm.item())
        lt = lm + 0.25 * (sum(loss_fn(ax, cassi_real, rgb_real)[0] for ax in aux) / len(aux))
        if not torch.isfinite(lt) or lm_val > 2.5 * best_lt:
            model.load_state_dict(copy.deepcopy(best_state))
            for pg in opt.param_groups:
                pg["lr"] *= 0.5
            sched.base_lrs = [bl * 0.5 for bl in sched.base_lrs]
            opt.state.clear()
            sched.step()
        else:
            if lm_val < best_lt:
                best_lt = lm_val
                best_pred = p.detach().clone()
                best_state = copy.deepcopy(model.state_dict())
            lt.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    with torch.no_grad():
        p_end = model(cassi_real, rgb_real, physics)
        if float(loss_fn(p_end, cassi_real, rgb_real)[0].item()) < best_lt:
            best_pred = p_end.detach().clone()
    return best_pred


def plot_visual_comparison() -> str:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = CASSIDualDatasetV2(CAVE_ROOT, split_mode="test_12", patch_size=256, eval_mode="v1_patch")
    physics = CASSiPhysicsV2(ds.get_mask(), ds.crf_np).to(device).eval()

    m1 = _load_v1_universal_model(device)

    cfg2 = load_json(os.path.join(E2_DIR, "config.json"))
    m2 = DSLAnetV2(
        num_blocks=cfg2["blocks"],
        use_spatcab=cfg2["use_spatcab"],
        use_speccab=cfg2["use_speccab"],
        use_mask_init=cfg2["use_mask_init"],
        use_physics_feedback=cfg2["use_physics_feedback"],
        use_prism_dilation=cfg2["use_prism_dilation"],
        use_bn=cfg2["use_bn"],
        use_ste_clamp=cfg2["use_ste_clamp"],
    ).to(device)
    base_state = torch.load(os.path.join(E2_DIR, "weights", "best_model.pth"), map_location=device, weights_only=True)
    m2.load_state_dict(base_state)
    m2.eval()

    target_scenes = ["balloons_ms", "fake_and_real_food_ms"]
    indices = [ds.scene_names.index(n) for n in target_scenes]
    bands_show = [(0, "400 nm"), (15, "550 nm"), (30, "700 nm")]

    n_cols = 4 if m1 is not None else 3
    fig, axs = plt.subplots(len(indices) * len(bands_show), n_cols, figsize=(3.3 * n_cols, 18), dpi=150)

    for s_row, idx in enumerate(indices):
        gt_cube, s_name = ds[idx]
        gt_b = gt_cube.unsqueeze(0).to(device)
        with torch.no_grad():
            cassi_b = physics.shift_forward(gt_b)
            rgb_b = physics.project_rgb(gt_b)
            p1 = m1(physics.shift_back(cassi_b), rgb_b) if m1 is not None else None
            m2.load_state_dict(copy.deepcopy(base_state))
            m2.eval()
            p2 = m2(cassi_b, rgb_b, physics)
        p3 = run_ttft_single(m2, base_state, cassi_b, rgb_b, physics, lr=1e-4, lambda_rgb=2.0, steps=200)

        met2 = compute_cube_metrics(p2, gt_b)
        met3 = compute_cube_metrics(p3, gt_b)

        cols = [("Ground Truth", gt_b, None)]
        if p1 is not None:
            met1 = compute_cube_metrics(p1, gt_b)
            cols.append((f"DSLAnet-1.1 ({met1['psnr']:.1f} dB / {met1['sam']:.1f}°)", p1, met1))
        cols.append((f"DSLAnet 2.0 ({met2['psnr']:.1f} dB / {met2['sam']:.1f}°)", p2, met2))
        cols.append((f"v2.0 + TTFT ({met3['psnr']:.1f} dB / {met3['sam']:.1f}°)", p3, met3))

        for b_row, (b_idx, b_lbl) in enumerate(bands_show):
            r = s_row * len(bands_show) + b_row
            for c_idx, (c_title, cube, met) in enumerate(cols):
                ax = axs[r, c_idx]
                img = torch.clamp(cube[0, b_idx], 0.0, 1.0).cpu().numpy()
                ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
                if b_row == 0:
                    ax.set_title(c_title, fontsize=9.5, fontweight="bold")
                elif met is not None:
                    ax.set_title(f"{b_lbl}: {met['band_psnr'][b_idx]:.1f} dB", fontsize=8.5)
                else:
                    ax.set_title(f"{b_lbl} (Reference)", fontsize=8.5)
                if c_idx == 0:
                    ax.set_ylabel(f"{s_name}\n{b_lbl}", fontsize=9, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])

    fig.suptitle("Visual Reconstruction Comparison (400 / 550 / 700 nm) — Unseen fortest Scenes", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = os.path.join(FIG_DIR, "visual_comparison.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")
    return out_path


def _read_e2_history():
    hist_path = os.path.join(E2_DIR, "history_10ep.csv")
    rows = []
    with open(hist_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def plot_training_curves_800ep() -> str:
    rows = _read_e2_history()
    epochs = [int(r["epoch"]) for r in rows]
    loss_t = [r["loss_t"] for r in rows]
    loss_c = [r["loss_cassi"] for r in rows]
    loss_r = [r["loss_rgb"] for r in rows]
    psnr = [r["val_psnr"] for r in rows]
    ssim = [r["val_ssim"] for r in rows]
    sam_rad = [math.radians(r["val_sam"]) for r in rows]
    b400 = [r["val_400"] for r in rows]
    b550 = [r["val_550"] for r in rows]
    b700 = [r["val_700"] for r in rows]

    best_idx = int(np.argmax(psnr))

    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=150)

    axs[0, 0].semilogy(epochs, loss_t, "k-", lw=2.0, label="Total Self-Supervised Loss")
    axs[0, 0].semilogy(epochs, loss_c, "b--", lw=1.6, label="CASSI Consistency MSE")
    axs[0, 0].semilogy(epochs, loss_r, "r:", lw=1.8, label="RGB Consistency MSE")
    axs[0, 0].set_title("Self-Supervised Loss Decomposition (Log Scale)", fontsize=11, fontweight="bold")
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Loss")
    axs[0, 0].grid(True, linestyle=":", alpha=0.6)
    axs[0, 0].legend(fontsize=9)

    axs[0, 1].plot(epochs, psnr, color="#1d4ed8", lw=2.2, label="val_4 (16 quadrants) PSNR")
    axs[0, 1].scatter([epochs[best_idx]], [psnr[best_idx]], color="#dc2626", zorder=5, s=55,
                      label=f"Best@{epochs[best_idx]}: {psnr[best_idx]:.2f} dB")
    axs[0, 1].set_title("Validation PSNR Convergence (val_4)", fontsize=11, fontweight="bold")
    axs[0, 1].set_xlabel("Epoch")
    axs[0, 1].set_ylabel("PSNR (dB)")
    axs[0, 1].grid(True, linestyle=":", alpha=0.6)
    axs[0, 1].legend(loc="lower right", fontsize=9)

    ax_s = axs[1, 0]
    ax_a = ax_s.twinx()
    l1 = ax_s.plot(epochs, ssim, color="#059669", lw=2.2, label="Val SSIM (left axis)")
    l2 = ax_a.plot(epochs, sam_rad, color="#9333ea", lw=2.0, linestyle="--", label="Val SAM rad (right axis)")
    ax_s.set_title("Structural Fidelity (SSIM) & Spectral Angle (SAM rad)", fontsize=11, fontweight="bold")
    ax_s.set_xlabel("Epoch")
    ax_s.set_ylabel("SSIM", color="#059669")
    ax_a.set_ylabel("SAM (radians)", color="#9333ea")
    ax_s.grid(True, linestyle=":", alpha=0.6)
    lines = l1 + l2
    ax_s.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=9)

    axs[1, 1].plot(epochs, b550, color="#16a34a", lw=2.0, label="Mid-Band 550 nm")
    axs[1, 1].plot(epochs, b400, color="#2563eb", lw=2.0, label="Violet Edge 400 nm")
    axs[1, 1].plot(epochs, b700, color="#dc2626", lw=2.0, label="NIR Edge 700 nm")
    axs[1, 1].set_title("Band-Specific Recovery on val_4 (400 / 550 / 700 nm)", fontsize=11, fontweight="bold")
    axs[1, 1].set_xlabel("Epoch")
    axs[1, 1].set_ylabel("Band PSNR (dB)")
    axs[1, 1].grid(True, linestyle=":", alpha=0.6)
    axs[1, 1].legend(loc="lower right", fontsize=9)

    fig.suptitle("DSLAnet 2.0 (E2_final_800ep, 0.785 MB) — 800-Epoch Self-Supervised Convergence", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(FIG_DIR, "training_curves_800ep.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")
    return out_path


def plot_sample_dashboard_preview() -> str:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_val = CASSIDualDatasetV2(CAVE_ROOT, split_mode="val_4", patch_size=256, eval_mode="quadrants")
    physics = CASSiPhysicsV2(ds_val.get_mask(), ds_val.crf_np).to(device).eval()

    cfg2 = load_json(os.path.join(E2_DIR, "config.json"))
    m2 = DSLAnetV2(
        num_blocks=cfg2["blocks"],
        use_spatcab=cfg2["use_spatcab"],
        use_speccab=cfg2["use_speccab"],
        use_mask_init=cfg2["use_mask_init"],
        use_physics_feedback=cfg2["use_physics_feedback"],
        use_prism_dilation=cfg2["use_prism_dilation"],
        use_bn=cfg2["use_bn"],
        use_ste_clamp=cfg2["use_ste_clamp"],
    ).to(device)
    m2.load_state_dict(torch.load(os.path.join(E2_DIR, "weights", "best_model.pth"), map_location=device, weights_only=True))
    m2.eval()

    gt_cube, scene_label = ds_val[0]
    gt_b = gt_cube.unsqueeze(0).to(device)
    with torch.no_grad():
        cassi_b = physics.shift_forward(gt_b)
        rgb_b = physics.project_rgb(gt_b)
        pred_b = m2(cassi_b, rgb_b, physics)

    rows = _read_e2_history()
    history = {
        "epoch": [int(r["epoch"]) for r in rows],
        "train_loss": [r["loss_t"] for r in rows],
        "val_psnr": [r["val_psnr"] for r in rows],
        "val_ssim": [r["val_ssim"] for r in rows],
        "val_sam": [math.radians(r["val_sam"]) for r in rows],
    }

    gen = VisualDashboardGenerator(
        output_dir=FIG_DIR,
        title_prefix="DSLAnet 1.2 (v2.0 | 0.785 MB) Dashboard Preview",
    )
    out_path = os.path.join(FIG_DIR, "sample_dashboard_preview.png")
    gen.generate(
        epoch=800,
        cassi_meas=cassi_b,
        gt_cube=gt_b,
        pred_cube=pred_b,
        history=history,
        scene_name=scene_label,
        band_idx=15,
        save_path=out_path,
    )
    print(f"Saved {out_path}")
    return out_path


def export_per_scene_csv() -> str:
    e1 = load_json(os.path.join(BENCH_DIR, "E1.0_v1_baseline_test_12_v1_patch.json"))["per_scene"]
    e2 = load_json(os.path.join(BENCH_DIR, "E2_final_800ep_test_12_v1_patch.json"))["per_scene"]
    ttft_json = load_json(os.path.join(BENCH_DIR, "ttft_fortest_test12_v1_patch.json"))
    t200 = {r["label"]: r for r in ttft_json["records"] if r["step"] == 200}

    scenes = sorted(e2.keys())
    out_csv = os.path.join(BENCH_DIR, "fortest_per_scene_12.csv")
    fields = [
        "scene",
        "seen_in_forval",
        "v1_psnr", "v1_ssim", "v1_sam_deg", "v1_psnr_700",
        "v2_psnr", "v2_ssim", "v2_sam_deg", "v2_psnr_700",
        "ttft200_psnr", "ttft200_ssim", "ttft200_sam_deg", "ttft200_sam_rad", "ttft200_psnr_700",
        "delta_v2_vs_v1_psnr",
        "delta_ttft_vs_v1_psnr",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for sc in scenes:
            s1, s2, st = e1[sc], e2[sc], t200[sc]
            w.writerow({
                "scene": sc,
                "seen_in_forval": "Yes" if sc == "watercolors_ms" else "No",
                "v1_psnr": f"{s1['psnr']:.4f}",
                "v1_ssim": f"{s1['ssim']:.4f}",
                "v1_sam_deg": f"{s1['sam']:.4f}",
                "v1_psnr_700": f"{s1['psnr_700']:.4f}",
                "v2_psnr": f"{s2['psnr']:.4f}",
                "v2_ssim": f"{s2['ssim']:.4f}",
                "v2_sam_deg": f"{s2['sam']:.4f}",
                "v2_psnr_700": f"{s2['psnr_700']:.4f}",
                "ttft200_psnr": f"{st['psnr']:.4f}",
                "ttft200_ssim": f"{st['ssim']:.4f}",
                "ttft200_sam_deg": f"{st['sam']:.4f}",
                "ttft200_sam_rad": f"{math.radians(st['sam']):.4f}",
                "ttft200_psnr_700": f"{st['psnr_700']:.4f}",
                "delta_v2_vs_v1_psnr": f"{(s2['psnr'] - s1['psnr']):+.4f}",
                "delta_ttft_vs_v1_psnr": f"{(st['psnr'] - s1['psnr']):+.4f}",
            })
    print(f"Saved {out_csv}")
    return out_csv


def plot_sweep_20_scaling() -> str:
    """Plot the completed 20-model ablation sweep (4 variants x 5 depths) on sealed fortest (test_12)."""
    sweep_csv = os.path.join(BENCH_DIR, "sweep_20models_fortest.csv")
    if not os.path.exists(sweep_csv):
        return ""
    rows = {}
    with open(sweep_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test_12" and r["eval_mode"] == "v1_patch":
                rows[r["exp_name"]] = r

    e1_ref = load_json(os.path.join(BENCH_DIR, "E1.0_v1_baseline_test_12_v1_patch.json"))["summary"]
    depths = [4, 8, 12, 16, 20]
    variants = [
        ("baseline", "Baseline (v2 trunk)", "#64748b", "o-"),
        ("spatcab", "SpatCAB Residual", "#d97706", "s--"),
        ("speccab", "SpecCABFast Residual", "#2563eb", "^-"),
        ("fullcab", "FullCAB (Spat + Spec)", "#059669", "D-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    for vkey, label, color, fmt in variants:
        psnrs = [float(rows[f"{vkey}_{b}blocks"]["psnr"]) for b in depths]
        sams = [float(rows[f"{vkey}_{b}blocks"]["sam"]) for b in depths]
        p700 = [float(rows[f"{vkey}_{b}blocks"]["psnr_700"]) for b in depths]
        axes[0].plot(depths, psnrs, fmt, lw=2.2, markersize=6, color=color, label=label)
        axes[1].plot(depths, sams, fmt, lw=2.2, markersize=6, color=color, label=label)
        axes[2].plot(depths, p700, fmt, lw=2.2, markersize=6, color=color, label=label)

    axes[0].axhline(e1_ref["psnr"], color="#dc2626", ls=":", lw=1.6, label=f"v1.1 12b Ref ({e1_ref['psnr']:.2f} dB)")
    axes[1].axhline(e1_ref["sam"], color="#dc2626", ls=":", lw=1.6, label=f"v1.1 12b Ref ({e1_ref['sam']:.2f}°)")
    axes[2].axhline(e1_ref["psnr_700"], color="#dc2626", ls=":", lw=1.6, label=f"v1.1 12b Ref ({e1_ref['psnr_700']:.2f} dB)")

    titles = [
        ("Global PSNR vs. Depth (Higher is Better)", "PSNR (dB)"),
        ("Spectral Angle SAM vs. Depth (Lower is Better)", "SAM (degrees)"),
        ("Extreme 700 nm Band vs. Depth (Higher is Better)", "PSNR at 700 nm (dB)"),
    ]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of ABAC Blocks", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xticks(depths)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "DSLAnet 1.2 Full 20-Model Depth & CAB Scaling Sweep — Sealed fortest (12 Scenes, 256x256, 400 Epochs Each)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(FIG_DIR, "sweep_20models_scaling.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_psnr_by_wavelength()
    plot_ablation_progression()
    plot_visual_comparison()
    plot_training_curves_800ep()
    plot_sample_dashboard_preview()
    plot_sweep_20_scaling()
    export_per_scene_csv()
