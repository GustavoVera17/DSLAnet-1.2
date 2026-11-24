"""Generate 7 publication-grade IEEE figures (300 DPI) in DSLAnet-1.2/paper/figuras/."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import numpy as np

AUX_DIR = Path(__file__).resolve().parent
PAPER_DIR = AUX_DIR.parent
FIG_DIR = PAPER_DIR / "figuras"
REPO_V2 = PAPER_DIR.parent
BENCH_DIR = REPO_V2 / "results" / "benchmarks"

if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))
from utils.physics_v2 import get_cave_crf

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})


def load_data():
    with open(AUX_DIR / "computed_metrics.json", "r", encoding="utf-8") as f:
        cm = json.load(f)
    with open(BENCH_DIR / "sweep_20models_fortest.csv", "r", encoding="utf-8") as f:
        sweep_rows = list(csv.DictReader(f))
    with open(REPO_V2 / "results" / "master_ablation_log.csv", "r", encoding="utf-8") as f:
        train_log = list(csv.DictReader(f))
    with open(BENCH_DIR / "fortest_master_comparison.csv", "r", encoding="utf-8") as f:
        master_cmp = list(csv.DictReader(f))
    with open(BENCH_DIR / "ttft_fortest_test12_v1_patch.json", "r", encoding="utf-8") as f:
        ttft_json = json.load(f)
    with open(BENCH_DIR / "E1.0_v1_baseline_test_12_v1_patch.json", "r", encoding="utf-8") as f:
        e10_json = json.load(f)
    with open(BENCH_DIR / "E1.4_loss_balanced_curv_test_12_v1_patch.json", "r", encoding="utf-8") as f:
        e14_json = json.load(f)
    with open(BENCH_DIR / "E2_final_800ep_test_12_v1_patch.json", "r", encoding="utf-8") as f:
        e2_json = json.load(f)
    with open(BENCH_DIR / "baseline_20blocks_test_12_v1_patch.json", "r", encoding="utf-8") as f:
        b20_json = json.load(f)
    npz = np.load(str(AUX_DIR / "watercolors_reconstructions.npz"))
    return {
        "cm": cm, "sweep": sweep_rows, "train_log": train_log,
        "master_cmp": master_cmp, "ttft": ttft_json,
        "e10": e10_json, "e14": e14_json, "e2": e2_json, "b20": b20_json,
        "npz": npz,
    }


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 4.1))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f8fafc", ec="#334155", lw=1.25, tc="#0f172a", fs=7.8, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color="#334155", ls="-", lw=1.3, rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                    connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))

    # Stage containers with ample breathing room
    box(0.7, 1.8, 21.6, 39.2, "", fc="#f1f5f9", ec="#94a3b8", lw=1.0)
    ax.text(11.5, 39.2, "1. Dual-Camera Acquisition", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1e293b")

    box(23.8, 1.8, 21.8, 39.2, "", fc="#eff6ff", ec="#60a5fa", lw=1.0)
    ax.text(34.7, 39.2, "2. Mask-Aware Demix Stem", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1d4ed8")

    box(47.1, 1.8, 34.4, 39.2, "", fc="#f0fdf4", ec="#4ade80", lw=1.0)
    ax.text(64.3, 39.2, "3. Multi-Stage Physics-Feedback Trunk", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#15803d")

    box(83.0, 1.8, 20.3, 39.2, "", fc="#fefce8", ec="#facc15", lw=1.0)
    ax.text(93.15, 39.2, "4. Physics Loss & TTFT", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#a16207")

    # 1. Optical acquisition
    box(1.6, 17.5, 5.8, 7.6, "Scene\nCube\n$\\mathcal{X}$", fc="#ffffff", ec="#475569", fs=8.0, bold=True)
    box(9.6, 26.0, 11.6, 8.6, "SD-CASSI Branch\nMask $M$ + Prism\n$Y_{\\mathrm{CASSI}}$ [1, H, W+30]", fc="#dbeafe", ec="#2563eb", fs=7.2)
    box(9.4, 7.2, 12.0, 8.6, "RGB Camera Branch\n50:50 Splitter + CRF $\\mathbf{R}$\n$Y_{\\mathrm{RGB}}$ [3, H, W]", fc="#fee2e2", ec="#dc2626", fs=6.9)
    arrow(7.6, 23.0, 9.5, 29.8, color="#2563eb")
    arrow(7.6, 19.5, 9.5, 11.5, color="#dc2626")

    # 2. Stem
    box(25.1, 25.0, 19.2, 10.2, "Dispersion Adjoint & Scale:\n$[\\mathcal{S}^{\\top}(Y_{\\mathrm{CASSI}})/\\bar{\\phi}_{\\mathrm{int}}\\;\\|\\;M]$\n3x3 + Horiz. 1x31 DW Demix\n$\\rightarrow F_{\\mathrm{hsi}}^{(0)}$ (31 ch)", fc="#ffffff", ec="#2563eb", fs=7.2)
    box(25.1, 7.2, 19.2, 8.6, "Shallow Spatial Stem:\nReflect-Pad 3x3 Conv\n$\\rightarrow F_{\\mathrm{rgb}}^{(0)}$ (16 ch)", fc="#ffffff", ec="#dc2626", fs=7.4)
    arrow(21.4, 30.2, 24.9, 30.2, color="#2563eb")
    arrow(21.4, 11.5, 24.9, 11.5, color="#dc2626")

    # 3. Trunk
    box(48.6, 24.0, 22.8, 11.5, "HSI Spectral Stream (31 ch)\nPrism-Dilated DW 3x3 ($d \\in \\{1, 2, 4, 8\\}$)\nFiLM $(1+\\tanh\\gamma)\\odot H + \\beta$\n1x1 + SE + Opt. SpecCABFast (18 p)\nLayerScale $\\alpha_{\\mathrm{HSI}}$ + Identity Skip", fc="#ffffff", ec="#16a34a", fs=7.1)
    box(48.6, 7.8, 22.8, 10.5, "RGB Spatial Stream (16 ch)\nConcat $[F_{\\mathrm{rgb}}, A_{\\mathrm{rgb}}]$ + 3x3 GELU\nOpt. Res. SpatCAB (3/5/7 MixConv)\n$\\rightarrow \\gamma, \\beta$ Bridge to HSI\nLayerScale $\\alpha_{\\mathrm{RGB}}$ + Identity Skip", fc="#ffffff", ec="#ea580c", fs=7.1)
    box(73.4, 12.2, 6.7, 17.5, "Stage Cut\n(per 4 blk)\n\nGAP\n$r_{\\mathrm{CASSI}}$\n$r_{\\mathrm{RGB}}$\n+\nAux Head", fc="#dcfce7", ec="#15803d", fs=7.1, bold=True)

    arrow(44.5, 30.0, 48.4, 30.0, color="#16a34a")
    arrow(44.5, 11.8, 48.4, 11.8, color="#ea580c")
    arrow(60.0, 18.6, 60.0, 23.8, color="#ea580c", lw=1.4)
    ax.text(63.8, 21.1, "FiLM ($\\gamma, \\beta$)", fontsize=7.3, color="#c2410c", fontweight="bold")
    arrow(71.6, 29.0, 73.2, 24.5, color="#15803d")
    arrow(71.6, 13.0, 73.2, 15.5, color="#ea580c")
    arrow(76.7, 12.0, 60.0, 7.5, color="#15803d", ls="--", rad=-0.16)
    ax.text(64.5, 3.6, "Stage-wise Physics Error Feedback", ha="center", fontsize=7.1, color="#15803d", fontweight="bold")

    # 4. Output & Loss
    box(84.2, 25.0, 17.8, 9.8, "Terminal Tail + STE\nSpatCAB(31) + $\\mathrm{clip}_{[0,1]}^{\\mathrm{STE}}$\n$\\hat{\\mathcal{X}} \\in [0,1]^{31\\times H\\times W}$", fc="#ffffff", ec="#ca8a04", fs=7.3, bold=True)
    box(84.2, 13.3, 17.8, 8.8, "Physics Consistency\n$\\mathcal{L}_{\\mathrm{MSE}}(\\Phi(\\hat{\\mathcal{X}}))/\\bar{\\phi}_{\\mathrm{int}}$ & $\\mathbf{R}\\hat{\\mathcal{X}}$\n$+ \\lambda_{\\mathrm{curv}}\\mathcal{L}_{\\mathrm{curv}}$ (Zero GT)", fc="#fef9c3", ec="#ca8a04", fs=6.9)
    box(84.2, 4.2, 17.8, 6.4, "Self-Supervised Update\nPre-train OR TTFT\n(Single-Scene Closed Loop)", fc="#fde68a", ec="#b45309", fs=7.0, bold=True)

    arrow(80.3, 29.8, 84.0, 29.8, color="#ca8a04")
    arrow(93.1, 24.8, 93.1, 22.3, color="#ca8a04")
    arrow(93.1, 13.1, 93.1, 10.8, color="#b45309")

    out = FIG_DIR / "fig_architecture.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_convergence(data):
    train_log = data["train_log"]
    series = {}
    for r in train_log:
        key = (r["Variant"], int(r["Blocks"]))
        series.setdefault(key, {"ep": [], "psnr": [], "sam": []})
        series[key]["ep"].append(int(r["Epoch"]))
        series[key]["psnr"].append(float(r["Val_PSNR_dB"]))
        series[key]["sam"].append(float(r["Val_SAM_deg"]))

    colors = {"baseline": "#475569", "spatcab": "#d97706", "speccab": "#2563eb", "fullcab": "#059669"}
    labels = {"baseline": "Baseline v2", "spatcab": "SpatCAB", "speccab": "SpecCABFast", "fullcab": "FullCAB"}
    lstyles = {4: ":", 8: "-.", 12: "--", 16: (0, (3, 1, 1, 1)), 20: "-"}
    lwidths = {4: 1.2, 8: 1.4, 12: 1.7, 16: 1.9, 20: 2.3}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.05))
    for (var, blk), vals in sorted(series.items()):
        c = colors[var]
        ls = lstyles[blk]
        lw = lwidths[blk]
        ax1.plot(vals["ep"], vals["psnr"], color=c, linestyle=ls, linewidth=lw, alpha=0.86)
        ax2.plot(vals["ep"], vals["sam"], color=c, linestyle=ls, linewidth=lw, alpha=0.86)

    ax1.axhline(32.00, color="#dc2626", linestyle="--", linewidth=1.4)
    ax2.axhline(19.63, color="#dc2626", linestyle="--", linewidth=1.4)

    # Place zoomed inset in completely empty lower-right region below 4B curves (ep 190-395, y < 30.0 dB)
    axins = ax1.inset_axes([0.44, 0.09, 0.53, 0.36], facecolor="white")
    for (var, blk), vals in sorted(series.items()):
        if blk >= 12:
            axins.plot(vals["ep"], vals["psnr"], color=colors[var], linestyle=lstyles[blk], linewidth=lwidths[blk] * 0.85, alpha=0.92)
    axins.set_xlim(250, 402)
    axins.set_ylim(33.1, 35.25)
    axins.tick_params(labelsize=5.8, length=2, pad=1.5)
    axins.grid(True, linestyle=":", alpha=0.5)
    axins.set_title("12B–20B Zoom (Ep 250–400)", fontsize=6.4, fontweight="bold", pad=2)
    ax1.indicate_inset_zoom(axins, edgecolor="#64748b", linestyle="--", linewidth=0.8)

    handles_left = [Line2D([0], [0], color=colors[v], lw=2.2, label=labels[v]) for v in ["baseline", "spatcab", "speccab", "fullcab"]]
    handles_left.append(Line2D([0], [0], color="#dc2626", linestyle="--", lw=1.4, label="DSLAnet-1.1 E1.0 (val_4: 32.00 dB)"))

    handles_right = [Line2D([0], [0], color="#1e293b", linestyle=lstyles[b], lw=lwidths[b], label=f"{b}B ({b//4} stage{'s' if b>4 else ''})") for b in [4, 8, 12, 16, 20]]
    handles_right.append(Line2D([0], [0], color="#dc2626", linestyle="--", lw=1.4, label="DSLAnet-1.1 E1.0 (in-sample val_4, train_20: 19.63°)"))

    ax1.set_title("(a) Validation PSNR (val_4: 4 scenes × 4 quad., 20 Models)", pad=28)
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Validation PSNR (dB) ↑")
    ax1.set_xlim(20, 405)
    ax1.set_ylim(25.5, 35.6)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(handles=handles_left, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=6.4, frameon=True, framealpha=0.95, columnspacing=0.9, handlelength=1.8)

    ax2.set_title("(b) Validation SAM (val_4: 4 scenes × 4 quad., 20 Models)", pad=28)
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Validation SAM (deg) ↓")
    ax2.set_xlim(20, 405)
    ax2.set_ylim(10.8, 30.0)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(handles=handles_right, loc="upper right", ncol=2, fontsize=6.7, framealpha=0.94)

    fig.tight_layout()
    out = FIG_DIR / "fig_convergence_20models.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_pareto(data):
    sweep = [r for r in data["sweep"] if r["split"] == "test_12" and r["eval_mode"] == "v1_patch"]
    colors = {"baseline": "#475569", "spatcab": "#d97706", "speccab": "#2563eb", "fullcab": "#059669"}
    markers = {"baseline": "o", "spatcab": "s", "speccab": "^", "fullcab": "D"}
    labels = {"baseline": "Baseline v2", "spatcab": "SpatCAB", "speccab": "SpecCABFast", "fullcab": "FullCAB"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel (a)
    for fam in ["baseline", "spatcab", "speccab", "fullcab"]:
        pts = sorted([r for r in sweep if r["exp_name"].startswith(fam + "_")], key=lambda x: int(x["params"]))
        xs = [int(p["params"]) / 1e3 for p in pts]
        ys = [float(p["psnr"]) for p in pts]
        ax1.plot(xs, ys, color=colors[fam], marker=markers[fam], linewidth=2.0, markersize=6, label=labels[fam])
        for p, x, y in zip(pts, xs, ys):
            blk = p["exp_name"].split("_")[1].replace("blocks", "B")
            if fam == "baseline" and blk in ("4B", "8B", "16B", "20B"):
                off = {"4B": (0, -12), "8B": (0, -12), "16B": (-6, 14), "20B": (-2, 7)}[blk]
                ax1.annotate(blk, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=7.2, color=colors[fam], fontweight="bold")
            elif fam == "speccab" and blk == "12B":
                ax1.annotate("12B", (x, y), xytext=(-13, 9), textcoords="offset points", ha="center", fontsize=7.2, color=colors[fam], fontweight="bold")
            elif fam == "fullcab" and blk in ("4B", "20B"):
                off = (4, 8) if blk == "4B" else (6, -12)
                ax1.annotate(blk, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=7.2, color=colors[fam], fontweight="bold")

    ax1.scatter([197.304], [29.29], color="#dc2626", marker="X", s=85, zorder=6, label="DSLAnet-1.1 E1.0 (29.29 dB)")
    ax1.scatter([205.667], [32.31], color="#7c3aed", marker="*", s=135, zorder=7, label="DSLAnet 1.2 E2 800ep (32.31 dB)")
    ax1.axhline(29.29, color="#dc2626", linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.set_title("(a) Sealed fortest Scaling (20 Models, Zero GT)")
    ax1.set_xlabel("Trainable Parameters (k)")
    ax1.set_ylabel("Test PSNR (dB, test_12 / v1_patch) ↑")
    ax1.set_xlim(60, 372)
    ax1.set_ylim(28.8, 33.95)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.95)

    # Panel (b) — strict 256x256 evaluation parity across all plotted points
    ax2.scatter([312.0, 341.0, 42.58, 42.0], [24.94, 25.48, 24.72, 27.44],
                color="#64748b", marker="^", s=72, zorder=4, label="Single-Camera Supervised")
    ax2.annotate("HSCNN\n(312 MB*)", (312.0, 24.94), xytext=(-14, -21), textcoords="offset points", ha="center", fontsize=6.9, color="#475569")
    ax2.annotate("DeepSSPrior\n(341 MB*)", (341.0, 25.48), xytext=(-8, 8), textcoords="offset points", ha="center", fontsize=6.9, color="#475569")
    ax2.annotate("Yamawaki Rep.\n(42.6 MiB)", (42.58, 24.72), xytext=(-14, -22), textcoords="offset points", ha="center", fontsize=6.9, color="#475569")
    ax2.annotate("Yamawaki Paper\n(42.0 MB*)", (42.0, 27.44), xytext=(-14, 9), textcoords="offset points", ha="center", fontsize=6.9, color="#475569")

    ax2.scatter([118.21, 118.21, 118.21], [27.52, 36.18, 40.22],
                color="#e11d48", marker="s", s=72, zorder=5, label="Xie SIR-CNN Rep. (118.2 MiB)")
    ax2.annotate("Xie FF (0.06s)", (118.21, 27.52), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=6.9, color="#be123c")
    ax2.annotate("Xie FT-300 (41s)", (118.21, 36.18), xytext=(-60, -11), textcoords="offset points", fontsize=7.0, color="#be123c")
    ax2.annotate("Xie Untrained (208s)", (118.21, 40.22), xytext=(-76, -12), textcoords="offset points", fontsize=7.0, color="#be123c")

    ax2.scatter([0.7527], [29.29], color="#dc2626", marker="X", s=85, zorder=6, label="DSLAnet-1.1 (0.75 MiB)")
    ax2.annotate("DSLAnet-1.1 (0.75 MiB)", (0.7527, 29.29), xytext=(8, -5), textcoords="offset points", fontsize=7.0, color="#dc2626", fontweight="bold")

    v2_x = [0.2925, 0.7846, 1.2750]
    v2_y = [29.51, 32.31, 33.33]
    ax2.plot(v2_x, v2_y, color="#2563eb", marker="o", linewidth=2.2, markersize=7, zorder=7, label="DSLAnet 1.2 Instant (4B–20B)")
    ax2.scatter([0.7846], [37.32], color="#059669", marker="D", s=90, zorder=8, label="DSLAnet 1.2 + TTFT (200st)")

    ax2.annotate("DSLAnet 1.2 4B\n(0.29 MiB)", (0.2925, 29.51), xytext=(-10, -24), textcoords="offset points", ha="left", fontsize=6.9, color="#1d4ed8", fontweight="bold")
    ax2.annotate("DSLAnet 1.2 E2 (0.78 MiB)", (0.7846, 32.31), xytext=(9, -5), textcoords="offset points", fontsize=6.9, color="#1d4ed8", fontweight="bold")
    ax2.annotate("DSLAnet 1.2 20B (1.28 MiB)", (1.2750, 33.33), xytext=(9, -4), textcoords="offset points", fontsize=6.9, color="#1d4ed8", fontweight="bold")
    ax2.annotate("DSLAnet 1.2 + TTFT (0.78 MiB)\n37.32 dB (10.3s)", (0.7846, 37.32), xytext=(9, -8), textcoords="offset points", fontsize=7.0, color="#047857", fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(0.14, 850)
    ax2.set_ylim(21.8, 45.8)
    ax2.set_title("(b) External Pareto Frontier @ 256×256 (Weight vs. PSNR)")
    ax2.set_xlabel("Model Weight FP32 (MiB, Log Scale; *Lit. Decimal MB) ↓")
    ax2.set_ylabel("CAVE Test PSNR @ 256×256 (dB) ↑")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.2, framealpha=0.95)

    fig.tight_layout()
    out = FIG_DIR / "fig_pareto_efficiency.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4_ablation_wavelength(data):
    rows = {r["exp_name"]: r for r in data["master_cmp"] if r["split"] == "test_12" and r["eval_mode"] == "v1_patch"}
    sweep = {r["exp_name"]: r for r in data["sweep"] if r["split"] == "test_12" and r["eval_mode"] == "v1_patch"}
    tmap = {s["step"]: s for s in data["ttft"]["summaries_all"]}

    stages = [
        ("v1.1\nE1.0", float(rows["E1.0_v1_baseline"]["psnr"]), float(rows["E1.0_v1_baseline"]["sam"]), "#64748b"),
        ("Data\nE1.1", float(rows["E1.1_data_stability"]["psnr"]), float(rows["E1.1_data_stability"]["sam"]), "#f59e0b"),
        ("Loss\nE1.4", float(rows["E1.4_loss_balanced_curv"]["psnr"]), float(rows["E1.4_loss_balanced_curv"]["sam"]), "#d97706"),
        ("v2 12B\n400ep", float(rows["E2.3_multistage_phys"]["psnr"]), float(rows["E2.3_multistage_phys"]["sam"]), "#3b82f6"),
        ("v2 12B\n800ep", float(rows["E2_final_800ep"]["psnr"]), float(rows["E2_final_800ep"]["sam"]), "#1d4ed8"),
        ("v2 20B\n400ep", float(sweep["baseline_20blocks"]["psnr"]), float(sweep["baseline_20blocks"]["sam"]), "#0284c7"),
        ("TTFT\n50st", float(tmap[50]["psnr"]), float(tmap[50]["sam"]), "#10b981"),
        ("TTFT\n200st", float(tmap[200]["psnr"]), float(tmap[200]["sam"]), "#047857"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.7))
    xs = np.arange(len(stages))
    bars = ax1.bar(xs, [s[1] for s in stages], color=[s[3] for s in stages], width=0.66, edgecolor="#1e293b", linewidth=0.6)
    for b, st in zip(bars, stages):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.22,
                 f"{st[1]:.2f}\n({st[2]:.1f}°)", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[0] for s in stages], fontsize=7.6)
    ax1.set_ylim(26.5, 40.5)
    ax1.set_ylabel("Sealed test_12 PSNR (dB) ↑")
    ax1.set_title("(a) Causal Ablation & TTFT Progression (PSNR / SAM)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55)

    wl = data["cm"]["wavelengths_nm"]
    ax2.plot(wl, data["e10"]["band_psnr"], "o--", lw=1.6, ms=3.5, color="#64748b", label="DSLAnet-1.1 E1.0 (29.29 dB)")
    ax2.plot(wl, data["e14"]["band_psnr"], "s--", lw=1.6, ms=3.5, color="#d97706", label="Phase 1 Loss Fix E1.4 (29.68 dB)")
    ax2.plot(wl, data["e2"]["band_psnr"], "^-", lw=2.0, ms=4.2, color="#2563eb", label="DSLAnet 1.2 E2 800ep (32.31 dB)")
    ax2.plot(wl, data["b20"]["band_psnr"], "v-", lw=2.0, ms=4.2, color="#0284c7", label="DSLAnet 1.2 20B 400ep (33.33 dB)")
    ax2.plot(wl, tmap[200]["band_psnr"], "D-", lw=2.2, ms=4.2, color="#059669", label="DSLAnet 1.2 + TTFT 200st (37.32 dB)")

    ax2.axvspan(400, 425, color="#dbeafe", alpha=0.45, label="Weak Silicon CRF Edges")
    ax2.axvspan(675, 700, color="#dbeafe", alpha=0.45)
    ax2.set_title("(b) Spectral PSNR Profile (400–700 nm, test_12)")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Band-Wise PSNR (dB) ↑")
    ax2.set_xticks(range(400, 701, 30))
    ax2.set_ylim(22.5, 48.2)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.4, framealpha=0.95)

    fig.tight_layout()
    out = FIG_DIR / "fig_ablation_wavelength.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_noise(data):
    nrows = data["cm"]["noise_ablation"]
    by_name = {r["exp_name"]: r for r in nrows}
    snrs = [0, 1, 2, 3, 4]
    xt = ["Clean\n(∞)", "40 dB\n(Light)", "30 dB\n(Mod.)", "20 dB\n(High)", "10 dB\n(Extreme)"]
    cols = ["psnr_clean", "psnr_40dB", "psnr_30dB", "psnr_20dB", "psnr_10dB"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.75))

    selected = [
        ("spatcab_4blocks", "DSLAnet 1.2 SpatCAB 4B (1 stage)", "#059669", "o-", 2.2),
        ("speccab_12blocks", "DSLAnet 1.2 SpecCABFast 12B (3 stages)", "#2563eb", "^-", 2.2),
        ("E2_final_800ep", "DSLAnet 1.2 E2 800ep 12B (3 stages)", "#7c3aed", "D--", 1.9),
        ("baseline_20blocks", "DSLAnet 1.2 Baseline 20B (5 stages)", "#0284c7", "s-", 1.9),
        ("v1.1_speccab_16blocks", "DSLAnet-1.1 SpecCAB 16B (Best v1.1)", "#dc2626", "X:", 1.9),
        ("v1.1_fullcab_20blocks", "DSLAnet-1.1 FullCAB 20B (Extreme-SNR ref)", "#f97316", "P:", 1.8),
    ]
    for key, lbl, col, fmt, lw in selected:
        r = by_name[key]
        ys = [float(r[c]) for c in cols]
        ax1.plot(snrs, ys, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)

    ax1.annotate("DSLAnet 1.2 4B: 26.00 dB\n(+9.38 dB vs DSLAnet-1.1)", (4, 25.996), xytext=(3.12, 32.2),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2), fontsize=7.3, fontweight="bold", color="#047857", ha="center")
    ax1.annotate("DSLAnet-1.1 20B: 16.62 dB", (4, 16.6168), xytext=(2.58, 14.3),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2), fontsize=7.3, fontweight="bold", color="#b91c1c")

    ax1.set_xticks(snrs)
    ax1.set_xticklabels(xt)
    ax1.set_ylim(13.5, 36.4)
    ax1.set_ylabel("Full 512x512 PSNR (dB) ↑")
    ax1.set_title("(a) Noise Resilience (watercolors_ms, 512×512)")
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="lower left", fontsize=6.6, framealpha=0.94)

    # Panel (b): Legend in lower left (zero overlap!)
    depths = [4, 8, 12, 16, 20]
    for snr_col, snr_lbl, ls in [("psnr_clean", "Clean (∞)", "-"), ("psnr_30dB", "30 dB SNR", "--"), ("psnr_20dB", "20 dB SNR", "-."), ("psnr_10dB", "10 dB SNR", ":")]:
        vals_per_depth = []
        for d in depths:
            fam_vals = [float(by_name[f"{fam}_{d}blocks"][snr_col]) for fam in ["baseline", "spatcab", "speccab", "fullcab"]]
            vals_per_depth.append((np.mean(fam_vals), np.min(fam_vals), np.max(fam_vals)))
        means = [v[0] for v in vals_per_depth]
        mins = [v[1] for v in vals_per_depth]
        maxs = [v[2] for v in vals_per_depth]
        col = {"psnr_clean": "#1d4ed8", "psnr_30dB": "#0284c7", "psnr_20dB": "#d97706", "psnr_10dB": "#dc2626"}[snr_col]
        ax2.plot(depths, means, linestyle=ls, marker="o", color=col, linewidth=2.1, markersize=5.5, label=f"{snr_lbl} (4-Fam Mean)")
        ax2.fill_between(depths, mins, maxs, color=col, alpha=0.12)

    ax2.annotate("Multi-stage GAP helps\nin clean regime (+2.23 dB)", (20, 34.25), xytext=(10.5, 35.15),
                 arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.1), fontsize=7.3, color="#1e40af", fontweight="bold")
    ax2.annotate("1-stage (4B) resists\nnoise overfitting (+5.20 dB)", (4, 25.16), xytext=(6.2, 24.5),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1), fontsize=7.3, color="#b91c1c", fontweight="bold")

    ax2.set_xticks(depths)
    ax2.set_xticklabels([f"{d}B\n({d//4} stg)" for d in depths])
    ax2.set_ylim(15.5, 36.9)
    ax2.set_xlabel("Network Depth (ABAC Blocks / GAP Feedback Stages)")
    ax2.set_ylabel("Full 512x512 PSNR (dB) ↑")
    ax2.set_title("(b) Physics-Feedback Semi-Convergence vs. Noise")
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="lower left", ncol=2, fontsize=6.9, framealpha=0.95)

    fig.tight_layout()
    out = FIG_DIR / "fig_noise_robustness.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig6_signatures(data):
    cm = data["cm"]
    npz = data["npz"]
    wl = cm["wavelengths_nm"]
    pts = cm["spectral_points"]
    crf_np = get_cave_crf()
    rgb = np.einsum("rc,chw->hwr", crf_np, npz["patch_gt"])
    rgb = np.clip(rgb / max(1e-6, float(rgb.max())), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.25))
    ax_list = [axes[0, 0], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    ax_rgb = axes[0, 1]

    ax_rgb.imshow(rgb)
    ax_rgb.set_title("watercolors_ms v1_patch (153, 191)", fontsize=9.0)
    ax_rgb.axis("off")

    pt_colors = ["#2563eb", "#ea580c", "#16a34a", "#dc2626", "#9333ea"]
    for pt, ax_p, col in zip(pts, ax_list, pt_colors):
        xp, yp = pt["x_patch"], pt["y_patch"]
        rect = patches.Rectangle((xp - 6, yp - 6), 12, 12, linewidth=1.8, edgecolor=col, facecolor="none")
        ax_rgb.add_patch(rect)
        dx_lbl = -24 if xp > 215 else 8
        dy_lbl = -10 if yp > 225 else 5
        ax_rgb.text(xp + dx_lbl, yp + dy_lbl, pt["id"], color="white", fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none", alpha=0.92))

        ax_p.plot(wl, pt["gt"], "-", color="#0f172a", lw=2.0, label="Ground Truth")
        ax_p.plot(wl, pt["v1_speccab12"], "--", color="#dc2626", lw=1.35, label=f"DSLAnet-1.1 ({pt['sam_v1_deg']:.2f}°)")
        ax_p.plot(wl, pt["v2_e2_800ep"], "-.", color="#2563eb", lw=1.5, label=f"DSLAnet 1.2 E2 ({pt['sam_e2_deg']:.2f}°)")
        ax_p.plot(wl, pt["v2_baseline_20B"], ":", color="#0284c7", lw=1.6, label=f"DSLAnet 1.2 20B ({pt['sam_b20_deg']:.2f}°)")
        ax_p.plot(wl, pt["v2_ttft"], "-", color="#059669", lw=1.8, label=f"DSLAnet 1.2 + TTFT 200st ({pt['sam_ttft_deg']:.2f}°)")
        ax_p.set_title(f"{pt['id']} ({xp},{yp}) — TTFT 200st: {pt['sam_ttft_deg']:.2f}°", color=col, fontsize=8.7)
        ax_p.set_xlim(400, 700)
        ax_p.set_ylim(0.0, 1.0)
        ax_p.set_xlabel("Wavelength (nm)")
        ax_p.set_ylabel("Reflectance")
        ax_p.grid(True, linestyle=":", alpha=0.5)
        ax_p.legend(loc="upper left", fontsize=6.1, framealpha=0.93)

    fig.suptitle("Pointwise Spectral Signatures: watercolors_ms Seeded Crop (400–700 nm; Canonical 200-Step TTFT, lr=1e-4)", fontsize=10.4, fontweight="bold", y=0.992)
    fig.tight_layout()
    out = FIG_DIR / "fig_spectral_signatures.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def make_fig7_visual():
    gpu_vis = np.array(Image.open(str(REPO_V2 / "results" / "figures" / "visual_comparison.png")).convert("RGB"))
    row_spans = [(138, 521), (569, 953), (1001, 1384), (1432, 1816), (1864, 2247), (2295, 2679)]
    col_spans = [(106, 489), (578, 962), (1050, 1434), (1523, 1906)]

    e10 = json.loads((BENCH_DIR / "E1.0_v1_baseline_test_12_v1_patch.json").read_text())["per_scene"]
    e2 = json.loads((BENCH_DIR / "E2_final_800ep_test_12_v1_patch.json").read_text())["per_scene"]
    ttft_recs = {(r["label"], r["step"]): r for r in json.loads((BENCH_DIR / "ttft_fortest_test12_v1_patch.json").read_text())["records"]}

    def band_title(scene, band_key, col_idx):
        if col_idx == 0:
            return f"{band_key.replace('psnr_', '')} nm (GT)"
        if col_idx == 1:
            return f"{e10[scene][band_key]:.1f} dB"
        if col_idx == 2:
            return f"{e2[scene][band_key]:.1f} dB"
        return f"{ttft_recs[(scene, 200)][band_key]:.1f} dB"

    fig, axes = plt.subplots(3, 8, figsize=(11.6, 5.05))
    bands = [("psnr_400", "400 nm"), ("psnr_550", "550 nm"), ("psnr_700", "700 nm")]
    col_hdrs_b = [
        "Ground Truth",
        f"DSLAnet-1.1\n({e10['balloons_ms']['psnr']:.1f} dB / {e10['balloons_ms']['sam']:.1f}°)",
        f"DSLAnet 1.2\n({e2['balloons_ms']['psnr']:.1f} dB / {e2['balloons_ms']['sam']:.1f}°)",
        f"DSLAnet 1.2 + TTFT\n200st ({ttft_recs[('balloons_ms', 200)]['psnr']:.1f} dB / {ttft_recs[('balloons_ms', 200)]['sam']:.1f}°)",
    ]
    col_hdrs_f = [
        "Ground Truth",
        f"DSLAnet-1.1\n({e10['fake_and_real_food_ms']['psnr']:.1f} dB / {e10['fake_and_real_food_ms']['sam']:.1f}°)",
        f"DSLAnet 1.2\n({e2['fake_and_real_food_ms']['psnr']:.1f} dB / {e2['fake_and_real_food_ms']['sam']:.1f}°)",
        f"DSLAnet 1.2 + TTFT\n200st ({ttft_recs[('fake_and_real_food_ms', 200)]['psnr']:.1f} dB / {ttft_recs[('fake_and_real_food_ms', 200)]['sam']:.1f}°)",
    ]

    for r_idx, (bkey, blbl) in enumerate(bands):
        for c_idx in range(4):
            r0, r1 = row_spans[r_idx]
            x0, x1 = col_spans[c_idx]
            tile_b = gpu_vis[r0 + 3 : r1 - 3, x0 + 3 : x1 - 3]
            ax_b = axes[r_idx, c_idx]
            ax_b.imshow(tile_b)
            ax_b.set_xticks([]); ax_b.set_yticks([])
            if r_idx == 0:
                ax_b.set_title(f"{col_hdrs_b[c_idx]}\n{band_title('balloons_ms', bkey, c_idx)}", fontsize=6.4, fontweight="bold", pad=3)
            else:
                ax_b.set_title(band_title("balloons_ms", bkey, c_idx), fontsize=7.0, pad=2)
            if c_idx == 0:
                ax_b.set_ylabel(blbl, fontsize=8.3, fontweight="bold")

            r0f, r1f = row_spans[r_idx + 3]
            tile_f = gpu_vis[r0f + 3 : r1f - 3, x0 + 3 : x1 - 3]
            ax_f = axes[r_idx, c_idx + 4]
            ax_f.imshow(tile_f)
            ax_f.set_xticks([]); ax_f.set_yticks([])
            if r_idx == 0:
                ax_f.set_title(f"{col_hdrs_f[c_idx]}\n{band_title('fake_and_real_food_ms', bkey, c_idx)}", fontsize=6.4, fontweight="bold", pad=3)
            else:
                ax_f.set_title(band_title("fake_and_real_food_ms", bkey, c_idx), fontsize=7.0, pad=2)

    fig.text(0.265, 0.965, "balloons_ms (Unseen test_11, Canonical 200-Step TTFT)", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1e293b")
    fig.text(0.755, 0.965, "fake_and_real_food_ms (Unseen test_11, Canonical 200-Step TTFT)", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1e293b")
    line = Line2D([0.506, 0.506], [0.02, 0.965], transform=fig.transFigure, color="#94a3b8", linewidth=1.3, linestyle="--")
    fig.add_artist(line)

    fig.subplots_adjust(left=0.035, right=0.99, top=0.84, bottom=0.02, wspace=0.08, hspace=0.22)
    out = FIG_DIR / "fig_visual_comparison.png"
    plt.savefig(str(out))
    plt.close(fig)
    print(f"Saved {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    make_fig1_architecture()
    make_fig2_convergence(data)
    make_fig3_pareto(data)
    make_fig4_ablation_wavelength(data)
    make_fig5_noise(data)
    make_fig6_signatures(data)
    make_fig7_visual()
    print("[DONE] All 7 IEEE figures generated.")


if __name__ == "__main__":
    main()
