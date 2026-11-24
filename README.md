# DSLAnet 1.2 (v2.0 Architecture) — Self-Supervised Dual-Spectral CASSI Reconstruction

[![IEEE Paper PDF](https://img.shields.io/badge/IEEE%20Paper%20PDF-13%20pp.%20(9.6%2F10%20Peer%20Review)-b91c1c?logo=adobeacrobatreader)](paper/paper_dslanet.pdf)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Model Size](https://img.shields.io/badge/FP32%20Model%20Size-0.785%20MiB%20(%3C%201.34%20MiB)-059669)](#4-model-footprint-leak-free-protocol--20-model-depthcab-scaling)
[![Supervision](https://img.shields.io/badge/Training%20Loss-100%25%20Self--Supervised%20(Zero%20GT)-2563eb)](#3-physical-acquisition-model--self-supervised-loss)
[![Dataset](https://img.shields.io/badge/Dataset-CAVE%2031%20Bands%20(400--700%20nm)-7c3aed)](#4-model-footprint-leak-free-protocol--20-model-depthcab-scaling)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#)

Ultra-lightweight (**205,667 parameters / 0.785 MiB in FP32**, **13.95 GMACs at `256×256`**, **85.1–100.1 FPS**) **100% self-supervised** network for snapshot hyperspectral imaging (HSI) from synchronized Dual-Camera Coded Aperture Snapshot Spectral Imaging (**CASSI + RGB**) measurements.

Developed as the compressive-sensing and signal-processing redesign of [`DSLAnet-1.1`](https://github.com/GustavoVera17/DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network), **DSLAnet 1.2** resolves critical loss-scale, normalization, prism-receptive-field, and validation-leakage bottlenecks, introduces multi-stage Generalized Alternating Projection (GAP) physics feedback and the `12.24×` CPU-accelerated Toeplitz `SpecCABFast` FIR block, adds automated remote training telemetry, and supports optional zero-GT Test-Time Fine-Tuning (`TTFT`).

> **Headline Out-of-Sample Gains on Sealed `fortest` (12 Unseen `256×256` Scenes, Zero GT in Training or TTFT):**
> - **Instant Inference (`10.34–11.75 ms`, `85.1–96.7 FPS`):** `+3.02 dB` PSNR (`29.29 dB -> 32.31 dB`), `SSIM 0.8622 -> 0.9236`, `SAM 14.11 deg -> 10.30 deg (0.1798 rad)`.
> - **Full `512×512` Quadrants (`test_12` / `test_11`):** `34.86 dB` (`SSIM 0.9383`) / `34.87 dB` (`SSIM 0.9358`) at `96.1–100.1 FPS` (`~40–42 ms` per 4-quadrant frame).
> - **Closed-Loop Self-Supervised TTFT (`200 steps`, `10.26 s/scene`, Zero GT):** **`37.32 dB` PSNR** (`+8.03 dB` over v1.1; **`37.41 dB`** on strictly unseen `test_11`), **`0.9569` SSIM**, **`6.38 deg` (`0.1114 rad`) SAM**, and **`+8.17 dB`** recovery at the weak-CRF **`700 nm`** edge (`25.02 dB -> 33.19 dB`).
> - **IEEE Camera-Ready Manuscript:** [`paper/paper_dslanet.pdf`](paper/paper_dslanet.pdf) (`13 pp.`, independently peer-reviewed at `9.6 / 10.0`, citation audit `42 VERDE / 0 AMARILLO / 0 ROJO / 0 AZUL`).

---

## Quick Navigation for Remote Review

- **IEEE Conference Paper PDF (13 pp., Camera-Ready):** [`paper/paper_dslanet.pdf`](paper/paper_dslanet.pdf) | Source: [`paper/paper_dslanet.tex`](paper/paper_dslanet.tex) | BibTeX (45 entries): [`paper/fuentes/referencias.bib`](paper/fuentes/referencias.bib)
- **Citation Audit Report (`42/0/0/0`):** [`paper/auditoria/paper_dslanet_citation_audit.md`](paper/auditoria/paper_dslanet_citation_audit.md) | Standalone Probes & Scripts: [`paper/Auxiliares/`](paper/Auxiliares/)
- **Master Plan & Queued Sweep Roadmap:** [`plan/IMPLEMENTATION_PLAN.md`](plan/IMPLEMENTATION_PLAN.md)
- **Complete Forensic Diagnosis & Ablation Study:** [`plan/ABLATION_FORENSICS_REPORT.md`](plan/ABLATION_FORENSICS_REPORT.md)
- **High-Resolution Visual Figure Gallery:** [`plan/VISUAL_GALLERY.md`](plan/VISUAL_GALLERY.md)
- **Verified Pre-Trained Weights (`0.785 MiB`, 800 ep):** [`results/E2_final_800ep/weights/best_model.pth`](results/E2_final_800ep/weights/best_model.pth)
- **Benchmark CSVs & Per-Scene Breakdown:** [`results/benchmarks/fortest_master_comparison.csv`](results/benchmarks/fortest_master_comparison.csv) | [`results/benchmarks/fortest_per_scene_12.csv`](results/benchmarks/fortest_per_scene_12.csv)

---

## 1. Visual Highlights

### Progressive Gains Across Optimization Stages (`fortest`, 12 Scenes)
![Ablation Progression](results/figures/ablation_progression.png)

### Spectral Quality from `400 nm` to `700 nm` & Qualitative Band Comparison
![Spectral PSNR by Wavelength](results/figures/psnr_by_wavelength.png)

![Visual Comparison](results/figures/visual_comparison.png)

---

## 2. What Changed from DSLAnet 1.1 to DSLAnet 1.2

Forensic inspection of `DSLAnet-1.1` uncovered four coupled signal-processing bottlenecks: (1) a `~65×` raw CASSI-to-RGB MSE scale skew coupled with heavy first-order spectral smoothing ($\lambda_{\mathrm{smooth}} = 0.5$, consuming `38–44%` of convergence loss and flattening absorption peaks), (2) unclamped reflectance outputs drifting across `[-0.613, 1.630]` alongside `BatchNorm2d` statistics coupling that destabilized single-scene inference and deep scaling ($B = 20$ collapsed below `30 dB`), (3) an open-loop single-stage trunk blind to the binary aperture mask $M$ across the 31-pixel horizontal dispersion shear, and (4) static crop recycling plus a byte-identical `watercolors_ms` file shared between legacy `forval` and `fortest`.

### Engineering & Signal-Processing Changelog (`v1.1` vs. `v1.2`)

| Component | DSLAnet 1.1 (Legacy Baseline) | DSLAnet 1.2 (v2.0 Architecture) | Measured Impact |
| :--- | :--- | :--- | :--- |
| **1. Forward Loss Scaling** | Unbalanced CASSI MSE (`~65×` gradient skew vs. RGB) + curriculum color weight `20 -> 1` | Empirical $1 / \bar{\phi}_{\mathrm{int}}$ ($\bar{\phi}_{\mathrm{int}} = 15.52$) retaining a steady `~4–5×` ratio with $\lambda_{\mathrm{RGB}} = 2.0$ and zero annealing decay | Eliminates early RGB starvation and late spectral drift |
| **2. Spectral Regularizer** | First-order difference ($\lambda_{\mathrm{smooth}} = 0.5$) | $\lambda_{\mathrm{smooth}} = 0.0$ + second-order spectral curvature hinge ($\lambda_{\mathrm{curv}} = 0.25$) | Removes periodic spectral sawtooth while preserving slopes/peaks |
| **3. Reflectance Bounds** | Unbounded linear output (`[-0.613, 1.630]` test range) | Straight-Through Estimator clamp `ste_clamp01` enforcing exact `[0.00, 1.00]` bounds | Prevents vector rotation & unphysical negative radiances |
| **4. Normalization & Residual Stability** | `BatchNorm2d` + unscaled residual additions | Strictly BN-free ABAC v2 + learnable `LayerScale` (`0.2`) + bounded `tanh` FiLM (`0.1×` init) | Unlocks single-image batch-1 TTFT & up to `+9.38 dB` at 10 dB SNR |
| **5. Mask-Aware Prism Stem** | Generic `3×3` conv on unmasked dispersion transpose | Concatenated $[S^\top(Y_{\mathrm{CASSI}}) / \bar{\phi}_{\mathrm{int}},\, M]$ + residual `1×31` horizontal depthwise demixer ($\alpha_{\mathrm{demix}} = 0.1$) | Matches the exact `31-px` horizontal dispersion shear in feature space |
| **6. Prism-Aligned Convolutions** | Isotropic `3×3` depthwise kernels ($d = 1$) | Cyclic horizontal prism dilations $d_b = [1, 2, 4, 8]_{b \bmod 4}$ with dilation `(1, d_b)` | Expands horizontal spectral-spatial span over 4 blocks with `0` extra params |
| **7. Multi-Stage Physics Feedback** | Single-pass open-loop trunk ($S = 1$) | $S = B/4 \in \{1..5\}$ stages injecting exact FP32 GAP residuals `r_CASSI`, `r_RGB` every 4 blocks + aux loss `0.25 / (S-1)` | `+1.99 dB` in 400 ep (`E2.2 -> E2.3`); eliminates `B = 20` depth collapse |
| **8. Toeplitz `SpecCABFast`** | Explicit `Conv3d` over `(C, H, W)` (`51.40 ± 2.87 ms` CPU) | Banded `31×31` Toeplitz `Conv1d` FIR (`18` params/block, `4.20 ± 0.98 ms` CPU) | **`12.24×` CPU speedup**, $\max\lvert\Delta\rvert = 2.38 \times 10^{-7}$ exact parity |
| **9. Leak-Free Protocol & FP32** | `train_20`, fixed crops, `forval/watercolors_ms` duplicate, AMP instability | Clean `train_16 / val_4 / test_12 / test_11`, dynamic random `256²` crops + flips + `90°` rot, strict FP32 physics | Eliminates duplicate leakage; `test_12` vs `test_11` agree within `±0.09 dB` |
| **10. Closed-Loop Adaptation** | Feed-forward inference only | Optional zero-GT `50–200` step closed-loop TTFT (`2.56–10.26 s/scene`, $\lambda_{\mathrm{curv}} = 0.0$) | **`37.32 dB`** on `test_12` (**`37.41 dB`** `test_11`), **`+8.17 dB`** at `700 nm` |

![DSLAnet 1.2 Architecture](paper/figuras/fig_architecture.png)

### Causal Step-by-Step Progression & Per-Wavelength Gain

![Causal Ablation and Per-Wavelength Fidelity](paper/figuras/fig_ablation_wavelength.png)

| Experiment / Regime | Split / Eval | Train Split | Params | Size (MiB) | Speed / Time | PSNR (dB) | SSIM | SAM (`deg` / `rad`) | `400 nm` | `550 nm` | `700 nm` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1.0_v1_baseline` (`DSLAnet-1.1`)* | `test_12 / v1_patch` | `train_20` | 197,304 | 0.753 | 19.44 ms (51.4 FPS) | 29.29 | 0.8622 | 14.11° (0.246) | 28.19 | 33.03 | 25.02 |
| `E1.1_data_stability` (Dyn. Aug + FP32)* | `test_12 / v1_patch` | `train_16` | 197,304 | 0.753 | 8.51 ms (117.4 FPS) | 29.44 | 0.8883 | 12.65° (0.221) | 28.48 | 35.71 | 23.48 |
| `E1.3_ste_clamp` (Raw STE Clamp Only) | `test_12 / v1_patch` | `train_16` | 197,304 | 0.753 | 8.14 ms (122.8 FPS) | 28.41 | 0.8324 | 15.05° (0.263) | 26.65 | 32.49 | 23.66 |
| `E1.4_loss_balanced_curv` (Phase 1 Fix) | `test_12 / v1_patch` | `train_16` | 197,304 | 0.753 | 8.29 ms (120.7 FPS) | 29.68 | 0.8917 | 12.39° (0.216) | 27.80 | 34.81 | 23.86 |
| `E2.2_prism_nobn` (Single-Stage v2) | `test_12 / v1_patch` | `train_16` | 200,193 | 0.764 | 9.14 ms (109.5 FPS) | 29.46 | 0.9154 | 12.15° (0.212) | 28.65 | 34.84 | 23.68 |
| `E2.3_multistage_phys` (400 ep, 3-Stage) | `test_12 / v1_patch` | `train_16` | 205,667 | 0.785 | 10.02 ms (99.8 FPS) | 31.45 | 0.9159 | 11.24° (0.196) | 29.05 | 37.69 | 26.61 |
| **`E2_final_800ep` (DSLAnet 1.2 Core)** | `test_12 / v1_patch` | `train_16` | **205,667** | **0.785** | **11.75 ms (85.1 FPS)** | **32.31** | **0.9236** | **10.30° (0.180)** | **29.71** | **39.21** | **27.26** |
| **`DSLAnet 1.2 + TTFT` (200 steps, Zero GT)** | `test_12 / v1_patch` | `train_16` | **205,667** | **0.785** | **10.26 s/scene** | **37.32** | **0.9569** | **6.38° (0.111)** | **35.57** | **42.43** | **33.19** |

*\*Note: `E1.0` (`[-0.613, 1.630]`) and `E1.1` (`[-0.241, 1.544]`) ran unclamped; all `E1.3+` models enforce `[0.00, 1.00]`. Applying raw `ste_clamp01` without loss rebalancing (`E1.3`) drops PSNR by `-1.03 dB` due to saturated clipping gradients—requiring both $1/\bar{\phi}_{\mathrm{int}}$ balancing and curvature regularization (`E1.4`). Moreover, adding a physics estimate directly at the final output head (`E2.1`, negative ablation) traps gradients inside $\ker(\Phi)$ (`20.51°` SAM), confirming why `DSLAnet 1.2` applies prism demixing strictly in feature space.*

---

## 3. Physical Acquisition Model & Self-Supervised Loss

Let $\mathcal{X} \in [0, 1]^{B \times 31 \times H \times W}$ be the latent 31-band hyperspectral reflectance cube ($400\text{--}700\text{ nm}$ at $10\text{ nm}$ steps), $M \in \{0, 1\}^{1 \times 1 \times H \times W}$ be the binary coded aperture mask, and $\mathbf{R} \in \mathbb{R}_{\ge 0}^{3 \times 31}$ be the max-row-sum calibrated RGB camera spectral response function (CRF, channel sums $[1.0000, 0.7716, 0.7896]$):

$$Y_{\text{CASSI}}(y, x) = \sum_{\lambda=0}^{30} M(y, x - d_\lambda) \, \mathcal{X}(\lambda, y, x - d_\lambda), \qquad Y_{\text{RGB}}(y, x) = \sum_{\lambda=0}^{30} \mathbf{R}_{c,\lambda} \, \mathcal{X}(\lambda, y, x)$$

During both **pre-training (`train.py`)** and **closed-loop TTFT (`refine_ttft.py`)**, the network prediction $\hat{\mathcal{X}} = \text{clip}_{[0,1]}^{\text{STE}}(f_\theta(Y_{\text{CASSI}}, Y_{\text{RGB}}))$ is supervised **exclusively** through known physical forward projections in strict FP32 (zero ground-truth access):

$$\mathcal{L}_{\text{self}}(\hat{\mathcal{X}}) = \frac{1}{\bar{\phi}_{\text{int}}} \, \mathcal{L}_{\text{MSE}}\!\left(\Phi(\hat{\mathcal{X}}), Y_{\text{CASSI}}\right) + \lambda_{\text{RGB}} \, \mathcal{L}_{\text{MSE}}\!\left(\mathbf{R}\hat{\mathcal{X}}, Y_{\text{RGB}}\right) + \lambda_{\text{curv}} \, \mathcal{L}_{\text{curv}}(\hat{\mathcal{X}})$$

where $\bar{\phi}_{\text{int}} = 15.52$ is the interior coded-aperture overlap mean (instead of full amplitude-squared division by $\bar{\phi}_{\text{int}}^2 \approx 240.92$, preserving a controlled $\sim 4\text{--}5\times$ CASSI-to-unweighted-RGB residual weight alongside $\lambda_{\text{RGB}} = 2.0$), artificial first-order smoothing ($\lambda_{\text{smooth}}$) is disabled (`0.0`), and discrete second-order curvature hinge $\mathcal{L}_{\text{curv}}$ ($\lambda_{\text{curv}} = 0.25$) suppresses high-frequency single-band aliasing without flattening real absorption bands. Multi-stage trunks average intermediate stage losses with coefficient $0.25 / (S - 1)$.

### Architecture Diagram (`DSLAnetV2`)

```text
cassi_real [B,1,H,W+30] ──► (shift_back / phi_scale) + mask ──► Mask-Aware Demix Stem (3x3 + 1x31 horiz dw)
rgb_real   [B,3,H,W]    ──► 3x3 Stem ─────────────────────────┘               │
                                                                              ▼
           ┌──────────────────────────────────────────────────────────────────┐
           │ Multi-Stage Physics-Feedback Trunk (1..5 stages, cut every 4 blk)│
           │  • RGB Branch: 3x3 + GELU + Residual SpatCABV2 (before γ, β)     │
           │  • HSI Branch: Prism-Dilated dw3x3 (d=[1,2,4,8]) + FiLM (tanh γ) │
           │                + 1x1 + SE + Residual SpecCABFast (18 params)     │
           │  • Stage Boundary (every 4 blocks): GAP r_cassi & r_rgb + Aux    │
           └──────────────────────────────────────────────────────────────────┘
                                                                              │
                                                                              ▼
                                           ste_clamp01(out) ──► HSI Cube [0, 1]
```

### Visual Architecture Inspection in Netron (ONNX Opset 17)

Self-contained ONNX graphs (with calibrated `mask`, `phi_scale`, and `CRF` physics buffers included) can be opened directly in **[Netron](https://netron.app)**:
- **DSLAnet 1.2 Full-CAB 12-Block Sweep Graph (`use_cab_residual=True`, `stage_mode="per_4"`):** [`onnx/dslanet_v2_fullcab_12blocks.onnx`](onnx/dslanet_v2_fullcab_12blocks.onnx) (`1825.4 KB`, `onnx.checker` verified)
- **Verified Trained Winner (`E2_final_800ep`, `32.31 dB` / `37.32 dB` TTFT):** [`onnx/dslanet_v2_E2_final_800ep.onnx`](onnx/dslanet_v2_E2_final_800ep.onnx) (`1744.2 KB`, `onnx.checker` verified)

Regenerate both ONNX files cleanly anytime with:
```powershell
C:\CODE2026\.venv\Scripts\python.exe -B export_onnx.py
```

---

## 4. Model Footprint, Leak-Free Protocol & 20-Model Depth/CAB Scaling

All 20 `DSLAnet 1.2` sweep variants (`use_cab_residual=True, stage_mode="per_4"`) remain strictly under `1.34 MiB` in binary FP32 (`1 MiB = 2^20 B`):

| Blocks | Stages | `baseline` | `spatcab` | `speccab` | `fullcab` | `< 1.5 MiB` Limit |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 blocks** | 1 | 76,673 (`0.2925 MiB` / `4.85 GMACs`) | 79,681 (`0.3040 MiB` / `5.04 GMACs`) | 76,869 (`0.2932 MiB` / `5.10 GMACs`) | 79,877 (`0.3047 MiB` / `5.29 GMACs`) | Pass |
| **8 blocks** | 2 | 141,062 (`0.5381 MiB` / `9.02 GMACs`) | 147,078 (`0.5611 MiB` / `9.40 GMACs`) | 141,454 (`0.5396 MiB` / `9.52 GMACs`) | 147,470 (`0.5626 MiB` / `9.90 GMACs`) | Pass |
| **12 blocks** | 3 | 205,451 (`0.7837 MiB` / `13.19 GMACs`) | 214,475 (`0.8182 MiB` / `13.76 GMACs`) | 206,039 (`0.7860 MiB` / `13.95 GMACs`) | 215,063 (`0.8204 MiB` / `14.52 GMACs`) | Pass |
| **16 blocks** | 4 | 269,840 (`1.0294 MiB` / `17.37 GMACs`) | 281,872 (`1.0753 MiB` / `18.12 GMACs`) | 270,624 (`1.0323 MiB` / `18.37 GMACs`) | 282,656 (`1.0782 MiB` / `19.13 GMACs`) | Pass |
| **20 blocks** | 5 | 334,229 (`1.2750 MiB` / `21.54 GMACs`) | 349,269 (`1.3324 MiB` / `22.48 GMACs`) | 335,209 (`1.2787 MiB` / `22.80 GMACs`) | 350,249 (`1.3361 MiB` / `23.74 GMACs`) | Pass |

*(Baseline `DSLAnet-1.1` spanned `0.2788–1.2265 MiB`, while verified 12-block winner `E2_final_800ep` uses `205,667` params = `0.7846 MiB` and `13.95 GMACs` at `256×256`.)*

### Dataset Integrity Discovery & Leak-Free Split (`CAVE_Raw`)
- Forensic SHA-256 checks proved `forval/watercolors_ms` in the legacy CAVE layout is byte-identical (`31/31` PNGs) to `fortest/watercolors_ms`.
- `train_16` / `val_4` splits `fortrain` cleanly (`val_4 = ["feathers_ms", "flowers_ms", "oil_painting_ms", "superballs_ms"]`, 16 non-overlapping quadrants), keeping `fortest` strictly sealed (`test_12`: all 12 scenes; `test_11`: strictly unseen excluding `watercolors_ms`).

### Headline Summary on Sealed `fortest`

| Model / Inference Mode | Split / Eval | Params | Size (MiB) | Speed | PSNR (dB) | SSIM | SAM (deg / rad) | 400 nm | 550 nm | 700 nm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DSLAnet-1.1` (`E1.0_v1_baseline`) | `test_12 / v1_patch` | 197,304 | 0.7527 | 19.44 ms (51.4 FPS) | 29.29 | 0.8622 | 14.11° (0.2462) | 28.19 | 33.03 | 25.02 |
| `DSLAnet 1.2` Phase 1 (`E1.4`, 0 extra params) | `test_12 / v1_patch` | 197,304 | 0.7527 | 8.29 ms (120.7 FPS) | 29.68 | 0.8917 | 12.39° (0.2163) | 27.80 | 34.81 | 23.86 |
| **`DSLAnet 1.2` Instant (`E2_final_800ep`)** | `test_12 / v1_patch` | **205,667** | **0.7846** | **11.75 ms (85.1 FPS)** | **32.31** | **0.9236** | **10.30° (0.1798)** | **29.71** | **39.21** | **27.26** |
| **`DSLAnet 1.2` Instant (`E2_final_800ep`)** | `test_11 / v1_patch` | **205,667** | **0.7846** | **10.34 ms (96.7 FPS)** | **32.20** | **0.9195** | **10.99° (0.1919)** | **29.33** | **39.76** | **27.03** |
| **`DSLAnet 1.2` Full-Scene (`512×512`)** | `test_12 / quadrants` | **205,667** | **0.7846** | **10.41 ms (96.1 FPS)** | **34.86** | **0.9383** | **12.84° (0.2241)** | **31.05** | **41.63** | **29.81** |
| **`DSLAnet 1.2` Full-Scene (`512×512`)** | `test_11 / quadrants` | **205,667** | **0.7846** | **9.99 ms (100.1 FPS)** | **34.87** | **0.9358** | **13.50° (0.2356)** | **30.85** | **42.12** | **29.59** |
| `DSLAnet 1.2 + TTFT` (50 steps, Zero GT) | `test_12 / v1_patch` | 205,667 | 0.7846 | 2.56 s/scene | 36.43 | 0.9510 | 7.24° (0.1264) | 34.72 | 41.77 | 32.45 |
| `DSLAnet 1.2 + TTFT` (100 steps, Zero GT) | `test_12 / v1_patch` | 205,667 | 0.7846 | 5.13 s/scene | 37.03 | 0.9550 | 6.64° (0.1159) | 35.24 | 42.27 | 32.97 |
| **`DSLAnet 1.2 + TTFT` (200 steps, Zero GT)** | **`test_12 / v1_patch`** | **205,667** | **0.7846** | **10.26 s/scene** | **37.32** | **0.9569** | **6.38° (0.1114)** | **35.57** | **42.43** | **33.19** |
| **`DSLAnet 1.2 + TTFT` (200 steps, Zero GT)** | **`test_11 / v1_patch`** | **205,667** | **0.7846** | **10.27 s/scene** | **37.41** | **0.9551** | **6.78° (0.1183)** | **35.68** | **42.64** | **33.33** |

### Complete 12-Scene Breakdown on `fortest` (`v1_patch`, 256x256)

| Scene | Unseen? | `v1.1` PSNR / SSIM / SAM | `v2.0` Instant PSNR / SSIM / SAM | `v2.0 + TTFT (200)` PSNR / SSIM / SAM (rad) | 700 nm (`v1.1 -> v2 -> TTFT`) | Gain (`v2` / `+TTFT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `balloons_ms` | Yes | 30.33 / 0.9009 / 9.82° | 33.79 / 0.9632 / 6.58° | **40.33 / 0.9841 / 3.70° (0.0647)** | 25.73 -> 27.44 -> 39.67 | +3.46 / +10.00 |
| `beads_ms` | Yes | 23.74 / 0.7994 / 19.56° | 24.49 / 0.8527 / 15.07° | **31.20 / 0.9199 / 9.76° (0.1703)** | 22.70 -> 18.53 -> 28.12 | +0.75 / +7.47 |
| `cd_ms` | Yes | 23.87 / 0.8604 / 23.56° | 24.85 / 0.8987 / 18.74° | **28.20 / 0.9245 / 9.97° (0.1741)** | 18.55 -> 19.44 -> 25.28 | +0.98 / +4.33 |
| `chart_and_stuffed_toy_ms` | Yes | 27.60 / 0.8705 / 11.89° | 31.48 / 0.9571 / 8.58° | **36.41 / 0.9690 / 6.41° (0.1118)** | 23.38 -> 27.46 -> 30.60 | +3.88 / +8.81 |
| `clay_ms` | Yes | 24.50 / 0.7429 / 17.06° | 25.08 / 0.7358 / 12.55° | **34.75 / 0.8644 / 6.65° (0.1160)** | 27.10 -> 18.19 -> 34.23 | +0.58 / +10.24 |
| `cloth_ms` | Yes | 27.96 / 0.8274 / 10.89° | 31.35 / 0.9163 / 7.50° | **36.09 / 0.9523 / 4.02° (0.0701)** | 19.45 -> 23.62 -> 28.89 | +3.38 / +8.13 |
| `egyptian_statue_ms` | Yes | 36.77 / 0.9426 / 24.14° | 39.25 / 0.9501 / 22.40° | **43.49 / 0.9872 / 13.11° (0.2288)** | 34.59 -> 32.67 -> 39.48 | +2.48 / +6.72 |
| `face_ms` | Yes | 31.56 / 0.8988 / 8.64° | 34.76 / 0.9601 / 9.09° | **43.69 / 0.9857 / 4.42° (0.0771)** | 25.52 -> 34.56 -> 38.19 | +3.21 / +12.14 |
| `fake_and_real_beers_ms` | Yes | 31.41 / 0.8429 / 3.97° | 34.63 / 0.9556 / 3.18° | **38.79 / 0.9796 / 1.67° (0.0291)** | 26.89 -> 33.48 -> 35.79 | +3.22 / +7.39 |
| `fake_and_real_food_ms` | Yes | 29.78 / 0.8728 / 19.20° | 34.85 / 0.9489 / 8.50° | **37.76 / 0.9597 / 7.01° (0.1223)** | 22.16 -> 29.22 -> 32.44 | +5.07 / +7.99 |
| `fake_and_real_lemon_slices_ms` | Yes | 35.65 / 0.9353 / 16.12° | 39.68 / 0.9763 / 8.75° | **40.79 / 0.9797 / 7.93° (0.1383)** | 30.24 -> 32.68 -> 33.89 | +4.03 / +5.14 |
| `watercolors_ms` *(identical to legacy forval)* | No | 28.34 / 0.8526 / 4.47° | 33.53 / 0.9684 / 2.68° | **36.33 / 0.9763 / 1.98° (0.0345)** | 23.91 -> 29.79 -> 31.72 | +5.18 / +7.99 |

### Completed 20-Model Ablation Sweep on Sealed `fortest` (400 Epochs Each, Zero GT, No TTFT)

![20-Model Depth & CAB Scaling Sweep](results/figures/sweep_20models_scaling.png)

| Model | Size (MiB) | `val_4` PSNR | `test_12` PSNR (`256×256`) | `test_11` PSNR (`256×256`) | `test_12` PSNR (`512×512`) | `SSIM` (`test_12`) | `SAM` (`test_12`) | 400 nm | 700 nm | Speed (`256²`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_4blocks` | 0.292 | 30.87 | 29.51 | 29.53 | 32.33 | 0.9225 | 11.84° | 28.84 | 23.58 | 320.0 FPS |
| `baseline_8blocks` | 0.538 | 32.37 | 31.00 | 30.91 | 33.69 | 0.9187 | 11.30° | 29.76 | 25.65 | 170.6 FPS |
| `baseline_12blocks` | 0.784 | 33.71 | 32.17 | 32.13 | 34.69 | 0.9258 | 10.37° | 29.81 | 27.23 | 109.6 FPS |
| `baseline_16blocks` | 1.029 | 34.08 | 32.64 | 32.66 | 35.08 | 0.9273 | 10.18° | 29.74 | 28.41 | 87.6 FPS |
| **`baseline_20blocks`** | **1.275** | **35.03** | **33.33** | **33.35** | **35.65** | **0.9357** | **9.72°** | **29.93** | **29.36** | 71.7–72.0 FPS *(50.7 init)* |
| `spatcab_4blocks` | 0.304 | 30.80 | 29.53 | 29.53 | 32.27 | 0.9216 | 11.86° | 28.99 | 23.59 | 247.7 FPS |
| `spatcab_8blocks` | 0.561 | 32.68 | 31.31 | 31.25 | 33.92 | 0.9208 | 11.02° | 29.76 | 25.98 | 128.0 FPS |
| `spatcab_12blocks` | 0.818 | 33.60 | 32.09 | 32.06 | 34.67 | 0.9257 | 10.46° | 29.54 | 27.14 | 96.9 FPS |
| `spatcab_16blocks` | 1.075 | 34.56 | 32.86 | 32.89 | 35.20 | 0.9317 | 10.06° | 29.68 | 28.49 | 73.2 FPS |
| `spatcab_20blocks` | 1.332 | 34.14 | 32.63 | 32.59 | 34.95 | 0.9227 | 10.51° | 29.45 | 28.41 | 59.2 FPS |
| `speccab_4blocks` | 0.293 | 31.09 | 29.72 | 29.64 | 32.51 | 0.9258 | 11.70° | 28.87 | 23.85 | 232.3 FPS |
| `speccab_8blocks` | 0.540 | 32.54 | 31.40 | 31.33 | 34.00 | 0.9236 | 10.87° | 29.48 | 25.95 | 146.8 FPS |
| **`speccab_12blocks`** | **0.786** | 33.89 | **32.45** | **32.43** | **34.94** | **0.9302** | **10.20°** | 29.58 | 27.70 | **100.0 FPS** |
| `speccab_16blocks` | 1.032 | 34.09 | 32.51 | 32.51 | 34.92 | 0.9296 | 10.19° | 29.76 | 28.00 | 75.6 FPS |
| **`speccab_20blocks`** | **1.279** | 34.65 | **33.05** | **33.09** | **35.34** | 0.9301 | **9.92°** | 29.85 | **29.06** | 60.3 FPS |
| `fullcab_4blocks` | 0.305 | 30.96 | 29.76 | 29.71 | 32.40 | 0.9218 | 11.81° | 28.76 | 23.75 | 232.3 FPS |
| `fullcab_8blocks` | 0.563 | 32.65 | 31.33 | 31.29 | 34.00 | 0.9236 | 10.94° | 29.24 | 25.65 | 120.5 FPS |
| `fullcab_12blocks` | 0.820 | 33.36 | 31.91 | 31.86 | 34.43 | 0.9200 | 10.68° | 29.73 | 27.06 | 81.6 FPS |
| `fullcab_16blocks` | 1.078 | 34.31 | 32.85 | 32.84 | 35.22 | 0.9298 | 10.03° | 29.72 | 28.36 | 64.6 FPS |
| **`fullcab_20blocks`** | **1.336** | **35.01** | **33.23** | **33.25** | **35.50** | **0.9345** | **9.83°** | 29.81 | **29.22** | 50.9 FPS |

Full CSV log: [`results/benchmarks/sweep_20models_fortest.csv`](results/benchmarks/sweep_20models_fortest.csv) & [`results/master_ablation_log.csv`](results/master_ablation_log.csv).

---

## 5. Post-Training Findings & Scientific Insights

### 5.1 Single-Camera vs. Dual-Camera & External SOTA Pareto Frontier

![Pareto Efficiency and Parameter Scaling](paper/figuras/fig_pareto_efficiency.png)

Audited PyTorch replications of **single-camera supervised LWHRN** (Yamawaki & Han, 2023) and **dual-camera self-supervised SIR-CNN** (`HRNet-W32`, Xie et al., 2022) on identical GPU hardware quantify both the physical advantage of an auxiliary RGB camera and the extreme parameter-latency Pareto shift achieved by DSLAnet 1.2:

| Method | Sensor / Regime | GT? | Params | Size | GMACs (`256²`) | Speed / Time | PSNR (dB) | SSIM | SAM (`deg` / `rad`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HSCNN* | Single-Cam Superv. | Yes | ~81.8M (est.) | 312 MB (dec.) | — | Feed-Fwd | 24.94 | 0.736 | 25.90° (0.452) |
| HyperReconNet* | Single-Cam Superv. | Yes | — | 581 MB (dec.) | — | Feed-Fwd | 25.18 | 0.825 | 19.02° (0.332) |
| DeepSSPrior* | Single-Cam Superv. | Yes | — | 341 MB (dec.) | — | Feed-Fwd | 25.48 | 0.825 | 18.56° (0.324) |
| Yamawaki LWHRN* | Single-Cam DFHM | Yes | ~11.0M (est.) | 42.0 MB (dec.) | 51.4 GFLOPs (`48²`) | Feed-Fwd | 27.44 | 0.830 | 17.30° (0.302) |
| **Yamawaki LWHRN† (Audited)** | Single-Cam DFHM (`20-Test`) | Yes | **11.16M** | **42.58 MiB** | **730.56** | Feed-Fwd | **24.72** (`28.20 val`) | **0.7765** | **18.82° (0.329)** |
| TwIST* (via Xie et al.) | Dual-Cam Iterative | Zero | — | — | — | Iterative | 24.98 | 0.814 | 9.19° |
| GAP-TV* (via Xie et al.) | Dual-Cam Iterative | Zero | — | — | — | Iterative | 26.13 | 0.839 | 8.71° |
| Meng et al.* (via Xie et al.) | Dual-Cam Plug-and-Play | Zero | — | — | — | ~1,800 s | 32.42 | 0.898 | 10.41° |
| $\lambda$-Net* (via Xie et al.) | Dual-Cam Adapted | Yes | — | — | — | Real-Time | 31.13 | 0.892 | 17.55° |
| HSCNN+* (via Xie et al.) | Dual-Cam Adapted | Yes | — | — | — | Real-Time | 33.10 | 0.905 | 11.82° |
| **Xie SIR-CNN† (Strat. i, Audited)** | Untrained 1,500st (`10-Test`) | Zero | 30.99M | 118.21 MiB | 176.79 | 208.3 s | **40.22** | **0.9708** | **5.38°** (0.094) |
| **Xie SIR-CNN† (Strat. ii+FT, Audited)** | Pretrained + 300st BN-Frz | Zero | 30.99M | 118.21 MiB | 176.79 | 41.3 s | 36.18 | 0.9247 | 5.89° (0.103) |
| **Xie SIR-CNN† (Strat. ii FF, Audited)** | CASSI-Only Feed-Fwd | Zero | 30.99M | 118.21 MiB | 176.79 | 0.06 s | 27.52 (`24.81 @ 512²`) | 0.7933 | 12.74° (0.222) |
| DSLAnet-1.1 (`E1.0`) | Dual-Cam ABAC (12B) | Zero | 197.3k | 0.753 MiB | 12.89 | 19.4 ms | 29.29 (`29.38 t11`) | 0.8622 | 14.11° (0.246) |
| **DSLAnet 1.2 (`speccab_4B`)** | Dual-Cam 1-Stage (4B) | Zero | **76.9k** | **0.293 MiB** | **5.10** | **4.3 ms** | 29.72 (`29.64 t11`) | 0.9258 | 11.70° (0.204) |
| **DSLAnet 1.2 (`E2_final_800ep`)** | Dual-Cam 3-Stage (12B) | Zero | **205.7k** | **0.785 MiB** | **13.95** | **10.3–11.8 ms** | **32.31** (`32.20 t11`) | **0.9236** | **10.30° (0.180)** |
| **DSLAnet 1.2 (`baseline_20B`)** | Dual-Cam 5-Stage (20B) | Zero | **334.2k** | **1.275 MiB** | **21.54** | **13.9–19.7 ms** | **33.33** (`33.35 t11`) | **0.9357** | **9.72° (0.170)** |
| **DSLAnet 1.2 + TTFT (200st)** | Dual-Cam Closed-Loop | Zero | **205.7k** | **0.785 MiB** | **13.95** | **10.26 s** | **37.32** (`37.41 t11`) | **0.9569** | **6.38° (0.111)** |

*\*Literature-reported values; †Audited PyTorch replications on identical RTX 4070 hardware. Canonical CAVE splits: Yamawaki 12/20, Xie 20/10, ours 16/4/12.*

Key competitive findings after training:
- **Dual-Camera vs. Single-Camera Gain:** `E2_final_800ep` improves over reported LWHRN by `+4.87 dB` and over audited 20-scene LWHRN by **`+7.59 dB`** (**`+8.61 dB`** with `baseline_20B`) while using **`54.3×` fewer parameters/MiB** (`0.785 vs 42.58 MiB`) and **`52.4×` fewer MACs** (`13.95 vs 730.56 GMACs`) with **zero ground truth**.
- **Common 10-Scene Unseen CAVE Roster (`balloons` through `fake_and_real_food`):** Eliminating split composition differences by isolating the identical 10 unseen CAVE scenes shared between Xie et al. and `test_11`:
  - **Instant Feed-Forward:** DSLAnet 1.2 (`E2_final_800ep`) reaches **`31.45 ± 5.07 dB`** (`0.9139 SSIM`, `11.22° SAM`), beating CASSI-only feed-forward SIR-CNN (`27.52 dB`) by **`+3.93 dB`** with **`150.7×` fewer parameters** (`205.7k vs 30.99M`) and **`12.7×` fewer MACs**.
  - **Closed-Loop Optimization:** DSLAnet 1.2 + 200-step TTFT reaches **`37.07 ± 4.93 dB`** (`0.9526 SSIM`, `6.67° SAM`) in **`10.26 s/scene`**, surpassing audited 300-step BN-frozen SIR-CNN fine-tuning (`36.18 dB`) by **`+0.89 dB`** in **`4×` less time**.
  - **Native Crop/Protocol Disclosure:** Shifting `watercolors_ms` from `v1_patch` `(153,191)` to SIR-CNN's centered `(128,128)` shifts `E2_final_800ep` by `+0.20 dB` (`33.53 -> 33.73 dB`, SAM `2.68° -> 2.58°`).

---

### 5.2 Measurement Noise Robustness & Analytical Multi-Stage GAP Semi-Convergence

![AWGN Noise Robustness and Semi-Convergence](paper/figuras/fig_noise_robustness.png)

Testing all 27 trained checkpoints across deterministic AWGN ($\text{SNR} \in \{\infty, 40, 30, 20, 10\}\text{ dB}$, $\text{seed}=1234$) injected simultaneously into $Y_{\mathrm{CASSI}}$ and $Y_{\mathrm{RGB}}$ on unseen full-frame `512×512 watercolors_ms` (4 non-overlapping `256×256` quadrants) uncovered two inverse-problem phenomena:

| Model (Blocks / Stages) | Clean ($\infty$ dB) | Light (40 dB SNR) | Moderate (30 dB SNR) | High (20 dB SNR) | Extreme (10 dB SNR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1.1 baseline_12B` (12 / 1) | 30.20 / 0.8396 / 10.62° | 30.09 / 0.8283 / 11.24° | 29.17 / 0.7487 / 14.58° | 24.50 / 0.4669 / 23.35° | 15.56 / 0.1573 / 38.47° |
| `v1.1 speccab_16B` (16 / 1) | 31.03 / 0.8740 / 9.59° | 30.95 / 0.8645 / 10.09° | 30.21 / 0.7914 / 12.69° | 25.55 / 0.5110 / 19.78° | 16.13 / 0.1827 / 33.21° |
| `v1.1 fullcab_20B` (20 / 1) | 29.78 / 0.8516 / 10.22° | 29.71 / 0.8434 / 10.69° | 29.16 / 0.7791 / 13.36° | 25.44 / 0.5072 / 20.17° | 16.62 / 0.1733 / 32.47° |
| **`v2 spatcab_4B` (4 / 1)** | 31.79 / 0.9503 / 7.04° | 31.78 / 0.9492 / 7.10° | 31.66 / 0.9389 / 7.54° | **30.64 / 0.8572 / 9.94°** | **26.00 / 0.5563 / 16.31°** |
| `v2 speccab_4B` (4 / 1) | 32.49 / 0.9573 / 6.75° | 32.47 / 0.9554 / 6.84° | 32.26 / **0.9392** / **7.48°** | 30.62 / 0.8226 / 10.34° | 24.67 / 0.4758 / 16.67° |
| `v2 speccab_8B` (8 / 2) | 33.81 / 0.9636 / 6.16° | 33.76 / 0.9607 / 6.36° | 33.33 / 0.9355 / 7.62° | 30.54 / 0.7772 / 11.92° | 23.29 / 0.4062 / 19.99° |
| `v2 speccab_12B` (12 / 3) | 34.56 / 0.9677 / 5.79° | 34.48 / 0.9634 / 6.11° | **33.77** / 0.9288 / 7.91° | 29.98 / 0.7361 / 12.92° | 21.97 / 0.3557 / 21.39° |
| `v2 E2_final_800ep` (12 / 3) | **34.75** / 0.9659 / **5.61°** | **34.60** / 0.9589 / 6.15° | 33.46 / 0.9055 / 8.57° | 28.46 / 0.6564 / 14.48° | 19.85 / 0.2780 / 24.36° |
| `v2 baseline_20B` (20 / 5) | 34.39 / **0.9712** / 5.63° | 34.26 / **0.9646** / 6.13° | 33.25 / 0.9141 / 8.52° | 28.64 / 0.6777 / 14.39° | 20.28 / 0.3033 / 24.05° |
| `v2 fullcab_20B` (20 / 5) | 34.42 / 0.9701 / 5.85° | 34.28 / 0.9631 / 6.36° | 33.22 / 0.9101 / 8.75° | 28.49 / 0.6668 / 14.58° | 20.05 / 0.2953 / 24.40° |

*Values format: `PSNR (dB) / SSIM / SAM (deg)`. Full 27-model CSV: [`paper/Auxiliares/noise_ablation_v2.csv`](paper/Auxiliares/noise_ablation_v2.csv).*

1. **Up to `+9.38 dB` Extreme-Noise Advantage:** `v2 spatcab_4B` (`0.304 MiB`) achieves **`26.00 dB`** at 10 dB SNR versus `16.62 dB` for the strongest DSLAnet-1.1 baseline (`fullcab_20B`) thanks to bounded `tanh` FiLM modulation, `ste_clamp01`, and BN-free LayerScale stabilization.
2. **Stage-Depth Semi-Convergence Crossover (Analytical & Empirical):** Since binary coded mask $M \in \{0,1\}^{H\times W}$ satisfies $M^2 = M$, the normal operator diagonalizes identically as $\Phi\Phi^\top = \mathrm{diag}(\phi)$. Each GAP feedback stage applies a strict range-space contraction $\mathbf{P}_\Phi = \Phi^\top \mathbf{D}_\phi^{-1}\Phi$ ($\|\mathbf{P}_\Phi\|_2 < 1$) on clean data, boosting 4-family mean `20B` PSNR by **`+2.23 dB`** over `4B` (`34.25` vs. `32.02 dB`). Under AWGN $\eta_{\mathrm{C}} \sim \mathcal{N}(0, \sigma_{\mathrm{C}}^2 \mathbf{I})$, however, each stage injects $\sigma_{\mathrm{C}}^2 \sum_{\phi > 0} \phi(y,x)^{-1}$ unregularized noise energy into latent features—so single-stage `4B` models retain a **`+5.20 dB` mean margin** over 5-stage `20B` models at 10 dB SNR (`25.16` vs. `19.96 dB`).
3. **Negligible Random-Seed Variance:** Multi-seed AWGN verification (`seeds 1234–1236`, [`paper/Auxiliares/calibration_mismatch_probe.json`](paper/Auxiliares/calibration_mismatch_probe.json)) confirms `< 0.02 dB` variance (`E2`: global `28.11 ± 0.01 dB` / `19.50 ± 0.002 dB` at 20 / 10 dB; `spatcab_4B`: `30.40 ± 0.01 dB` / `25.70 ± 0.01 dB`).

---

### 5.3 Optical Calibration Mismatch Asymmetry (Radiometric vs. Geometric)

Hardware perturbation tests on unseen `watercolors_ms` quadrants (`paper/Auxiliares/probe_calibration_mismatch.py`) demonstrate a decisive engineering sensitivity asymmetry:

| Perturbation Applied at Inference | `E2_final_800ep` (Quad Mean PSNR / SAM) | `E2` $\Delta$PSNR | `spatcab_4blocks` (Quad Mean PSNR / SAM) | `spatcab_4B` $\Delta$PSNR |
| :--- | :---: | :---: | :---: | :---: |
| **Nominal Calibrated (`R`, aligned)** | `34.75 dB / 5.61°` | — | `31.79 dB / 7.04°` | — |
| **CRF Multiplicative Gain (`±1%`)** | `34.73 dB / 5.62°` | `-0.02 dB` | `31.78 dB / 7.04°` | `-0.01 dB` |
| **CRF Multiplicative Gain (`±3%`)** | `34.66 dB / 5.64°` | `-0.09 dB` | `31.76 dB / 7.05°` | `-0.03 dB` |
| **CRF Multiplicative Gain (`±5%`)** | `34.57 dB / 5.68°` | **`-0.18 dB`** | `31.72 dB / 7.06°` | **`-0.07 dB`** |
| **1-Pixel Horizontal `Y_RGB` Shift** | `28.59 dB / 6.74°` | **`-6.16 dB`** | `28.56 dB / 7.25°` | **`-3.23 dB`** |

**Hardware Takeaway:** DSLAnet 1.2 tolerates moderate spectral CRF calibration drift (`±5%` loses `< 0.18 dB`), whereas sub-pixel beamsplitter spatial alignment between the CASSI and RGB sensors is critical (`1 px` horizontal shift costs `-6.16 dB` on 3-stage `E2`).

---

### 5.4 20-Model Validation Convergence, Pointwise Spectral Signatures & Deployment Guide

![20-Model Validation Convergence](paper/figuras/fig_convergence_20models.png)

- **Monotonic Convergence Without Collapse:** Every DSLAnet 1.2 architecture (`4–20` blocks, `0.292–1.336 MiB`) converges smoothly without late-epoch instability, surpassing DSLAnet-1.1 (`32.00 dB` in-sample on legacy `val_4`) on strictly unseen `val_4` (`35.03 dB` for `baseline_20blocks`).
- **`SpecCABFast` Verified CPU Speedup:** Benchmarking `1 × 31 × 256 × 256` FP32 tensors on `Intel Core Ultra 5 125H` (`PyTorch 2.9.1+cpu`, 8 threads, [`paper/Auxiliares/benchmark_speccab_cpu.py`](paper/Auxiliares/benchmark_speccab_cpu.py)) cuts runtime from `51.40 ± 2.87 ms` (`Conv3d`) to **`4.20 ± 0.98 ms`** (**`12.24×` speedup**, $\max|\Delta| = 2.38 \times 10^{-7}$).

![Pointwise Spectral Signatures](paper/figuras/fig_spectral_signatures.png)

- **Pointwise Spectral Signatures (`watercolors_ms`, `v1_patch (153,191)`):** Under canonical 200-step zero-GT TTFT (`lr = 1e-4 -> 1e-5`), patch quality progresses from `28.34 dB / 4.47°` (`v1.1`) → `33.53 dB / 2.68°` (`E2` instant) → **`36.33 dB / 1.98°` (`0.9763 SSIM`, `TTFT-200`)**, reducing local SAM monotonically across all five pigments `P1–P5` (`1.77°`, `2.67°`, `7.12°`, `1.67°`, `2.45°`) and removing `v1.1`'s sawtooth artifacts.

![Unseen Qualitative 400/550/700 nm Reconstructions](paper/figuras/fig_visual_comparison.png)

- **Unseen `400 / 550 / 700 nm` Recovery & Hard Physical Regimes:**
  - Zero-GT TTFT eliminates coded-mask striping and boosts the weak silicon CRF `700 nm` edge (`R_R(700 nm) = 0.0135`) by **`+13.94 dB`** on `balloons_ms` (`25.73 -> 39.67 dB`) and **`+10.28 dB`** on `fake_and_real_food_ms` (`22.16 -> 32.44 dB`).
  - Specular high-frequency targets (`beads_ms`: `24.49 -> 31.20 dB`, `cd_ms`: `24.85 -> 28.20 dB`, `clay_ms`: `25.08 -> 34.75 dB`) benefit strongly from TTFT yet remain harder than smooth surfaces (`face_ms`: `43.69 dB`), while dark backgrounds (`egyptian_statue_ms`: `43.49 dB / 0.9872 SSIM`) yield an elevated whole-frame `13.11°` SAM floor due to near-zero norm denominator sensitivity.

#### Recommended Checkpoint Selection Matrix

| Deployment Regime | Recommended Checkpoint | Size | Speed | Why |
| :--- | :--- | :---: | :---: | :--- |
| **Ultra-Light Edge / Severe Noise (`<= 20 dB SNR`)** | `spatcab_4blocks` | `0.304 MiB` | `247.7 FPS` (`4.0 ms`) | Best extreme-noise immunity (`26.00 dB @ 10 dB`) without GAP noise amplification |
| **Balanced Real-Time + Optional TTFT (Flagship)** | `E2_final_800ep` / `speccab_12blocks` | `0.785 MiB` | `85–100 FPS` (`10–12 ms`) | Best instant accuracy-speed balance (`32.31–32.45 dB`) and `37.32 dB` in `10.26 s` TTFT |
| **Maximum Instant Clean Fidelity (`>= 30 dB SNR`)** | `baseline_20blocks` | `1.275 MiB` | `71.7–72.0 FPS` (`13.9 ms`) | Peak instant PSNR (`33.33 dB` at `256²`, `35.65 dB` at `512²`) via 5 GAP stages |

---

## 6. Convergence & Remote Monitoring Telemetry

### 800-Epoch Convergence (`E2_final_800ep`, `0.785 MiB`)
![Training Curves 800 Epochs](results/figures/training_curves_800ep.png)

### Remote `2x4` Visual Dashboard Standard (`utils/dashboard.py`, every 20 epochs)
Every future run logs per-epoch `trainlog.csv` (`Epoch, Train_Loss, Val_PSNR_dB, Val_SSIM, Val_SAM_rad, Learning_Rate, Epoch_Time_s, Estimated_Time_Remaining`), saves `2x4` diagnostic dashboards every **20 epochs**, archives weights every **50 epochs**, and optionally commits/pushes to GitHub every **20 epochs**:

![Sample Dashboard Preview](results/figures/sample_dashboard_preview.png)

---

## 7. Repository Structure & Execution Commands

```text
DSLAnet-1.2/
├── models/
│   ├── __init__.py
│   └── dslanet_v2.py             # DSLAnetV2 (<1.34 MiB, Mask-Demix, Multi-Stage Feedback, Prism Dilation, BN-free)
├── utils/
│   ├── __init__.py
│   ├── physics_v2.py             # Vectorized CASSiPhysicsV2 & balanced self-supervised physics losses
│   ├── dataset_v2.py             # Leak-free train_16 / val_4 / test_12 / test_11 CAVE loaders
│   ├── metrics_v2.py             # FP32 PSNR, SSIM, SAM (deg & rad), latency profiler
│   ├── logger.py                 # 8-column per-epoch CSVLogger (trainlog.csv, DD:HH:MM:SS ETA)
│   └── dashboard.py              # Headless 2x4 VisualDashboardGenerator (saved every 20 epochs)
├── paper/
│   ├── paper_dslanet.pdf         # Camera-ready IEEE conference PDF (13 pp., 9.6/10 peer-reviewed)
│   ├── paper_dslanet.tex         # Full LaTeX manuscript source (IEEEtran)
│   ├── figuras/                  # High-resolution publication PNGs (architecture, Pareto, noise, spectra, visuals)
│   ├── fuentes/referencias.bib   # Verified 45-entry BibTeX database
│   ├── auditoria/                # Citation audit summary (42 VERDE / 0 AMARILLO / 0 ROJO / 0 AZUL)
│   └── Auxiliares/               # Standalone CPU probes, noise/calibration JSONs, and figure scripts
├── plan/
│   ├── IMPLEMENTATION_PLAN.md    # Architecture, telemetry contract & queued depth-sweep roadmap
│   ├── ABLATION_FORENSICS_REPORT.md
│   └── VISUAL_GALLERY.md
├── onnx/
│   ├── dslanet_v2_fullcab_12blocks.onnx  # Opset-17 Netron graph (residual CAB + per-4 stages)
│   └── dslanet_v2_E2_final_800ep.onnx    # Exported graph from verified E2_final_800ep weights
├── results/
│   ├── E2_final_800ep/           # Verified 12-block winner (0.785 MiB, best_model.pth, config, summary, history)
│   ├── benchmarks/               # Verified JSON & CSV evaluation tables (val_4, test_12, test_11, TTFT)
│   └── figures/                  # High-res English diagnostic & comparison PNGs
├── tests/
│   └── test_suite.py             # 9-test verification suite (physics, 20-model sizes, ONNX, logger, splits)
├── train.py                      # Self-supervised trainer with telemetry, master_ablation_log & --dry_run
├── evaluate.py                   # FP32 benchmark & per-band evaluator
├── refine_ttft.py                # Closed-loop zero-GT Test-Time Fine-Tuning
├── export_onnx.py                # Exports self-contained ONNX models for Netron inspection
├── plot_summary.py               # Reproduces all English figures & per-scene CSV
└── orchestrator.ps1              # 20-model ablation sweep (4 variants x 5 depths x 400ep) with auto-resume
```

### Verification & Evaluation Commands

```powershell
# 1. Run full unit verification suite (zero GPU training triggered)
C:\CODE2026\.venv\Scripts\python.exe -B -m unittest tests/test_suite.py -v

# 2. Fast synthetic smoke test (tests forward, backward, trainlog.csv, dashboard, checkpoint)
C:\CODE2026\.venv\Scripts\python.exe -B train.py --exp_name _dryrun --dry_run

# 3. Evaluate verified E2_final_800ep checkpoint on strictly unseen test_11 (or test_12)
C:\CODE2026\.venv\Scripts\python.exe -B evaluate.py `
  --exp_name E2_final_800ep_check `
  --ckpt results/E2_final_800ep/weights/best_model.pth `
  --config_json results/E2_final_800ep/config.json `
  --split test_11 --eval_mode v1_patch

# 4. Run optional closed-loop TTFT refinement (zero GT, 200 steps)
C:\CODE2026\.venv\Scripts\python.exe -B refine_ttft.py `
  --ckpt results/E2_final_800ep/weights/best_model.pth `
  --config_json results/E2_final_800ep/config.json `
  --split test_12 --eval_mode v1_patch --lr 1e-4 --lambda_rgb 2.0 --lambda_curv 0.0 --steps 200
```
