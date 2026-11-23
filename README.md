# DSLAnet 1.2 (v2.0 Architecture) — Self-Supervised Dual-Spectral CASSI Reconstruction

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Model Size](https://img.shields.io/badge/FP32%20Model%20Size-0.785%20MB%20(%3C%201.5%20MB)-059669)](#3-model-footprint--depth-scaling-all-variants--15-mb-fp32)
[![Supervision](https://img.shields.io/badge/Training%20Loss-100%25%20Self--Supervised%20(Zero%20GT)-2563eb)](#2-physical-acquisition-model--self-supervised-loss)
[![Dataset](https://img.shields.io/badge/Dataset-CAVE%2031%20Bands%20(400--700%20nm)-7c3aed)](#4-leak-free-dataset-protocol--benchmark-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#)

Ultra-lightweight (**205,667 parameters / 0.7846 MB in FP32**, **85–103 FPS**) **100% self-supervised** network for snapshot hyperspectral imaging (HSI) from synchronized Dual-Camera Coded Aperture Snapshot Spectral Imaging (**CASSI + RGB**) measurements.

Developed as the evolution of [`DSLAnet-1.1`](https://github.com/GustavoVera17/DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network), **DSLAnet 1.2** introduces the validated **v2.0 architecture**, fixes critical loss/data/physics bugs, adds real-time remote training telemetry (`trainlog.csv` every epoch, `2x4` dashboards every 20 epochs, checkpoints every 50 epochs, optional automated GitHub sync), and provides optional zero-GT Test-Time Fine-Tuning (`TTFT`).

> **Headline Out-of-Sample Gains on Sealed `fortest` (12 Unseen `256x256` Scenes, Zero GT in Training or TTFT):**
> - **Instant Inference (`11.75 ms`, `85.1 FPS`):** `+3.02 dB` PSNR (`29.29 dB -> 32.31 dB`), `SSIM 0.8622 -> 0.9236`, `SAM 14.11 deg -> 10.30 deg (0.1798 rad)`.
> - **Full `512x512` Quadrants (`test_12` / `test_11`):** `34.86 dB` (`SSIM 0.9383`) / `34.87 dB` (`SSIM 0.9358`) at ~96–100 FPS.
> - **Closed-Loop Self-Supervised TTFT (`200 steps`, `10.26 s/scene`, Zero GT):** **`37.32 dB` PSNR** (`+8.03 dB` over v1.1), **`0.9569` SSIM**, **`6.38 deg` (`0.1114 rad`) SAM**, and **`+8.17 dB`** recovery at the difficult **`700 nm`** edge (`25.02 dB -> 33.19 dB`).

---

## Quick Navigation for Remote Review

- **Master Plan & Queued Sweep Roadmap:** [`plan/IMPLEMENTATION_PLAN.md`](plan/IMPLEMENTATION_PLAN.md)
- **Complete Forensic Diagnosis & Ablation Study:** [`plan/ABLATION_FORENSICS_REPORT.md`](plan/ABLATION_FORENSICS_REPORT.md)
- **High-Resolution Visual Figure Gallery:** [`plan/VISUAL_GALLERY.md`](plan/VISUAL_GALLERY.md)
- **Verified Pre-Trained Weights (`0.785 MB`, 800 ep):** [`results/E2_final_800ep/weights/best_model.pth`](results/E2_final_800ep/weights/best_model.pth)
- **Benchmark CSVs & Per-Scene Breakdown:** [`results/benchmarks/fortest_master_comparison.csv`](results/benchmarks/fortest_master_comparison.csv) | [`results/benchmarks/fortest_per_scene_12.csv`](results/benchmarks/fortest_per_scene_12.csv)

---

## 1. Visual Highlights

### Progressive Gains Across Optimization Stages (`fortest`, 12 Scenes)
![Ablation Progression](results/figures/ablation_progression.png)

### Spectral Quality from `400 nm` to `700 nm` & Qualitative Band Comparison
![Spectral PSNR by Wavelength](results/figures/psnr_by_wavelength.png)

![Visual Comparison](results/figures/visual_comparison.png)

---

## 2. Physical Acquisition Model & Self-Supervised Loss

Let $\mathcal{X} \in [0, 1]^{B \times 31 \times H \times W}$ be the latent 31-band hyperspectral reflectance cube ($400\text{--}700\text{ nm}$ at $10\text{ nm}$ steps), $M \in \{0, 1\}^{1 \times 1 \times H \times W}$ be the binary coded aperture mask, and $\mathbf{R} \in \mathbb{R}^{3 \times 31}$ be the calibrated RGB camera spectral response function (CRF):

$$Y_{\text{CASSI}}(y, x) = \sum_{\lambda=0}^{30} M(y, x - d_\lambda) \, \mathcal{X}(\lambda, y, x - d_\lambda), \qquad Y_{\text{RGB}}(y, x) = \sum_{\lambda=0}^{30} \mathbf{R}_{c,\lambda} \, \mathcal{X}(\lambda, y, x)$$

During both **pre-training (`train.py`)** and **closed-loop TTFT (`refine_ttft.py`)**, the network prediction $\hat{\mathcal{X}} = \text{clip}_{[0,1]}^{\text{STE}}(f_\theta(Y_{\text{CASSI}}, Y_{\text{RGB}}))$ is supervised **exclusively** through known physical forward projections (zero ground-truth access):

$$\mathcal{L}_{\text{self}}(\hat{\mathcal{X}}) = \mathcal{L}_{\text{MSE}}\!\left(\frac{\Phi(\hat{\mathcal{X}})}{\bar{\phi}}, \frac{Y_{\text{CASSI}}}{\bar{\phi}}\right) + \lambda_{\text{RGB}} \, \mathcal{L}_{\text{MSE}}\!\left(\mathbf{R}\hat{\mathcal{X}}, Y_{\text{RGB}}\right) + \lambda_{\text{curv}} \, \mathcal{L}_{\text{curv}}(\hat{\mathcal{X}})$$

where $\bar{\phi}$ normalizes the 31-band prism energy scale against RGB (`~16x` raw amplitude imbalance fixed in v2.0), $\lambda_{\text{RGB}} = 2.0$, artificial first-order smoothing ($\lambda_{\text{smooth}}$) is removed (`0.0`), and a mild second-order spectral hinge $\mathcal{L}_{\text{curv}}$ suppresses high-frequency spectral jitter without flattening real peaks.

### Architecture Diagram (`DSLAnetV2`)

```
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

## 3. Model Footprint & 20-Model Depth/CAB Scaling (`4 Variants x 5 Depths`)

All 20 `DSLAnet 1.2` sweep variants (`use_cab_residual=True, stage_mode="per_4"`) remain strictly under `1.34 MB` in FP32:

| Blocks | Stages | `baseline` | `spatcab` | `speccab` | `fullcab` | `< 1.5 MB` Limit |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 blocks** | 1 | 76,673 (`0.2925 MB`) | 79,681 (`0.3040 MB`) | 76,869 (`0.2932 MB`) | 79,877 (`0.3047 MB`) | Pass |
| **8 blocks** | 2 | 141,062 (`0.5381 MB`) | 147,078 (`0.5611 MB`) | 141,454 (`0.5396 MB`) | 147,470 (`0.5626 MB`) | Pass |
| **12 blocks** | 3 | 205,451 (`0.7837 MB`) | 214,475 (`0.8182 MB`) | 206,039 (`0.7860 MB`) | 215,063 (`0.8204 MB`) | Pass |
| **16 blocks** | 4 | 269,840 (`1.0294 MB`) | 281,872 (`1.0753 MB`) | 270,624 (`1.0323 MB`) | 282,656 (`1.0782 MB`) | Pass |
| **20 blocks** | 5 | 334,229 (`1.2750 MB`) | 349,269 (`1.3324 MB`) | 335,209 (`1.2787 MB`) | 350,249 (`1.3361 MB`) | Pass |

*(Baseline `DSLAnet-1.1` spanned `0.2788–1.2265 MB`, while verified 12-block winner `E2_final_800ep` uses `205,667` params = `0.7846 MB`.)*

> By comparison, single-scene deep image prior / iterative methods such as **Xie et al. (2022) `HRNet-W32`** require **118.2 MB** (`~150x` larger) and slow iterative optimization for every image, whereas **DSLAnet 1.2** reconstructs in **`0.785 MB`** at **`85–103 FPS`** instantaneously, with optional 50–200 step closed-loop TTFT for near-ground-truth accuracy.

---

## 4. Leak-Free Dataset Protocol & Benchmark Results

### Dataset Integrity Discovery & Split (`CAVE_Raw`)
- Audit proved `forval/watercolors_ms` in the original CAVE layout is byte-identical (`31/31` PNGs) to `fortest/watercolors_ms`.
- `train_16` / `val_4` splits `fortrain` cleanly (`val_4 = ["feathers_ms", "flowers_ms", "oil_painting_ms", "superballs_ms"]`, 16 non-overlapping quadrants), keeping `fortest` strictly sealed (`test_12`: all 12 scenes; `test_11`: strictly unseen excluding `watercolors_ms`).

### Headline Summary on Sealed `fortest`

| Model / Inference Mode | Split / Eval | Params | Size (MB) | Speed | PSNR (dB) | SSIM | SAM (deg / rad) | 400 nm | 550 nm | 700 nm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DSLAnet-1.1` (`E1.0_v1_baseline`) | `test_12 / v1_patch` | 197,304 | 0.7527 | 19.44 ms (51.4 FPS) | 29.29 | 0.8622 | 14.11° (0.2462) | 28.19 | 33.03 | 25.02 |
| `DSLAnet 1.2` Phase 1 (`E1.4`, 0 extra params) | `test_12 / v1_patch` | 197,304 | 0.7527 | 8.29 ms (120.7 FPS) | 29.68 | 0.8917 | 12.39° (0.2163) | 27.80 | 34.81 | 23.86 |
| **`DSLAnet 1.2` Instant (`E2_final_800ep`)** | `test_12 / v1_patch` | **205,667** | **0.7846** | **11.75 ms (85.1 FPS)** | **32.31** | **0.9236** | **10.30° (0.1798)** | **29.71** | **39.21** | **27.26** |
| **`DSLAnet 1.2` Instant (`E2_final_800ep`)** | `test_11 / v1_patch` | **205,667** | **0.7846** | **10.34 ms (96.7 FPS)** | **32.20** | **0.9195** | **10.99° (0.1919)** | **29.33** | **39.76** | **27.03** |
| **`DSLAnet 1.2` Full-Scene (`512x512`)** | `test_12 / quadrants` | **205,667** | **0.7846** | **10.41 ms (96.1 FPS)** | **34.86** | **0.9383** | **12.84° (0.2241)** | **31.05** | **41.63** | **29.81** |
| **`DSLAnet 1.2` Full-Scene (`512x512`)** | `test_11 / quadrants` | **205,667** | **0.7846** | **9.99 ms (100.1 FPS)** | **34.87** | **0.9358** | **13.50° (0.2356)** | **30.85** | **42.12** | **29.59** |
| `DSLAnet 1.2 + TTFT` (50 steps, Zero GT) | `test_12 / v1_patch` | 205,667 | 0.7846 | 2.56 s/scene | 36.43 | 0.9510 | 7.24° (0.1264) | 34.72 | 41.77 | 32.45 |
| `DSLAnet 1.2 + TTFT` (100 steps, Zero GT) | `test_12 / v1_patch` | 205,667 | 0.7846 | 5.13 s/scene | 37.03 | 0.9550 | 6.64° (0.1159) | 35.24 | 42.27 | 32.97 |
| **`DSLAnet 1.2 + TTFT` (200 steps, Zero GT)** | **`test_12 / v1_patch`** | **205,667** | **0.7846** | **10.26 s/scene** | **37.32** | **0.9569** | **6.38° (0.1114)** | **35.57** | **42.43** | **33.19** |
| **`DSLAnet 1.2 + TTFT` (200 steps, Zero GT)** | **`test_11 / v1_patch`** | **205,667** | **0.7846** | **~10.26 s/scene** | **37.41** | **0.9551** | **6.78° (0.1183)** | **35.68** | **42.64** | **33.33** |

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
| `watercolors_ms` *(identical to forval)* | No | 28.34 / 0.8526 / 4.47° | 33.53 / 0.9684 / 2.68° | **36.33 / 0.9763 / 1.98° (0.0345)** | 23.91 -> 29.79 -> 31.72 | +5.18 / +7.99 |

### Completed 20-Model Ablation Sweep on Sealed `fortest` (400 Epochs Each, Zero GT, No TTFT)

![20-Model Depth & CAB Scaling Sweep](results/figures/sweep_20models_scaling.png)

| Model | Size (MB) | `val_4` PSNR | `test_12` PSNR (`256×256`) | `test_11` PSNR (`256×256`) | `test_12` PSNR (`512×512`) | `SSIM` (`test_12`) | `SAM` (`test_12`) | 400 nm | 700 nm | Speed (`test_12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_4blocks` | 0.292 | 30.87 | 29.51 | 29.53 | 32.33 | 0.9225 | 11.84° | 28.84 | 23.58 | 320.0 FPS |
| `baseline_8blocks` | 0.538 | 32.37 | 31.00 | 30.91 | 33.69 | 0.9187 | 11.30° | 29.76 | 25.65 | 170.6 FPS |
| `baseline_12blocks` | 0.784 | 33.71 | 32.17 | 32.13 | 34.69 | 0.9258 | 10.37° | 29.81 | 27.23 | 109.6 FPS |
| `baseline_16blocks` | 1.029 | 34.08 | 32.64 | 32.66 | 35.08 | 0.9273 | 10.18° | 29.74 | 28.41 | 87.6 FPS |
| **`baseline_20blocks`** | **1.275** | **35.03** | **33.33** | **33.35** | **35.65** | **0.9357** | **9.72°** | **29.93** | **29.36** | 50.7 FPS |
| `spatcab_4blocks` | 0.304 | 30.80 | 29.53 | 29.53 | 32.27 | 0.9216 | 11.86° | 28.99 | 23.59 | 247.7 FPS |
| `spatcab_8blocks` | 0.561 | 32.68 | 31.31 | 31.25 | 33.92 | 0.9208 | 11.02° | 29.76 | 25.98 | 128.0 FPS |
| `spatcab_12blocks` | 0.818 | 33.60 | 32.09 | 32.06 | 34.67 | 0.9257 | 10.46° | 29.54 | 27.14 | 96.9 FPS |
| `spatcab_16blocks` | 1.075 | 34.56 | 32.86 | 32.89 | 35.20 | 0.9317 | 10.06° | 29.68 | 28.49 | 73.2 FPS |
| `spatcab_20blocks` | 1.332 | 34.14 | 32.63 | 32.59 | 34.95 | 0.9227 | 10.51° | 29.45 | 28.41 | 59.2 FPS |
| `speccab_4blocks` | 0.293 | 31.09 | 29.72 | 29.64 | 32.51 | 0.9258 | 11.70° | 28.87 | 23.85 | 232.3 FPS |
| `speccab_8blocks` | 0.540 | 32.54 | 31.40 | 31.33 | 34.00 | 0.9236 | 10.87° | 29.48 | 25.95 | 146.8 FPS |
| `speccab_12blocks` | 0.786 | 33.89 | 32.45 | 32.43 | 34.94 | 0.9302 | 10.20° | 29.58 | 27.70 | 100.0 FPS |
| `speccab_16blocks` | 1.032 | 34.09 | 32.51 | 32.51 | 34.92 | 0.9296 | 10.19° | 29.76 | 28.00 | 75.6 FPS |
| **`speccab_20blocks`** | **1.279** | 34.65 | **33.05** | **33.09** | **35.34** | 0.9301 | **9.92°** | 29.85 | **29.06** | 60.3 FPS |
| `fullcab_4blocks` | 0.305 | 30.96 | 29.76 | 29.71 | 32.40 | 0.9218 | 11.81° | 28.76 | 23.75 | 232.3 FPS |
| `fullcab_8blocks` | 0.563 | 32.65 | 31.33 | 31.29 | 34.00 | 0.9236 | 10.94° | 29.24 | 25.65 | 120.5 FPS |
| `fullcab_12blocks` | 0.820 | 33.36 | 31.91 | 31.86 | 34.43 | 0.9200 | 10.68° | 29.73 | 27.06 | 81.6 FPS |
| `fullcab_16blocks` | 1.078 | 34.31 | 32.85 | 32.84 | 35.22 | 0.9298 | 10.03° | 29.72 | 28.36 | 64.6 FPS |
| **`fullcab_20blocks`** | **1.336** | **35.01** | **33.23** | **33.25** | **35.50** | **0.9345** | **9.83°** | 29.81 | **29.22** | 50.9 FPS |

Full CSV log: [`results/benchmarks/sweep_20models_fortest.csv`](results/benchmarks/sweep_20models_fortest.csv) & [`results/master_ablation_log.csv`](results/master_ablation_log.csv).

---

## 5. Convergence & Remote Monitoring Telemetry

### 800-Epoch Convergence (`E2_final_800ep`, `0.785 MB`)
![Training Curves 800 Epochs](results/figures/training_curves_800ep.png)

### Remote `2x4` Visual Dashboard Standard (`utils/dashboard.py`, every 20 epochs)
Every future run logs per-epoch `trainlog.csv` (`Epoch, Train_Loss, Val_PSNR_dB, Val_SSIM, Val_SAM_rad, Learning_Rate, Epoch_Time_s, Estimated_Time_Remaining`), saves `2x4` diagnostic dashboards every **20 epochs**, archives weights every **50 epochs**, and optionally commits/pushes to GitHub every **20 epochs**:

![Sample Dashboard Preview](results/figures/sample_dashboard_preview.png)

---

## 6. Repository Structure & Execution Commands

```text
DSLAnet-1.2/
├── models/
│   ├── __init__.py
│   └── dslanet_v2.py             # DSLAnetV2 (<1.5 MB, Mask-Demix, Multi-Stage Feedback, Prism Dilation, BN-free)
├── utils/
│   ├── __init__.py
│   ├── physics_v2.py             # Vectorized CASSiPhysicsV2 & balanced self-supervised physics losses
│   ├── dataset_v2.py             # Leak-free train_16 / val_4 / test_12 / test_11 CAVE loaders
│   ├── metrics_v2.py             # FP32 PSNR, SSIM, SAM (deg & rad), latency profiler
│   ├── logger.py                 # 8-column per-epoch CSVLogger (trainlog.csv, DD:HH:MM:SS ETA)
│   └── dashboard.py              # Headless 2x4 VisualDashboardGenerator (saved every 20 epochs)
├── plan/
│   ├── IMPLEMENTATION_PLAN.md    # Architecture, telemetry contract & queued depth-sweep roadmap
│   ├── ABLATION_FORENSICS_REPORT.md
│   └── VISUAL_GALLERY.md
├── onnx/
│   ├── dslanet_v2_fullcab_12blocks.onnx  # Opset-17 Netron graph (residual CAB + per-4 stages)
│   └── dslanet_v2_E2_final_800ep.onnx    # Exported graph from verified E2_final_800ep weights
├── results/
│   ├── E2_final_800ep/           # Verified 12-block winner (0.785 MB, best_model.pth, config, summary, history)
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
