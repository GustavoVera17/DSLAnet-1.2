# Forensic Diagnosis & Complete Ablation Report (`DSLAnet-1.1` -> `DSLAnet 2.0`)

This report documents every verified failure mode discovered in `DSLAnet-1.1` and quantifies the step-by-step causal impact of each fix on both internal validation (`val_4`) and the sealed `fortest` benchmark (`12` scenes & strictly unseen `11` scenes).

---

## 1. Root Causes Diagnosed in `DSLAnet-1.1`

1. **Frozen Training Patches & Validation Leak:**
   - `DSLAnet-1.1` fixed `np.random.RandomState(idx)`, recycling the exact same 200 static crops across 400 epochs with zero geometric augmentation, causing severe overfitting in deeper models (`16–20` blocks).
   - `forval/watercolors_ms` was byte-for-byte identical to `fortest/watercolors_ms`, and evaluating only 1 patch masked a nearly `3x` generalization gap in spectral angle (`SAM`: `4.66°` on `forval` vs `14.11°` on `fortest`).
2. **Scale Imbalance, Over-Smoothing, and FP16 Instability:**
   - `lambda_smooth = 0.5` accounted for ~38–44% of total loss at epoch 400, flattening genuine spectral peaks.
   - `cassi_real` (`mean ~4.76`) vs `rgb_real` (`mean ~0.29`) caused `loss_cassi` to dominate `loss_rgb` by ~65x in MSE, while annealed `lambda_color` (`20.0 -> 1.0`) starved color consistency (<1% of loss by epoch 400).
   - Physics forward operators ran inside FP16 `autocast` without gradient clipping.
3. **Physical Range & Architectural Blind Spots:**
   - Unbounded outputs allowed negative reflectances down to `-0.6130` and overshoots to `+1.6304` on `fortest`, warping spectral vectors.
   - The trunk never saw the coded aperture mask `mask` explicitly, relied solely on single-scale `3x3` convolutions (too narrow for the `31`-pixel horizontal prism dispersion), used `BatchNorm2d` (incompatible with `batch_size=1` inference adaptation), and had no intermediate physics residual feedback.

---

## 2. Internal Validation Ablation (`val_4`, 4 Unseen Quadrants x 4 Scenes = 16 Patches)

| Experiment | Arch / Blocks | Params | FP32 MB | Best Ep | Val PSNR (dB) | Val SSIM | Val SAM (deg) | 400 nm | 550 nm | 700 nm | Pred Range `[min, max]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1.0_v1_baseline` *(trained on train_20)* | `v1 / 12` | 197,304 | 0.7527 | — | 32.00 | 0.8969 | 19.63° | 28.93 | 36.43 | 26.65 | `[-0.1778, 1.1924]` |
| `E1.1_data_stability` | `v1_fast / 12` | 197,304 | 0.7527 | 320 | 31.12 | 0.9121 | 18.45° | 29.30 | 37.78 | 24.54 | `[-0.1385, 1.1917]` |
| `E1.2a_loss_smooth0` | `v1_fast / 12` | 197,304 | 0.7527 | 390 | 29.39 | 0.8389 | 22.71° | 29.21 | 33.40 | 23.90 | `[-0.5212, 1.9131]` |
| `E1.2b_loss_smooth1e3` | `v1_fast / 12` | 197,304 | 0.7527 | 390 | 29.84 | 0.8590 | 22.23° | 28.96 | 34.27 | 24.22 | `[-0.5977, 1.8490]` |
| `E1.3_ste_clamp` | `v1_fast / 12` | 197,304 | 0.7527 | 390 | 30.15 | 0.8691 | 21.01° | 28.77 | 35.85 | 24.19 | `[0.0000, 1.0000]` |
| `E1.4_loss_balanced_curv` | `v1_fast / 12` | 197,304 | 0.7527 | 380 | 31.19 | 0.9155 | 15.24° | 30.95 | 38.19 | 24.60 | `[0.0000, 1.0000]` |
| `E2.1_mask_demix` *(negative: x0 ker trap)* | `v2 / 12` | 199,660 | 0.7616 | 390 | 29.94 | 0.8860 | 20.51° | 26.82 | 38.66 | 22.97 | `[0.0000, 1.0000]` |
| `E2.1b_mask_demix_feat` *(negative: BN head)* | `v2 / 12` | 199,598 | 0.7614 | 390 | 30.75 | 0.9123 | 15.19° | 31.66 | 37.45 | 24.32 | `[0.0000, 1.0000]` |
| `E2.2_prism_nobn` | `v2 / 12` | 200,193 | 0.7637 | 400 | 30.75 | 0.9150 | 15.02° | 31.87 | 37.69 | 24.34 | `[0.0000, 1.0000]` |
| `E2.3_multistage_phys` (400 ep) | `v2 / 12` | 205,667 | 0.7846 | 400 | 32.89 | 0.9240 | 13.47° | 32.31 | 40.06 | 27.07 | `[0.0000, 1.0000]` |
| **`E2_final_800ep` (Phase 2 Winner)** | **`v2 / 12`** | **205,667** | **0.7846** | **740** | **33.61** | **0.9350** | **12.33°** | **33.23** | **41.57** | **27.32** | **`[0.0000, 1.0000]`** |

> **Key Negative Ablation Insight (`E2.1` vs `E2.3`):** Adding naive initial guess `x0` directly to the final output pushed the network into a nullspace (`ker(Phi)`) trap (`29.94 dB, 20.51°`). Using Mask-Aware Horizontal Demixing strictly as an *early feature prior* while breaking the network into 3 physics-feedback stages (`E2.3`, `+2.14 dB` jump over `E2.2` in 400 epochs) resolved the ill-posed CASSI nullspace cleanly.

---

## 3. Sealed Out-of-Sample `fortest` Evaluation (`v1_patch` 256x256 & Full `512x512` Quadrants)

| Model / Stage | Split / Mode | Params | FP32 MB | Latency / FPS | PSNR (dB) | SSIM | SAM (deg) | 400 nm | 550 nm | 680 nm | 690 nm | 700 nm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1.0_v1_baseline` (`DSLAnet-1.1`) | `test_12 / v1_patch` | 197,304 | 0.7527 | 19.44 ms / 51.4 | 29.29 | 0.8622 | 14.11° | 28.19 | 33.03 | 26.72 | 26.08 | 25.02 |
| `E1.4_loss_balanced_curv` | `test_12 / v1_patch` | 197,304 | 0.7527 | 8.29 ms / 120.7 | 29.68 | 0.8917 | 12.39° | 27.80 | 34.81 | 25.72 | 25.11 | 23.86 |
| `E2.3_multistage_phys` (400 ep) | `test_12 / v1_patch` | 205,667 | 0.7846 | 10.02 ms / 99.8 | 31.45 | 0.9159 | 11.24° | 29.05 | 37.69 | 28.32 | 27.81 | 26.61 |
| **`E2_final_800ep` (Instant)** | `test_12 / v1_patch` | **205,667** | **0.7846** | **11.75 ms / 85.1** | **32.31** | **0.9236** | **10.30°** | **29.71** | **39.21** | **29.60** | **28.51** | **27.26** |
| **`E2_final_800ep` (Instant)** | `test_11 / v1_patch` | **205,667** | **0.7846** | **10.34 ms / 96.7** | **32.20** | **0.9195** | **10.99°** | **29.33** | **39.76** | **29.31** | **28.31** | **27.03** |
| **`E2_final_800ep` (512x512)** | `test_12 / quadrants` | **205,667** | **0.7846** | **10.41 ms / 96.1** | **34.86** | **0.9383** | **12.84°** | **31.05** | **41.63** | **32.83** | **31.45** | **29.81** |
| **`E2_final_800ep` (512x512)** | `test_11 / quadrants` | **205,667** | **0.7846** | **9.99 ms / 100.1** | **34.87** | **0.9358** | **13.50°** | **30.85** | **42.12** | **32.66** | **31.32** | **29.59** |
| `E2 + TTFT 50 steps` | `test_12 / v1_patch` | 205,667 | 0.7846 | 2.56 s/scene | 36.43 | 0.9510 | 7.24° | 34.72 | 41.77 | 34.08 | 33.13 | 32.45 |
| `E2 + TTFT 100 steps` | `test_12 / v1_patch` | 205,667 | 0.7846 | 5.13 s/scene | 37.03 | 0.9550 | 6.64° | 35.24 | 42.27 | 34.71 | 33.63 | 32.97 |
| **`E2 + TTFT 200 steps`** | `test_12 / v1_patch` | **205,667** | **0.7846** | **10.26 s/scene** | **37.32** | **0.9569** | **6.38°** | **35.57** | **42.43** | **34.97** | **33.88** | **33.19** |
| **`E2 + TTFT 200 steps`** | `test_11 / v1_patch` | **205,667** | **0.7846** | **~10.26 s/scene** | **37.41** | **0.9551** | **6.78°** | **35.68** | **42.64** | **35.03** | **34.05** | **33.33** |

---

## 4. Visual Summary

![Ablation Progression](../results/figures/ablation_progression.png)

![Spectral PSNR by Wavelength](../results/figures/psnr_by_wavelength.png)
