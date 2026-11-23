# DSLAnet 1.2 Visual Gallery

All figures below are generated strictly from verified checkpoints (`results/E2_final_800ep/weights/best_model.pth`) and logged JSON/CSV benchmark files (`results/benchmarks/`).

---

## 1. Progressive Improvement & Ablation Impact (`fortest`, 12 Scenes)

![Ablation Progression](../results/figures/ablation_progression.png)

---

## 2. Spectral Reconstruction Fidelity from 400 nm to 700 nm

Highlights recovery across the central visible spectrum (`450–600 nm`) as well as the weak-RGB spectral edges (`400 nm` violet and `680–700 nm` near-IR), where closed-loop TTFT lifts `700 nm` from `25.02 dB` (`DSLAnet-1.1`) to `33.19 dB` (`+8.17 dB`).

![PSNR by Wavelength](../results/figures/psnr_by_wavelength.png)

---

## 3. Side-by-Side Unseen Scene Comparison (`400 / 550 / 700 nm`)

Visual comparison on unseen `fortest` scenes (`balloons_ms` and `fake_and_real_food_ms`) showing elimination of negative/diagonal CASSI dispersion artifacts and crisp edge fidelity in `DSLAnet 2.0` and `DSLAnet 2.0 + TTFT`.

![Visual Comparison](../results/figures/visual_comparison.png)

---

## 4. 800-Epoch Self-Supervised Convergence (`E2_final_800ep`, `0.785 MB`)

Self-supervised CASSI/RGB consistency losses alongside monotonic convergence of validation PSNR (`33.61 dB` best at epoch 740 on `val_4`), SSIM (`0.9350`), SAM in radians, and extreme band recovery (`400 / 550 / 700 nm`).

![Training Curves 800 Epochs](../results/figures/training_curves_800ep.png)

---

## 5. Standard `2x4` Remote Diagnostic Dashboard Preview (`utils/dashboard.py`)

Each training run renders an updated `2x4` dashboard every 20 epochs alongside `trainlog.csv` (updated every epoch) and model weights (saved every 50 epochs).

![Sample Dashboard Preview](../results/figures/sample_dashboard_preview.png)

---

## 6. Completed 20-Model Depth & CAB Scaling Sweep (`fortest`, 12 Scenes, 400 Epochs)

Across all 4 architectural variants (`baseline`, `spatcab`, `speccab`, `fullcab`), depth scaling from `4` to `20` blocks eliminates the `DSLAnet-1.1` collapse cleanly while staying below `1.34 MB` FP32.

![20-Model Depth & CAB Scaling Sweep](../results/figures/sweep_20models_scaling.png)
