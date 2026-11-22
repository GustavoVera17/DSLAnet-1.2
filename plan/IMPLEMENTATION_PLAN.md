# DSLAnet 1.2 (v2.0 Architecture) — Master Implementation Plan & Remote Telemetry Protocol

> **Repository:** [`GustavoVera17/DSLAnet-1.2`](https://github.com/GustavoVera17/DSLAnet-1.2)  
> **Upstream Baseline:** [`DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network`](https://github.com/GustavoVera17/DSLAnet-1.1-Dual-Spectral-Lightweight-Acquisition-Network) (commit `74a69bc`)  
> **Hardware / Environment:** `C:\CODE2026\.venv\Scripts\python.exe` (Python 3.10.11, PyTorch 2.5.1+cu121, NVIDIA RTX 4070 12 GB, TF32 disabled for strict FP32 physics parity)

---

## 1. Non-Negotiable Constraints

1. **Ultra-Lightweight Footprint (`< 1.5 MB` FP32):** Every model variant across `4, 8, 12, 16, 20` blocks must stay strictly below `1.5 MB` in FP32 (core `12`-block `DSLAnetV2` is `205,667` params / `0.7846 MB`; `20` blocks is `332,571` params / `1.2687 MB`).
2. **100% Self-Supervised Training & Inference (Zero Ground Truth in Loss):** Neither training (`train.py`) nor Test-Time Fine-Tuning (`refine_ttft.py`) ever uses the ground-truth HSI cube in the optimization objective. Only physical measurements (`cassi_real`, `rgb_real`) and known optical operators (`mask`, `crf`) drive learning. Ground truth is used strictly off-graph for validation/test reporting.
3. **Leak-Free Dataset Split (CAVE_Raw):**
   - Audit discovery in `DSLAnet-1.1` proved `forval/watercolors_ms == fortest/watercolors_ms` (`31/31` identical PNGs), while `forval` contained only 1 patch.
   - New protocol splits `fortrain` (`20` `uint16` `512x512` scenes) deterministically into `train_16` (`16` scenes) and `val_4` (`["feathers_ms", "flowers_ms", "oil_painting_ms", "superballs_ms"]`, `16` non-overlapping `256x256` quadrants).
   - `fortest` stays completely sealed during tuning, and metrics are always reported on both `test_12` (`12` scenes) and strictly unseen `test_11` (excluding `watercolors_ms`).
4. **Preserve Historical Artifacts:** `DSLAnet-1.1` weights and `master_ablation_log.csv` remain untouched in their original repository.
5. **ONNX Visualization & Active 20-Model Sweep:** Self-contained ONNX graphs (`onnx/*.onnx`) are verified for Netron inspection, and `orchestrator.ps1` runs the full 20-model ablation matrix (`baseline`, `spatcab`, `speccab`, `fullcab` x `4, 8, 12, 16, 20` blocks at 400 epochs each) with per-epoch `trainlog.csv`, 20-epoch dashboards + GitHub pushes, 50-epoch weight backups, and WDDM gradient checkpointing for `>= 16` blocks.

---

## 2. Remote GitHub Monitoring & Logging Protocol

Adopted directly from our validated replication engineering standards (`train.py`, `utils/logger.py`, `utils/dashboard.py`, `orchestrator.ps1`):

| Component | Cadence | Format / Contract |
| :--- | :--- | :--- |
| **`trainlog.csv`** (`utils/logger.py`) | **Every 1 epoch** | Exact 8 columns: `Epoch,Train_Loss,Val_PSNR_dB,Val_SSIM,Val_SAM_rad,Learning_Rate,Epoch_Time_s,Estimated_Time_Remaining` (`Val_SAM_rad` in **radians**; rolling 10-epoch ETA formatted `DD:HH:MM:SS`) |
| **Visual Dashboards** (`utils/dashboard.py`) | **Every 20 epochs** | `results/<exp>/dashboards/dashboard_epXXXX.png` — headless `2x4` grid: Row 1 (`CASSI 2D Snapshot`, `GT 550 nm`, `Pred 550 nm`, `|Pred-GT| Inferno Map`), Row 2 (`Loss`, `Val PSNR`, `Val SSIM`, `Val SAM rad`) |
| **Model Checkpoints** | **Every 50 epochs** | `results/<exp>/weights/ckpt_epXXXX.pth` + `best_model.pth` + `last_model.pth` |
| **Remote Git Sync** (`--auto_git_push`) | **Every 20 epochs** | Non-fatal `git add` -> `git commit` -> `git push origin main` so live curves, `trainlog.csv`, and dashboards can be inspected remotely via GitHub |

---

## 3. Architecture & Phased Engineering Roadmap

```
  cassi_real [B,1,H,W+30] ──► (shift_back / phi_scale) + mask ──► Mask-Aware Demix Stem (3x3 + 1x31 horiz dw)
  rgb_real   [B,3,H,W]    ──► 3x3 Stem ─────────────────────────┘               │
                                                                                ▼
             ┌──────────────────────────────────────────────────────────────────┐
             │ Multi-Stage Physics-Feedback Trunk (1..5 stages, cut every 4 blk)│
             │   RGB Branch: 3x3 + GELU + Residual SpatCABV2 (before gamma/beta)│
             │   HSI Branch: Prism-Dilated dw3x3 (d=[1,2,4,8]) + FiLM (tanh g)  │
             │               + 1x1 + SE + Residual SpecCABFast (18 params)      │
             │   Stage Boundary (every 4 blk): GAP Residuals + Aux Supervision  │
             └──────────────────────────────────────────────────────────────────┘
                                                                                │
                                                                                ▼
                                            ste_clamp01(out) ──► Reconstructed HSI [0, 1]
```

### Completed Phases (Validated in `E2_final_800ep`, `0.7846 MB`)
- **Phase 0 (Clean Infra & Vectorized Physics):** Replaced 31-step Python loops with vectorized `CASSiPhysicsV2` (`max_abs_diff < 1e-6`), added full `uint16`/`uint8` safe loading, and sealed `val_4` vs `test_11`/`test_12`.
- **Phase 1 (Zero-Parameter Loss & Data Fixes):** Dynamic random crops + flips/90° flips (`augment=True`), BF16 autocast with FP32 physics + `clip_grad_norm_(1.0)`, `LinearLR` warmup + `CosineAnnealingLR`, balanced `loss_rgb` (`lambda_rgb=2.0`, normalized `cassi / phi_scale`), `lambda_smooth=0.0` + spectral curvature hinge (`lambda_curv=0.25`), and `ste_clamp01` output bounding `[0, 1]`.
- **Phase 2 (Lightweight Architectural Upgrade):** BN-free `LayerScale + GELU` trunk (`102 FPS`, `batch_size=1` compatible), Mask-Aware Horizontal Demix Stem (`3x3` + `1x31`), Multi-Stage Physics GAP Residual Feedback with Deep Supervision (`aux_weight=0.25`), and Horizontal Prism-Aligned Dilated Convolutions (`d=[1,2,4,8]`), extended with residual `SpatCAB`/`SpecCABFast` scaling (`use_cab_residual=True`) and consistent per-4 stage cuts (`stage_mode="per_4"`).
- **Phase 3 (Closed-Loop Self-Supervised TTFT, Zero GT):** Optional single-scene test-time refinement (`refine_ttft.py`, `lr=1e-4, lambda_rgb=2.0, curv=0.0`) with rollback guard against NaN or >2.5x loss spikes (`37.32 dB / 6.38°` in `200` steps / `10.26s` per `256x256` scene).

---

## 4. Full 20-Model Ablation Sweep Matrix (`orchestrator.ps1`)

Executed via `orchestrator.ps1` on `train_16` / `val_4` (`400` epochs, `batch_size=8`, `patches_per_img=8`, `lr=1e-3`, `warmup_epochs=10`, live `trainlog.csv` every epoch, dashboards & git push every 20 epochs, checkpoints every 50 epochs, plus `fortest` evaluation after every model):

| Blocks | Stages (`per_4`) | `baseline` | `spatcab` | `speccab` | `fullcab` | Grad Checkpointing |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4** | 1 | 76,673 (`0.2925 MB`) | 79,681 (`0.3040 MB`) | 76,869 (`0.2932 MB`) | 79,877 (`0.3047 MB`) | Off |
| **8** | 2 | 141,062 (`0.5381 MB`) | 147,078 (`0.5611 MB`) | 141,454 (`0.5396 MB`) | 147,470 (`0.5626 MB`) | Off |
| **12** | 3 | 205,451 (`0.7837 MB`) | 214,475 (`0.8182 MB`) | 206,039 (`0.7860 MB`) | 215,063 (`0.8204 MB`) | Off |
| **16** | 4 | 269,840 (`1.0294 MB`) | 281,872 (`1.0753 MB`) | 270,624 (`1.0323 MB`) | 282,656 (`1.0782 MB`) | **On (WDDM safety)** |
| **20** | 5 | 334,229 (`1.2750 MB`) | 349,269 (`1.3324 MB`) | 335,209 (`1.2787 MB`) | 350,249 (`1.3361 MB`) | **On (WDDM safety)** |

---

## 5. Verification & ONNX Inspection Checklist

- Run unit test suite: `C:\CODE2026\.venv\Scripts\python.exe -B -m unittest tests/test_suite.py -v`
- Run synthetic dry-run (verifies forward, backward, `trainlog.csv`, `VisualDashboardGenerator`, and size guard without writing to `results/`):
  `C:\CODE2026\.venv\Scripts\python.exe -B train.py --exp_name _dryrun --variant fullcab --blocks 12 --dry_run`
- Export ONNX graphs for Netron: `C:\CODE2026\.venv\Scripts\python.exe -B export_onnx.py`
