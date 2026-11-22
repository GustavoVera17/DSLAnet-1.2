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
5. **No Unapproved Training Execution:** This initial release of `DSLAnet-1.2` establishes the codebase, documentation, unit tests, verified `E2_final_800ep` (`0.7846 MB`) checkpoint, and queued orchestration scripts without running unapproved GPU sweeps.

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
  cassi_real [B,1,H,W+30] ──► norm_shift_back + mask + backproj_rgb ──► Mask-Aware Demix Stem (7x1 horiz + 3x3)
  rgb_real   [B,3,H,W]    ──► 3x3 + GELU Stem ─────────────────────────┘               │
                                                                                       ▼
             ┌─────────────────────────────────────────────────────────────────────────┐
             │ Multi-Stage Physics-Feedback Trunk (Stages = 3; e.g., 4+4+4 for 12 blk) │
             │   Each Block: BN-Free Spat/Prism Branch (1x1 -> dw 3x3 + dw-dilated     │
             │               [d=1,4 horizontally] -> 1x1 + LayerScale)                 │
             │               + Dual Spectral-RGB Fusion + SpecCABFast (1D Conv spectral)│
             │   Stage Boundary: Physics GAP Residual r_cassi, r_rgb -> Auxiliary Head │
             └─────────────────────────────────────────────────────────────────────────┘
                                                                                       │
                                                                                       ▼
                                  ste_clamp01(x_init + pred_delta) ──► Reconstructed HSI [0, 1]
```

### Completed Phases (Validated in `E2_final_800ep`, `0.7846 MB`)
- **Phase 0 (Clean Infra & Vectorized Physics):** Replaced 31-step Python loops with vectorized `CASSiPhysicsV2` (`max_abs_diff < 1e-6`), added full `uint16`/`uint8` safe loading, and sealed `val_4` vs `test_11`/`test_12`.
- **Phase 1 (Zero-Parameter Loss & Data Fixes):** Dynamic random crops + flips/90° flips (`augment=True`), BF16 autocast with FP32 physics + `clip_grad_norm_(1.0)`, `LinearLR` warmup + `CosineAnnealingLR`, balanced `loss_rgb` (`lambda_rgb=2.0`, normalized `cassi / phi_scale`), `lambda_smooth=0.0` + spectral curvature hinge (`lambda_curv=0.25`), and `ste_clamp01` output bounding `[0, 1]`.
- **Phase 2 (Lightweight Architectural Upgrade):** BN-free `LayerScale + GELU` trunk (`102 FPS`, `batch_size=1` compatible), Mask-Aware Horizontal Demix Stem (`7x1` + `3x3`), Multi-Stage Physics GAP Residual Feedback with Deep Supervision (`aux_weight=0.25`), and Horizontal Prism-Aligned Dilated Convolutions (`[1, 4]` dilation).
- **Phase 3 (Closed-Loop Self-Supervised TTFT, Zero GT):** Optional single-scene test-time refinement (`refine_ttft.py`, `lr=1e-4, lambda_rgb=2.0, curv=0.0`) with rollback guard against NaN or >2.5x loss spikes (`37.32 dB / 6.38°` in `200` steps / `10.26s` per `256x256` scene).

---

## 4. Queued Next Experiments (Pending User Approval to Launch)

When approved, `orchestrator.ps1` will execute the full FP32 `< 1.5 MB` depth scaling study on `train_16` / `val_4` (800 epochs each, live `trainlog.csv` every epoch, dashboards & git push every 20 epochs, checkpoints every 50 epochs):

| Planned Run ID | Blocks | Params | FP32 Size | Limit (`< 1.5 MB`) | Grad Checkpointing |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dslanet_v2_4blocks_800ep` | `4` | `77,754` | `0.2966 MB` | Pass | Off |
| `dslanet_v2_8blocks_800ep` | `8` | `142,215` | `0.5425 MB` | Pass | Off |
| `dslanet_v2_12blocks_800ep` | `12` | `205,667` | `0.7846 MB` | Pass | Off |
| `dslanet_v2_16blocks_800ep` | `16` | `269,119` | `1.0266 MB` | Pass | On (WDDM safety) |
| `dslanet_v2_20blocks_800ep` | `20` | `332,571` | `1.2687 MB` | Pass | On (WDDM safety) |

---

## 5. Verification Checklist

- Run unit test suite: `C:\CODE2026\.venv\Scripts\python.exe -B -m unittest tests/test_suite.py -v`
- Run synthetic dry-run (verifies forward, backward, `trainlog.csv`, `VisualDashboardGenerator`, and `< 1.5 MB` guard without writing to `results/`):
  `C:\CODE2026\.venv\Scripts\python.exe -B train.py --exp_name _dryrun --dry_run`
