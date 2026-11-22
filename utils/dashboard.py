"""
Headless 2x4 Visual Diagnostic Dashboard Generator for DSLAnet 1.2.
Saves clean, publication-grade monitoring dashboards every 20 epochs for remote GitHub inspection.

Layout (2 rows x 4 columns):
  Row 1: [CASSI 2D Snapshot, Ground Truth (550 nm), Prediction (550 nm), Absolute Error Map]
  Row 2: [Training Loss Curve, Validation PSNR (dB), Validation SSIM, Validation SAM (rad)]
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_numpy_array(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_numpy_2d(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    arr = _to_numpy_array(x)
    while arr.ndim > 2:
        arr = arr[0]
    return arr


def _extract_band_2d(cube: Union[torch.Tensor, np.ndarray], band_idx: int = 15) -> np.ndarray:
    arr = _to_numpy_array(cube)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] <= 64 and arr.shape[0] <= arr.shape[1] and arr.shape[0] <= arr.shape[2]:
            return arr[band_idx]
        return arr[:, :, band_idx]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unsupported cube shape for 2D band extraction: {arr.shape}")


class VisualDashboardGenerator:
    """Renders 2x4 diagnostic dashboards in headless PNG format."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        figsize: Tuple[int, int] = (22, 11),
        dpi: int = 130,
        title_prefix: str = "DSLAnet 1.2 (v2.0 Architecture)",
    ):
        if output_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            output_dir = os.path.join(base_dir, "results", "dashboards")
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.figsize = figsize
        self.dpi = dpi
        self.title_prefix = title_prefix

    def generate(
        self,
        epoch: int,
        cassi_meas: Union[torch.Tensor, np.ndarray],
        gt_cube: Union[torch.Tensor, np.ndarray],
        pred_cube: Union[torch.Tensor, np.ndarray],
        history: Optional[Dict[str, List[Any]]] = None,
        scene_name: Optional[str] = None,
        band_idx: int = 15,
        save_path: Optional[str] = None,
    ) -> str:
        if save_path is None:
            out_file = os.path.join(self.output_dir, f"dashboard_ep{epoch:04d}.png")
        else:
            out_file = os.path.abspath(save_path)
            os.makedirs(os.path.dirname(out_file), exist_ok=True)

        history = history or {}
        meas_2d = _to_numpy_2d(cassi_meas)
        gt_band = np.clip(_extract_band_2d(gt_cube, band_idx), 0.0, 1.0)
        pred_band = np.clip(_extract_band_2d(pred_cube, band_idx), 0.0, 1.0)
        err_map = np.abs(gt_band - pred_band)

        def _get_series(keys: List[str]) -> List[float]:
            for k in keys:
                if k in history and len(history[k]) > 0:
                    return [float(v) for v in history[k]]
            return []

        epochs_x = [int(v) for v in _get_series(["epoch"])]
        loss_series = _get_series(["train_loss", "loss"])
        psnr_series = _get_series(["val_psnr", "psnr"])
        ssim_series = _get_series(["val_ssim", "ssim"])
        sam_series = _get_series(["val_sam", "sam_rad", "sam"])

        fig, axs = plt.subplots(2, 4, figsize=self.figsize)

        title_parts = [f"{self.title_prefix} | Epoch {epoch:04d}"]
        if scene_name:
            title_parts.append(f"Scene: {scene_name}")
        if psnr_series:
            title_parts.append(f"Val PSNR: {psnr_series[-1]:.2f} dB")
        if ssim_series:
            title_parts.append(f"Val SSIM: {ssim_series[-1]:.4f}")
        if sam_series:
            title_parts.append(f"Val SAM: {sam_series[-1]:.4f} rad ({np.degrees(sam_series[-1]):.2f} deg)")
        fig.suptitle(" | ".join(title_parts), fontsize=14, fontweight="bold")

        wavelength_nm = 400 + 10 * band_idx
        axs[0, 0].imshow(meas_2d, cmap="gray")
        axs[0, 0].set_title(f"CASSI 2D Coded Snapshot\nShape: {meas_2d.shape}", fontsize=11, fontweight="bold")
        axs[0, 0].axis("off")

        axs[0, 1].imshow(gt_band, cmap="gray", vmin=0.0, vmax=1.0)
        axs[0, 1].set_title(f"Ground Truth Reference ({wavelength_nm} nm)\nBand {band_idx}", fontsize=11, fontweight="bold")
        axs[0, 1].axis("off")

        axs[0, 2].imshow(pred_band, cmap="gray", vmin=0.0, vmax=1.0)
        axs[0, 2].set_title(f"Model Reconstruction ({wavelength_nm} nm)\nBand {band_idx}", fontsize=11, fontweight="bold")
        axs[0, 2].axis("off")

        im_err = axs[0, 3].imshow(err_map, cmap="inferno", vmin=0.0, vmax=max(0.05, float(np.percentile(err_map, 99.5))))
        axs[0, 3].set_title(f"Absolute Error |Pred - GT|\nMax Error: {np.max(err_map):.4f}", fontsize=11, fontweight="bold")
        fig.colorbar(im_err, ax=axs[0, 3], fraction=0.046, pad=0.04)
        axs[0, 3].axis("off")

        def _plot_metric(ax, series: List[float], color_style: str, point_style: str, title: str, ylabel: str):
            if len(series) > 1:
                x = epochs_x if len(epochs_x) == len(series) else list(range(1, len(series) + 1))
                ax.plot(x, series, color_style, linewidth=2.0)
            elif len(series) == 1:
                x = [epochs_x[0] if len(epochs_x) == 1 else (epoch if epoch > 0 else 1)]
                ax.plot(x, series, point_style, markersize=8)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.55)

        _plot_metric(axs[1, 0], loss_series, "r-", "ro", "Self-Supervised Physics Loss", "Loss")
        _plot_metric(axs[1, 1], psnr_series, "b-", "bo", "Validation PSNR (dB)", "PSNR (dB)")
        _plot_metric(axs[1, 2], ssim_series, "g-", "go", "Validation SSIM", "SSIM")
        if ssim_series:
            low_y = max(0.0, min(ssim_series) - 0.05)
            axs[1, 2].set_ylim([low_y, 1.02])
        _plot_metric(axs[1, 3], sam_series, "m-", "mo", "Validation SAM (rad)", "SAM (rad)")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(out_file, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return out_file


def generate_dashboard(
    epoch: int,
    cassi_meas: Union[torch.Tensor, np.ndarray],
    gt_cube: Union[torch.Tensor, np.ndarray],
    pred_cube: Union[torch.Tensor, np.ndarray],
    history: Optional[Dict[str, List[Any]]] = None,
    output_dir: Optional[str] = None,
    scene_name: Optional[str] = None,
    band_idx: int = 15,
    save_path: Optional[str] = None,
    title_prefix: str = "DSLAnet 1.2 (v2.0 Architecture)",
) -> str:
    generator = VisualDashboardGenerator(output_dir=output_dir, title_prefix=title_prefix)
    return generator.generate(
        epoch=epoch,
        cassi_meas=cassi_meas,
        gt_cube=gt_cube,
        pred_cube=pred_cube,
        history=history,
        scene_name=scene_name,
        band_idx=band_idx,
        save_path=save_path,
    )
