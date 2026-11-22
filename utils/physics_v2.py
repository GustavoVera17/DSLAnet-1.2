import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_standard_mask(patch_size: int = 256, seed: int = 42) -> torch.Tensor:
    """Return the fixed [1, 1, H, W] binary CASSI coded aperture mask (FP32)."""
    rng = np.random.RandomState(seed)
    mask_np = rng.binomial(1, 0.5, (patch_size, patch_size)).astype(np.float32)
    return torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)


def get_cave_crf() -> np.ndarray:
    """Return the normalized [3, 31] CAVE camera spectral response function (FP32)."""
    crf_np = np.array([
        # Red channel
        [0.0073, 0.0326, 0.1146, 0.2238, 0.2319, 0.1408, 0.0545, 0.0063, 0.0016, 0.0016,
         0.0020, 0.0049, 0.0163, 0.0458, 0.1065, 0.2088, 0.3516, 0.5284, 0.7042, 0.8359,
         0.8876, 0.8407, 0.7186, 0.5513, 0.3840, 0.2458, 0.1472, 0.0844, 0.0470, 0.0253, 0.0135],
        # Green channel
        [0.0001, 0.0004, 0.0016, 0.0039, 0.0069, 0.0125, 0.0232, 0.0438, 0.0841, 0.1417,
         0.2114, 0.3160, 0.4578, 0.6127, 0.7303, 0.7711, 0.7259, 0.6094, 0.4566, 0.2974,
         0.1691, 0.0863, 0.0410, 0.0188, 0.0084, 0.0037, 0.0016, 0.0007, 0.0003, 0.0001, 0.0000],
        # Blue channel
        [0.0336, 0.1558, 0.5847, 1.2588, 1.4883, 1.1396, 0.6908, 0.3546, 0.1584, 0.0658,
         0.0267, 0.0099, 0.0038, 0.0015, 0.0005, 0.0002, 0.0000, 0.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    ], dtype=np.float32)
    return crf_np / np.max(np.sum(crf_np, axis=1))


def ste_clamp01(x: torch.Tensor) -> torch.Tensor:
    """Clamp predictions to physical reflectance [0, 1] with straight-through gradients."""
    if not torch.is_grad_enabled():
        return x.clamp(0.0, 1.0)
    return x + (x.clamp(0.0, 1.0) - x).detach()


class CASSiPhysicsV2(nn.Module):
    """Vectorized, FP32-enforced CASSI + RGB forward and adjoint/GAP physical operators."""

    def __init__(self, mask_tensor: torch.Tensor, crf_np: np.ndarray, num_bands: int = 31):
        super().__init__()
        self.num_bands = num_bands
        mask_f = mask_tensor.detach().to(dtype=torch.float32).contiguous()
        dev = mask_f.device
        crf_f = torch.as_tensor(crf_np, dtype=torch.float32, device=dev).contiguous()

        shift_kernel = torch.zeros(num_bands, 1, 1, num_bands, dtype=torch.float32, device=dev)
        for c in range(num_bands):
            shift_kernel[c, 0, 0, c] = 1.0

        self.register_buffer("mask", mask_f)
        self.register_buffer("crf", crf_f)
        self.register_buffer("crf_t", crf_f.t().contiguous())
        self.register_buffer("shift_kernel", shift_kernel)

        _, _, h, w = mask_f.shape
        ones = torch.ones((1, num_bands, h, w), dtype=torch.float32, device=dev)
        phi = F.conv_transpose2d(ones * mask_f, shift_kernel)
        pad = num_bands - 1
        phi_interior = phi[:, :, :, pad:-pad] if w > 2 * pad else phi
        phi_scale = phi_interior.mean()

        self.register_buffer("phi", phi)
        self.register_buffer("phi_scale", phi_scale)

    def shift_back(self, cassi_meas: torch.Tensor) -> torch.Tensor:
        """Vectorized dispersion adjoint (shift-and-crop) from [B, 1, H, W+C-1] to [B, C, H, W]."""
        with torch.amp.autocast("cuda", enabled=False):
            meas_f = cassi_meas.float()
            w = meas_f.shape[-1] - self.num_bands + 1
            return meas_f.squeeze(1).unfold(2, w, 1).permute(0, 2, 1, 3).contiguous()

    def shift_forward(self, hsi_cube: torch.Tensor) -> torch.Tensor:
        """Vectorized CASSI coded-aperture + prism dispersion forward model."""
        with torch.amp.autocast("cuda", enabled=False):
            masked = hsi_cube.float() * self.mask
            return F.conv_transpose2d(masked, self.shift_kernel)

    def normalized_shift_back(self, cassi_meas: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Normalize CASSI detector energy by local mask overlap phi before shifting back."""
        with torch.amp.autocast("cuda", enabled=False):
            norm_meas = cassi_meas.float() / (self.phi + eps)
            return self.shift_back(norm_meas)

    def gap_residual(self, pred_cube: torch.Tensor, cassi_real: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Compute exact GAP-normalized CASSI data-consistency residual in [B, C, H, W]."""
        with torch.amp.autocast("cuda", enabled=False):
            diff = cassi_real.float() - self.shift_forward(pred_cube)
            return self.shift_back(diff / (self.phi + eps)) * self.mask

    def project_rgb(self, hsi_cube: torch.Tensor) -> torch.Tensor:
        """Project [B, 31, H, W] cube into [B, 3, H, W] RGB via the CAVE CRF."""
        with torch.amp.autocast("cuda", enabled=False):
            return torch.einsum("rc,bchw->brhw", self.crf, hsi_cube.float())

    def backproject_rgb(self, rgb_residual: torch.Tensor) -> torch.Tensor:
        """Adjoint projection of [B, 3, H, W] RGB residual into [B, 31, H, W] spectral space."""
        with torch.amp.autocast("cuda", enabled=False):
            return torch.einsum("cr,brhw->bchw", self.crf_t, rgb_residual.float())


class SelfSupervisedLossV2(nn.Module):
    """100% self-supervised physical consistency loss (zero ground truth)."""

    def __init__(
        self,
        physics: CASSiPhysicsV2,
        mode: str = "v2",
        lambda_rgb: float = 1.0,
        lambda_smooth: float = 0.0,
        lambda_curv: float = 0.0,
    ):
        super().__init__()
        if mode not in ("v1_legacy", "v2", "v2_balanced"):
            raise ValueError(f"Unsupported loss mode: {mode}")
        self.physics = physics
        self.mode = mode
        self.lambda_rgb = float(lambda_rgb)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_curv = float(lambda_curv)

    def forward(
        self,
        pred_cube: torch.Tensor,
        cassi_real: torch.Tensor,
        rgb_real: torch.Tensor,
        epoch: int = 1,
        max_epochs: int = 400,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            pred_f = pred_cube.float()
            cassi_f = cassi_real.float()
            rgb_f = rgb_real.float()

            cassi_sim = self.physics.shift_forward(pred_f)
            rgb_sim = self.physics.project_rgb(pred_f)
            loss_rgb = F.mse_loss(rgb_sim, rgb_f)

            if self.mode == "v1_legacy":
                loss_cassi = F.mse_loss(cassi_sim, cassi_f)
                loss_smooth = torch.mean(torch.abs(pred_f[:, 1:, :, :] - pred_f[:, :-1, :, :]))
                progress = min(1.0, max(0.0, (epoch - 1) / max(1, max_epochs - 1)))
                lambda_color = 20.0 - progress * 19.0
                loss_total = loss_cassi + (lambda_color * loss_rgb) + (0.5 * loss_smooth)
                return loss_total, loss_cassi, loss_rgb, loss_smooth

            if self.mode == "v2_balanced":
                loss_cassi = F.mse_loss(cassi_sim, cassi_f) / self.physics.phi_scale
                d2 = pred_f[:, 2:, :, :] - 2.0 * pred_f[:, 1:-1, :, :] + pred_f[:, :-2, :, :]
                loss_curv = torch.mean(d2 * d2)
                loss_total = loss_cassi + (self.lambda_rgb * loss_rgb) + (self.lambda_curv * loss_curv)
                return loss_total, loss_cassi, loss_rgb, loss_curv

            scale = self.physics.phi_scale
            loss_cassi = F.mse_loss(cassi_sim / scale, cassi_f / scale)
            loss_total = loss_cassi + (self.lambda_rgb * loss_rgb)
            if self.lambda_smooth > 0.0:
                loss_smooth = torch.mean(torch.abs(pred_f[:, 1:, :, :] - pred_f[:, :-1, :, :]))
                loss_total = loss_total + (self.lambda_smooth * loss_smooth)
            else:
                loss_smooth = pred_f.new_zeros(())
            return loss_total, loss_cassi, loss_rgb, loss_smooth
