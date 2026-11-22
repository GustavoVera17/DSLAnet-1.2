import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_metric


WAVELENGTHS_NM = [400 + 10 * i for i in range(31)]


def psnr_fp32(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    if mse <= 1e-12:
        return 100.0
    return 20.0 * math.log10(max_val / math.sqrt(mse))


def sam_rad_fp32(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_f = pred.float().reshape(pred.shape[0], pred.shape[1], -1)
    targ_f = target.float().reshape(target.shape[0], target.shape[1], -1)

    dot = torch.sum(pred_f * targ_f, dim=1)
    norm_p = torch.norm(pred_f, dim=1)
    norm_t = torch.norm(targ_f, dim=1)

    cos_val = dot / (norm_p * norm_t + 1e-8)
    cos_val = torch.clamp(cos_val, -1.0 + 1e-8, 1.0 - 1e-8)
    angles = torch.acos(cos_val)
    return float(torch.mean(angles).item())


def sam_deg_fp32(pred: torch.Tensor, target: torch.Tensor) -> float:
    return sam_rad_fp32(pred, target) * (180.0 / math.pi)


def compute_cube_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """Compute PSNR, clamped PSNR, SSIM, SAM (deg & rad), 31 band PSNRs, and min/max on [1, 31, H, W]."""
    pred_f = pred.detach().float()
    targ_f = target.detach().float()
    pred_clamped = torch.clamp(pred_f, 0.0, 1.0)
    targ_clamped = torch.clamp(targ_f, 0.0, 1.0)

    psnr_val = psnr_fp32(pred_f, targ_f)
    psnr_clamped_val = psnr_fp32(pred_clamped, targ_clamped)
    sam_rad_val = sam_rad_fp32(pred_f, targ_f)
    sam_val = sam_rad_val * (180.0 / math.pi)

    p_np = pred_clamped[0].cpu().numpy().transpose(1, 2, 0)
    g_np = targ_clamped[0].cpu().numpy().transpose(1, 2, 0)
    ssim_val = float(ssim_metric(g_np, p_np, data_range=1.0, channel_axis=-1))

    band_psnr = [psnr_fp32(pred_f[:, b : b + 1], targ_f[:, b : b + 1]) for b in range(pred_f.shape[1])]
    return {
        "psnr": float(psnr_val),
        "psnr_clamped": float(psnr_clamped_val),
        "ssim": ssim_val,
        "sam": sam_val,
        "sam_rad": float(sam_rad_val),
        "band_psnr": band_psnr,
        "min_val": float(pred_f.min().item()),
        "max_val": float(pred_f.max().item()),
    }


def measure_model_profile(model, physics, device: torch.device, is_v1_universal: bool = False) -> dict:
    """Measure exact parameter count, FP32 size in MB, and end-to-end inference latency (B=1, 256x256)."""
    num_params = sum(p.numel() for p in model.parameters())
    size_mb = (num_params * 4.0) / (1024.0 ** 2)

    was_training = model.training
    model.eval()
    cassi = torch.rand(1, 1, 256, 286, device=device, dtype=torch.float32)
    rgb = torch.rand(1, 3, 256, 256, device=device, dtype=torch.float32)

    with torch.no_grad():
        for _ in range(10):
            if is_v1_universal:
                _ = model(physics.shift_back(cassi), rgb)
            else:
                _ = model(cassi, rgb, physics)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            if is_v1_universal:
                _ = model(physics.shift_back(cassi), rgb)
            else:
                _ = model(cassi, rgb, physics)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    if was_training:
        model.train()

    return {
        "params": int(num_params),
        "size_mb": float(size_mb),
        "latency_ms": float(latency_ms),
        "fps": float(1000.0 / latency_ms) if latency_ms > 0 else 0.0,
    }
