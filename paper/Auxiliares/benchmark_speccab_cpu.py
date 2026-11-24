"""Standalone reproducible CPU microbenchmark: SpecCAB (Conv3d) vs SpecCABFast (Toeplitz 1x1 Conv2d)."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

AUX_DIR = Path(__file__).resolve().parent
PAPER_DIR = AUX_DIR.parent
REPO_V2 = PAPER_DIR.parent
if str(REPO_V2) not in sys.path:
    sys.path.insert(0, str(REPO_V2))

from models.dslanet_v2 import SpecCABFast


class SpecCABRef3D(nn.Module):
    """Exact DSLAnet-1.1 reference explicit Conv3d spectral context block."""

    def __init__(self):
        super().__init__()
        self.conv3 = nn.Conv3d(1, 1, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False)
        self.conv5 = nn.Conv3d(1, 1, kernel_size=(5, 1, 1), padding=(2, 0, 0), bias=False)
        self.conv7 = nn.Conv3d(1, 1, kernel_size=(7, 1, 1), padding=(3, 0, 0), bias=False)
        self.pointwise = nn.Conv3d(3, 1, kernel_size=(1, 1, 1), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_3d = x.unsqueeze(1)
        out = torch.cat([self.conv3(x_3d), self.conv5(x_3d), self.conv7(x_3d)], dim=1)
        return self.pointwise(out).squeeze(1)


def time_module_cpu(mod: nn.Module, x: torch.Tensor, warmup: int = 15, iters: int = 60) -> list[float]:
    times_ms = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = mod(x)
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = mod(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms


def main():
    torch.manual_seed(42)
    num_threads = min(8, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)

    ref3d = SpecCABRef3D().eval()
    fast = SpecCABFast(num_bands=31).eval()
    fast.load_from_conv3d(ref3d)

    x = torch.randn(1, 31, 256, 256, dtype=torch.float32)
    with torch.no_grad():
        y_ref = ref3d(x)
        y_fast = fast(x)
        max_abs_diff = float((y_ref - y_fast).abs().max().item())

    t_ref = time_module_cpu(ref3d, x, warmup=15, iters=60)
    t_fast = time_module_cpu(fast, x, warmup=15, iters=60)

    conv3d_mean = statistics.mean(t_ref)
    conv3d_std = statistics.stdev(t_ref)
    fast_mean = statistics.mean(t_fast)
    fast_std = statistics.stdev(t_fast)
    speedup = conv3d_mean / fast_mean

    out = {
        "cpu_processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "pytorch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "input_shape": list(x.shape),
        "dtype": str(x.dtype),
        "warmup": 15,
        "iters": 60,
        "max_abs_diff": max_abs_diff,
        "conv3d_mean_ms": round(conv3d_mean, 4),
        "conv3d_std_ms": round(conv3d_std, 4),
        "fast_mean_ms": round(fast_mean, 4),
        "fast_std_ms": round(fast_std, 4),
        "speedup_x": round(speedup, 2),
    }

    out_path = AUX_DIR / "speccab_cpu_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"SpecCAB CPU Benchmark ({num_threads} threads): "
        f"Conv3d={conv3d_mean:.2f}+/-{conv3d_std:.2f} ms vs Fast={fast_mean:.2f}+/-{fast_std:.2f} ms "
        f"({speedup:.2f}x speedup, max|Delta|={max_abs_diff:.2e})"
    )


if __name__ == "__main__":
    main()
