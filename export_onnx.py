"""
Export DSLAnet 1.2 (v2.0 Architecture) models to ONNX (Opset 17) for visual graph inspection in Netron.

Generates:
  1. onnx/dslanet_v2_fullcab_12blocks.onnx  (new v1.2 sweep architecture: use_cab_residual=True, stage_mode="per_4")
  2. onnx/dslanet_v2_E2_final_800ep.onnx     (verified trained checkpoint from results/E2_final_800ep/weights/best_model.pth)
"""

import json
import os
import sys

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.dslanet_v2 import DSLAnetV2
from utils.physics_v2 import CASSiPhysicsV2, get_cave_crf, get_standard_mask


class ONNXPhysicsAdapter(CASSiPhysicsV2):
    """ONNX-friendly physics operator adapter using standard Conv2d instead of unfold/einsum."""

    def __init__(self, mask_tensor: torch.Tensor, crf_np, num_bands: int = 31):
        super().__init__(mask_tensor, crf_np, num_bands=num_bands)
        self.register_buffer("crf_conv", self.crf.view(3, num_bands, 1, 1).contiguous())

    def shift_back(self, cassi_meas: torch.Tensor) -> torch.Tensor:
        return F.conv2d(cassi_meas.float(), self.shift_kernel)

    def project_rgb(self, hsi_cube: torch.Tensor) -> torch.Tensor:
        return F.conv2d(hsi_cube.float(), self.crf_conv)


class DSLAnetV2ONNXWrapper(nn.Module):
    """Wraps DSLAnetV2 and ONNXPhysicsAdapter into a clean 2-input -> 1-output graph for Netron."""

    def __init__(self, core_model: DSLAnetV2, physics_adapter: ONNXPhysicsAdapter):
        super().__init__()
        self.core_model = core_model
        self.physics_adapter = physics_adapter

    def forward(self, cassi_real: torch.Tensor, rgb_real: torch.Tensor) -> torch.Tensor:
        return self.core_model(cassi_real, rgb_real, self.physics_adapter, return_aux=False)


def export_and_verify(
    model: DSLAnetV2,
    out_path: str,
    seed: int = 42,
) -> float:
    model = model.cpu().eval()
    mask = get_standard_mask(256, seed=seed)
    crf = get_cave_crf()

    ref_physics = CASSiPhysicsV2(mask, crf).cpu().eval()
    onnx_physics = ONNXPhysicsAdapter(mask, crf).cpu().eval()
    wrapper = DSLAnetV2ONNXWrapper(model, onnx_physics).cpu().eval()

    torch.manual_seed(0)
    cassi_dummy = torch.rand(1, 1, 256, 286, dtype=torch.float32)
    rgb_dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32)

    with torch.no_grad():
        out_ref = model(cassi_dummy, rgb_dummy, ref_physics, return_aux=False)
        out_wrap = wrapper(cassi_dummy, rgb_dummy)
    max_diff = float((out_ref - out_wrap).abs().max().item())
    if max_diff >= 1e-5:
        raise AssertionError(f"ONNX wrapper parity check failed: max_abs_diff={max_diff:.6e}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.onnx.export(
        wrapper,
        (cassi_dummy, rgb_dummy),
        out_path,
        opset_version=17,
        do_constant_folding=True,
        input_names=["cassi_real", "rgb_real"],
        output_names=["hsi_cube"],
        dynamo=False,
    )

    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[ONNX OK] {out_path} ({size_kb:.1f} KB, parity max_abs_diff={max_diff:.2e})")
    return max_diff


def main() -> None:
    onnx_dir = os.path.join(REPO_ROOT, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)

    # 1. Export DSLAnet 1.2 fullcab 12-block sweep architecture
    torch.manual_seed(42)
    m_fullcab12 = DSLAnetV2(
        num_blocks=12,
        use_spatcab=True,
        use_speccab=True,
        use_mask_init=True,
        use_physics_feedback=True,
        use_prism_dilation=True,
        use_bn=False,
        use_ste_clamp=True,
        use_checkpoint=False,
        use_cab_residual=True,
        stage_mode="per_4",
    )
    export_and_verify(m_fullcab12, os.path.join(onnx_dir, "dslanet_v2_fullcab_12blocks.onnx"))

    # 2. Export verified trained E2_final_800ep checkpoint (backward-compatible legacy flags)
    e2_cfg_path = os.path.join(REPO_ROOT, "results", "E2_final_800ep", "config.json")
    e2_ckpt_path = os.path.join(REPO_ROOT, "results", "E2_final_800ep", "weights", "best_model.pth")
    with open(e2_cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    m_e2 = DSLAnetV2(
        num_blocks=cfg["blocks"],
        use_spatcab=cfg.get("use_spatcab", False),
        use_speccab=cfg.get("use_speccab", True),
        use_mask_init=cfg.get("use_mask_init", True),
        use_physics_feedback=cfg.get("use_physics_feedback", True),
        use_prism_dilation=cfg.get("use_prism_dilation", True),
        use_bn=cfg.get("use_bn", False),
        use_ste_clamp=cfg.get("use_ste_clamp", True),
        use_checkpoint=False,
        use_cab_residual=cfg.get("use_cab_residual", False),
        stage_mode=cfg.get("stage_mode", "legacy"),
    )
    m_e2.load_state_dict(torch.load(e2_ckpt_path, map_location="cpu", weights_only=True))
    export_and_verify(m_e2, os.path.join(onnx_dir, "dslanet_v2_E2_final_800ep.onnx"))


if __name__ == "__main__":
    main()
