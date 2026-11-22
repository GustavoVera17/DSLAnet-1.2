import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from utils.physics_v2 import CASSiPhysicsV2, ste_clamp01


class SEBlockV2(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatCABV2(nn.Module):
    def __init__(self, in_channels: int = 16, bias: bool = False):
        super().__init__()
        s1 = in_channels // 3
        s2 = in_channels // 3
        s3 = in_channels - s1 - s2
        self.split_sizes = [s1, s2, s3]

        self.conv_g1 = nn.Conv2d(s1, s1, kernel_size=3, padding=1, groups=s1, bias=False)
        self.conv_g2 = nn.Conv2d(s2, s2, kernel_size=5, padding=2, groups=s2, bias=False)
        self.conv_g3 = nn.Conv2d(s3, s3, kernel_size=7, padding=3, groups=s3, bias=False)
        self.pointwise = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3 = torch.split(x, self.split_sizes, dim=1)
        out = torch.cat([self.conv_g1(x1), self.conv_g2(x2), self.conv_g3(x3)], dim=1)
        return self.pointwise(out)


class SpecCABFast(nn.Module):
    """Mathematically equivalent Toeplitz 1x1 Conv2d formulation of SpecCAB (18 params, >20x faster)."""

    def __init__(self, num_bands: int = 31):
        super().__init__()
        self.num_bands = num_bands
        self.w3 = nn.Parameter(torch.empty(3))
        self.w5 = nn.Parameter(torch.empty(5))
        self.w7 = nn.Parameter(torch.empty(7))
        self.pw = nn.Parameter(torch.empty(3))

        c = torch.arange(num_bands)
        diff = c.unsqueeze(0) - c.unsqueeze(1) + 3
        valid = (diff >= 0) & (diff < 7)
        idx = torch.where(valid, diff, torch.full_like(diff, 7))
        self.register_buffer("toeplitz_idx", idx)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.uniform_(self.w3, -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        nn.init.uniform_(self.w5, -1.0 / math.sqrt(5.0), 1.0 / math.sqrt(5.0))
        nn.init.uniform_(self.w7, -1.0 / math.sqrt(7.0), 1.0 / math.sqrt(7.0))
        nn.init.uniform_(self.pw, -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))

    @torch.no_grad()
    def load_from_conv3d(self, spec_cab_3d: nn.Module):
        self.w3.copy_(spec_cab_3d.conv3.weight.view(-1))
        self.w5.copy_(spec_cab_3d.conv5.weight.view(-1))
        self.w7.copy_(spec_cab_3d.conv7.weight.view(-1))
        self.pw.copy_(spec_cab_3d.pointwise.weight.view(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k7 = (
            self.pw[0] * F.pad(self.w3, (2, 2))
            + self.pw[1] * F.pad(self.w5, (1, 1))
            + self.pw[2] * self.w7
        )
        k_pad = F.pad(k7, (0, 1))
        weight = k_pad[self.toeplitz_idx].unsqueeze(-1).unsqueeze(-1)
        return F.conv2d(x, weight)


class ABACBlockV1Fast(nn.Module):
    """Exact parameter-matched ABAC block using SpecCABFast."""

    def __init__(self, ch_hsi: int = 31, ch_rgb: int = 16, use_spatcab: bool = False, use_speccab: bool = True):
        super().__init__()
        self.use_spatcab = use_spatcab
        self.use_speccab = use_speccab

        self.rgb_conv1 = nn.Conv2d(ch_rgb + 1, ch_rgb, kernel_size=3, padding=1, padding_mode="reflect")
        self.rgb_act = nn.LeakyReLU(0.2, inplace=True)
        self.rgb_conv2 = nn.Conv2d(ch_rgb, ch_rgb, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_spatcab:
            self.spatial_scab = SpatCABV2(ch_rgb)

        self.gamma_conv = nn.Conv2d(ch_rgb, ch_hsi, kernel_size=3, padding=1)
        self.beta_conv = nn.Conv2d(ch_rgb, ch_hsi, kernel_size=3, padding=1)

        self.hsi_depthwise = nn.Conv2d(ch_hsi, ch_hsi, kernel_size=3, padding=1, groups=ch_hsi, bias=False)
        self.hsi_bn = nn.BatchNorm2d(ch_hsi)
        self.hsi_pointwise = nn.Conv2d(ch_hsi, ch_hsi, kernel_size=1, bias=False)
        self.hsi_act = nn.ReLU(inplace=True)
        self.se = SEBlockV2(ch_hsi, reduction=4)
        if self.use_speccab:
            self.spectral_scab = SpecCABFast(ch_hsi)

    def forward(self, x_hsi: torch.Tensor, x_rgb: torch.Tensor):
        res_hsi = x_hsi
        res_rgb = x_rgb

        uncertainty = torch.std(x_hsi.float(), dim=1, keepdim=True).to(x_hsi.dtype)
        rgb_fused = torch.cat([x_rgb, uncertainty], dim=1)
        out_rgb = self.rgb_act(self.rgb_conv1(rgb_fused))
        out_rgb = self.rgb_conv2(out_rgb)

        gamma = self.gamma_conv(out_rgb)
        beta = self.beta_conv(out_rgb)

        out_hsi = self.hsi_depthwise(x_hsi)
        out_hsi = self.hsi_bn(out_hsi)
        out_hsi = out_hsi * (1 + gamma) + beta
        out_hsi = self.hsi_act(out_hsi)
        out_hsi = self.hsi_pointwise(out_hsi)
        out_hsi = self.se(out_hsi)
        if self.use_speccab:
            out_hsi = self.spectral_scab(out_hsi)
        out_hsi_final = out_hsi + res_hsi

        if self.use_spatcab:
            out_rgb = self.spatial_scab(out_rgb)
        out_rgb_final = out_rgb + res_rgb
        return out_hsi_final, out_rgb_final


class DSLAnetV1Fast(nn.Module):
    """Exact 197,304-param DSLAnet-1.1 architecture with fast SpecCAB and optional STE [0, 1] clamp."""

    def __init__(
        self,
        num_bands: int = 31,
        num_rgb_features: int = 16,
        num_blocks: int = 12,
        use_spatcab: bool = False,
        use_speccab: bool = True,
        use_ste_clamp: bool = False,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.use_ste_clamp = use_ste_clamp
        self.use_checkpoint = use_checkpoint

        self.head_hsi = nn.Conv2d(num_bands, num_bands, kernel_size=3, padding=1, padding_mode="reflect")
        self.head_rgb = nn.Conv2d(3, num_rgb_features, kernel_size=3, padding=1, padding_mode="reflect")
        self.blocks = nn.ModuleList([
            ABACBlockV1Fast(num_bands, num_rgb_features, use_spatcab=use_spatcab, use_speccab=use_speccab)
            for _ in range(num_blocks)
        ])
        self.tail_hsi = SpatCABV2(num_bands, bias=False)

    def forward(self, cassi_real: torch.Tensor, rgb_real: torch.Tensor, physics: CASSiPhysicsV2) -> torch.Tensor:
        cassi_shiftback = physics.shift_back(cassi_real).to(rgb_real.dtype)
        x_hsi = self.head_hsi(cassi_shiftback)
        x_rgb = self.head_rgb(rgb_real)

        for block in self.blocks:
            if self.training and self.use_checkpoint:
                x_hsi, x_rgb = checkpoint(block, x_hsi, x_rgb, use_reentrant=False)
            else:
                x_hsi, x_rgb = block(x_hsi, x_rgb)

        out = self.tail_hsi(x_hsi)
        if self.use_ste_clamp:
            out = ste_clamp01(out)
        return out


class ABACBlockV2(nn.Module):
    """DSLAnet 2.0 dual-branch block with horizontal prism dilation, LayerScale, residual CAB, and stage aux RGB."""

    def __init__(
        self,
        block_idx: int,
        ch_hsi: int = 31,
        ch_rgb: int = 16,
        use_spatcab: bool = False,
        use_speccab: bool = True,
        use_physics_feedback: bool = True,
        use_prism_dilation: bool = True,
        use_bn: bool = False,
        use_cab_residual: bool = True,
    ):
        super().__init__()
        self.block_idx = block_idx
        self.use_spatcab = use_spatcab
        self.use_speccab = use_speccab
        self.use_physics_feedback = use_physics_feedback
        self.use_bn = use_bn
        self.use_cab_residual = use_cab_residual

        rgb_in_ch = ch_rgb + (3 if use_physics_feedback else 1)
        self.rgb_conv1 = nn.Conv2d(rgb_in_ch, ch_rgb, kernel_size=3, padding=1, padding_mode="reflect")
        self.rgb_act = nn.GELU() if not use_bn else nn.LeakyReLU(0.2, inplace=True)
        self.rgb_conv2 = nn.Conv2d(ch_rgb, ch_rgb, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_spatcab:
            self.spatial_scab = SpatCABV2(ch_rgb, bias=(use_cab_residual and not use_bn))
            if self.use_cab_residual:
                self.spat_scale = nn.Parameter(torch.full((1, ch_rgb, 1, 1), 0.2))

        self.gamma_conv = nn.Conv2d(ch_rgb, ch_hsi, kernel_size=3, padding=1)
        self.beta_conv = nn.Conv2d(ch_rgb, ch_hsi, kernel_size=3, padding=1)

        d = [1, 2, 4, 8][block_idx % 4] if use_prism_dilation else 1
        self.hsi_depthwise = nn.Conv2d(
            ch_hsi,
            ch_hsi,
            kernel_size=3,
            padding=(1, d),
            dilation=(1, d),
            groups=ch_hsi,
            padding_mode="reflect",
            bias=not use_bn,
        )
        if self.use_bn:
            self.hsi_bn = nn.BatchNorm2d(ch_hsi)
        self.hsi_pointwise = nn.Conv2d(ch_hsi, ch_hsi, kernel_size=1, bias=not use_bn)
        self.hsi_act = nn.GELU() if not use_bn else nn.ReLU(inplace=True)
        self.se = SEBlockV2(ch_hsi, reduction=4)
        if self.use_speccab:
            self.spectral_scab = SpecCABFast(ch_hsi)
            if self.use_cab_residual:
                self.spec_scale = nn.Parameter(torch.full((1, ch_hsi, 1, 1), 0.2))

        if not self.use_bn:
            self.res_scale = nn.Parameter(torch.full((1, ch_hsi, 1, 1), 0.2))
            self.rgb_scale = nn.Parameter(torch.full((1, ch_rgb, 1, 1), 0.2))
            with torch.no_grad():
                self.gamma_conv.weight.mul_(0.1)
                self.gamma_conv.bias.zero_()
                self.beta_conv.weight.mul_(0.1)
                self.beta_conv.bias.zero_()

    def forward(self, feat_hsi: torch.Tensor, feat_rgb: torch.Tensor, aux_rgb: torch.Tensor = None):
        if not self.use_physics_feedback:
            aux_rgb = torch.std(feat_hsi.float(), dim=1, keepdim=True).to(feat_rgb.dtype)

        res_rgb = feat_rgb
        rgb_fused = torch.cat([feat_rgb, aux_rgb], dim=1)
        out_rgb = self.rgb_act(self.rgb_conv1(rgb_fused))
        out_rgb = self.rgb_conv2(out_rgb)
        if self.use_spatcab and self.use_cab_residual:
            out_rgb = out_rgb + self.spat_scale * self.spatial_scab(self.rgb_act(out_rgb))

        gamma = self.gamma_conv(out_rgb)
        beta = self.beta_conv(out_rgb)
        if not self.use_bn:
            gamma = torch.tanh(gamma)

        out_hsi = self.hsi_depthwise(feat_hsi)
        if self.use_bn:
            out_hsi = self.hsi_bn(out_hsi)
        out_hsi = out_hsi * (1.0 + gamma) + beta
        out_hsi = self.hsi_act(out_hsi)
        out_hsi = self.hsi_pointwise(out_hsi)
        out_hsi = self.se(out_hsi)
        if self.use_speccab:
            if self.use_cab_residual:
                out_hsi = out_hsi + self.spec_scale * self.spectral_scab(out_hsi)
            else:
                out_hsi = self.spectral_scab(out_hsi)

        if self.use_bn:
            feat_hsi_final = feat_hsi + out_hsi
        else:
            feat_hsi_final = feat_hsi + self.res_scale * out_hsi

        if self.use_spatcab and not self.use_cab_residual:
            out_rgb = self.spatial_scab(out_rgb)
        if self.use_bn:
            feat_rgb_final = res_rgb + out_rgb
        else:
            feat_rgb_final = res_rgb + self.rgb_scale * out_rgb

        return feat_hsi_final, feat_rgb_final


class DSLAnetV2(nn.Module):
    """Modular multi-stage DSLAnet 2.0 (< 1.5 MB FP32, feature-space physics error feedback)."""

    def __init__(
        self,
        num_bands: int = 31,
        num_rgb_features: int = 16,
        num_blocks: int = 12,
        use_spatcab: bool = False,
        use_speccab: bool = True,
        use_mask_init: bool = True,
        use_physics_feedback: bool = True,
        use_prism_dilation: bool = True,
        use_bn: bool = False,
        use_ste_clamp: bool = True,
        use_checkpoint: bool = False,
        unfold_stride: int = 1,
        use_cab_residual: bool = True,
        stage_mode: str = "per_4",
    ):
        super().__init__()
        del unfold_stride  # Retained in signature for config backward compatibility
        if stage_mode not in ("per_4", "legacy"):
            raise ValueError(f"Unsupported stage_mode: {stage_mode}")
        self.use_mask_init = use_mask_init
        self.use_physics_feedback = use_physics_feedback
        self.use_ste_clamp = use_ste_clamp
        self.use_checkpoint = use_checkpoint
        self.use_cab_residual = use_cab_residual
        self.stage_mode = stage_mode

        if self.use_mask_init:
            self.head_proj = nn.Conv2d(num_bands + 1, num_bands, kernel_size=3, padding=1, padding_mode="reflect")
            self.head_demix = nn.Sequential(
                nn.GELU(),
                nn.Conv2d(
                    num_bands,
                    num_bands,
                    kernel_size=(1, num_bands),
                    padding=(0, num_bands // 2),
                    groups=num_bands,
                    padding_mode="reflect",
                ),
                nn.Conv2d(num_bands, num_bands, kernel_size=1),
            )
            self.head_demix_scale = nn.Parameter(torch.full((1, num_bands, 1, 1), 0.1))
            self.tail_hsi = SpatCABV2(num_bands, bias=True)
        else:
            self.head_hsi = nn.Conv2d(num_bands, num_bands, kernel_size=3, padding=1, padding_mode="reflect")
            self.tail_hsi = SpatCABV2(num_bands, bias=False)

        self.head_rgb = nn.Conv2d(3, num_rgb_features, kernel_size=3, padding=1, padding_mode="reflect")

        self.blocks = nn.ModuleList([
            ABACBlockV2(
                block_idx=idx,
                ch_hsi=num_bands,
                ch_rgb=num_rgb_features,
                use_spatcab=use_spatcab,
                use_speccab=use_speccab,
                use_physics_feedback=use_physics_feedback,
                use_prism_dilation=use_prism_dilation,
                use_bn=use_bn,
                use_cab_residual=use_cab_residual,
            )
            for idx in range(num_blocks)
        ])

        if stage_mode == "per_4":
            self.stage_cuts = list(range(3, num_blocks - 1, 4))
        elif num_blocks >= 6:
            self.stage_cuts = [num_blocks // 3 - 1, (2 * num_blocks) // 3 - 1]
        elif num_blocks >= 4:
            self.stage_cuts = [num_blocks // 2 - 1]
        else:
            self.stage_cuts = []

        self.cut_to_stage = {cut_idx: s_idx for s_idx, cut_idx in enumerate(self.stage_cuts)}

        if self.use_physics_feedback and len(self.stage_cuts) > 0:
            self.hsi_err_fuse = nn.ModuleList([
                nn.Conv2d(num_bands, num_bands, kernel_size=1, bias=False)
                for _ in self.stage_cuts
            ])
            self.rgb_err_fuse = nn.ModuleList([
                nn.Conv2d(3, num_rgb_features, kernel_size=1, bias=False)
                for _ in self.stage_cuts
            ])

    def _decode_cube(self, feat_hsi: torch.Tensor) -> torch.Tensor:
        out = self.tail_hsi(feat_hsi)
        if self.use_ste_clamp:
            out = ste_clamp01(out)
        return out

    def forward(
        self,
        cassi_real: torch.Tensor,
        rgb_real: torch.Tensor,
        physics: CASSiPhysicsV2,
        return_aux: bool = False,
    ):
        if self.use_mask_init:
            sb_cal = (physics.shift_back(cassi_real) / physics.phi_scale).to(rgb_real.dtype)
            b, _, h, w = sb_cal.shape
            mask_b = physics.mask.expand(b, 1, h, w).to(sb_cal.dtype)
            h0 = self.head_proj(torch.cat([sb_cal, mask_b], dim=1))
            feat_hsi = h0 + self.head_demix_scale * self.head_demix(h0)
        else:
            sb_raw = physics.shift_back(cassi_real).to(rgb_real.dtype)
            feat_hsi = self.head_hsi(sb_raw)

        feat_rgb = self.head_rgb(rgb_real)
        curr_aux_rgb = rgb_real if self.use_physics_feedback else None
        aux_cubes = []

        for idx, block in enumerate(self.blocks):
            if self.training and self.use_checkpoint:
                feat_hsi, feat_rgb = checkpoint(block, feat_hsi, feat_rgb, curr_aux_rgb, use_reentrant=False)
            else:
                feat_hsi, feat_rgb = block(feat_hsi, feat_rgb, curr_aux_rgb)

            if self.use_physics_feedback and idx in self.cut_to_stage:
                s_idx = self.cut_to_stage[idx]
                x_s = self._decode_cube(feat_hsi)
                aux_cubes.append(x_s)
                err_cassi = physics.gap_residual(x_s, cassi_real)
                err_rgb = rgb_real.float() - physics.project_rgb(x_s)
                feat_hsi = feat_hsi + self.hsi_err_fuse[s_idx](err_cassi.to(feat_hsi.dtype))
                feat_rgb = feat_rgb + self.rgb_err_fuse[s_idx](err_rgb.to(feat_rgb.dtype))
                curr_aux_rgb = err_rgb.to(feat_rgb.dtype)

        out = self._decode_cube(feat_hsi)
        if return_aux and self.use_physics_feedback:
            return out, aux_cubes
        return out
