"""
Physics-Guided Ultrasound Modules for PG-TZA-Net:
1. Exact Orthogonal 2D Haar Discrete Wavelet Transform (DWT2D / IDWT2D)
2. Wavelet-Frequency Speckle Suppression Module (WF-SSM)
3. Tri-Zone Anatomical Collaborative Attention (TZ-ACA) modeling:
   - Intra-lesional echogenicity zone (Z_in)
   - Perilesional boundary/spiculation halo zone (Z_peri)
   - Posterior acoustic shadowing/enhancement ray zone (Z_post)
"""

import math
from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2D(nn.Module):
    """Exact orthogonal 2D Haar Discrete Wavelet Transform implemented via grouped conv."""

    def __init__(self) -> None:
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        # Shape: (4, 1, 2, 2)
        kernels = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("kernels", kernels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        # Pad if odd spatial dims
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        weight = self.kernels.repeat(c, 1, 1, 1).to(dtype=x.dtype, device=x.device)
        out = F.conv2d(x, weight, bias=None, stride=2, groups=c)
        out = out.view(b, c, 4, out.shape[-2], out.shape[-1])
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class HaarIDWT2D(nn.Module):
    """Exact orthogonal 2D Inverse Haar Wavelet Transform via transposed grouped conv."""

    def __init__(self) -> None:
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        kernels = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("kernels", kernels)

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        b, c, h, w = ll.shape
        stacked = torch.stack([ll, lh, hl, hh], dim=2).reshape(b, 4 * c, h, w)
        weight = self.kernels.repeat(c, 1, 1, 1).to(dtype=ll.dtype, device=ll.device)
        rec = F.conv_transpose2d(stacked, weight, bias=None, stride=2, groups=c)
        if target_hw is not None:
            rec = rec[:, :, : target_hw[0], : target_hw[1]]
        return rec


class SEBlock(nn.Module):
    """Channel Squeeze-and-Excitation."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class WFSSM(nn.Module):
    """
    Wavelet-Frequency Speckle Suppression Module (WF-SSM).
    Decouples low-frequency structural parenchyma echogenicity from high-frequency
    multiplicative ultrasound speckle, applying spatially adaptive shrinkage-gating
    on (LH, HL, HH) subbands while preserving directional lesion boundaries.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dwt = HaarDWT2D()
        self.idwt = HaarIDWT2D()

        # Low-frequency structural enhancement (large-kernel DWConv + SE)
        self.ll_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            SEBlock(channels, reduction=4),
        )

        # Cross-subband energy context for spatially adaptive noise threshold estimation
        self.energy_fuse = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.thresh_lh = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.thresh_hl = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.thresh_hh = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        # Directional edge-preserving modulation for high-frequency subbands
        self.dir_lh = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.dir_hl = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.dir_hh = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.25)

    @staticmethod
    def _adaptive_shrinkage(
        subband: torch.Tensor, thresh_logit: torch.Tensor, dir_feat: torch.Tensor
    ) -> torch.Tensor:
        mag = subband.abs()
        mean_mag = mag.mean(dim=(-2, -1), keepdim=True) + 1e-6
        tau = torch.sigmoid(thresh_logit) * mean_mag
        shrunk = torch.sign(subband) * F.relu(mag - tau)
        return shrunk * (1.0 + torch.tanh(dir_feat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        ll, lh, hl, hh = self.dwt(x)

        ll_out = ll + self.ll_enhance(ll)

        energy_ctx = self.energy_fuse(torch.cat([ll, lh.abs(), hl.abs(), hh.abs()], dim=1))
        lh_out = self._adaptive_shrinkage(lh, self.thresh_lh(energy_ctx), self.dir_lh(lh))
        hl_out = self._adaptive_shrinkage(hl, self.thresh_hl(energy_ctx), self.dir_hl(hl))
        hh_out = self._adaptive_shrinkage(hh, self.thresh_hh(energy_ctx), self.dir_hh(hh))

        rec = self.idwt(ll_out, lh_out, hl_out, hh_out, target_hw=(h, w))
        return x + self.gamma * rec


class TriZoneAnatomicalAttention(nn.Module):
    """
    Tri-Zone Anatomical Collaborative Attention (TZ-ACA).
    Given multi-scale fused feature map F in R^{B x D x H x W} and predicted soft
    lesion probability mask M_hat in [0, 1]^{B x 1 x H x W}, constructs three
    clinically grounded ultrasound regions:
      1) Intra-lesional core zone (W_in): internal echogenicity & calcifications
      2) Perilesional halo/margin zone (W_peri): spiculation & boundary infiltration
      3) Posterior acoustic beam zone (W_post): axial shadowing / enhancement along +y
    Integrates zone tokens with a global parenchyma context token via Multi-Head
    Cross-Zone Self-Attention and gated residual aggregation.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        halo_kernel: int = 7,
        ray_length: int = 16,
        init_decay: float = 0.12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.halo_kernel = halo_kernel
        self.ray_length = ray_length
        # Learnable positive axial attenuation decay rate eta
        self.log_decay = nn.Parameter(torch.tensor(math.log(init_decay), dtype=torch.float32))

        self.zone_embed = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

        # Zone importance gating conditioned on global context + lesion area fraction
        self.zone_gate = nn.Sequential(
            nn.Linear(dim + 3, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 4),
            nn.Softmax(dim=-1),
        )

    def compute_tri_zones(
        self, mask_prob: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        mask_prob: (B, 1, H, W) in [0, 1]
        Returns: (w_in, w_peri, w_post), each (B, 1, H, W) in [0, 1]
        """
        k = self.halo_kernel
        pad = k // 2
        dilated = F.max_pool2d(mask_prob, kernel_size=k, stride=1, padding=pad)
        eroded = 1.0 - F.max_pool2d(1.0 - mask_prob, kernel_size=k, stride=1, padding=pad)

        w_in = mask_prob
        w_peri = torch.clamp(dilated - eroded, min=0.0, max=1.0)

        # Vectorized zero-loop downward axial ray propagation along +y (transducer at y=0)
        b, _, h, w = mask_prob.shape
        eta = torch.exp(self.log_decay).clamp(min=0.02, max=1.0)
        L = min(self.ray_length, h - 1)

        mp_pad = F.pad(mask_prob[:, :, : h - 1, :], (0, 0, L, 0), value=0.0)  # (B, 1, H+L-1, W)
        windows = mp_pad.unfold(dimension=2, size=L, step=1)  # (B, 1, H, W, L)
        deltas = torch.arange(L, 0, -1, device=mask_prob.device, dtype=mask_prob.dtype)
        decay_vec = torch.exp(-eta * deltas).view(1, 1, 1, 1, L)
        axial_envelope = (windows * decay_vec).amax(dim=-1)
        w_post = torch.clamp(axial_envelope * (1.0 - dilated), min=0.0, max=1.0)
        return w_in, w_peri, w_post

    @staticmethod
    def _masked_pool(feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # feat: (B, D, H, W), weight: (B, 1, H, W)
        denom = weight.sum(dim=(-2, -1)) + 1e-4  # (B, 1)
        num = (feat * weight).sum(dim=(-2, -1))  # (B, D)
        # Smooth fallback toward global mean if zone mass is near zero (e.g., Normal scan)
        mass_ratio = (weight.mean(dim=(-2, -1)) * 20.0).clamp(0.0, 1.0)
        global_mean = feat.mean(dim=(-2, -1))
        return mass_ratio * (num / denom) + (1.0 - mass_ratio) * global_mean

    def forward(
        self, feat: torch.Tensor, mask_prob: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w_in, w_peri, w_post = self.compute_tri_zones(mask_prob)

        z_glob = feat.mean(dim=(-2, -1))  # (B, D)
        z_in = self._masked_pool(feat, w_in)
        z_peri = self._masked_pool(feat, w_peri)
        z_post = self._masked_pool(feat, w_post)

        tokens = torch.stack([z_glob, z_in, z_peri, z_post], dim=1) + self.zone_embed
        normed = self.norm1(tokens)
        attn_out, attn_weights = self.attn(
            normed, normed, normed, need_weights=True, average_attn_weights=True
        )
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        area_stats = torch.cat(
            [
                w_in.mean(dim=(-2, -1)),
                w_peri.mean(dim=(-2, -1)),
                w_post.mean(dim=(-2, -1)),
            ],
            dim=-1,
        )  # (B, 3)
        gate_w = self.zone_gate(torch.cat([z_glob, area_stats], dim=-1))  # (B, 4)
        fused_vec = (tokens * gate_w.unsqueeze(-1)).sum(dim=1)  # (B, D)

        aux = {
            "w_in": w_in,
            "w_peri": w_peri,
            "w_post": w_post,
            "zone_gates": gate_w,
            "attn_weights": attn_weights,
            "zone_tokens": tokens,
        }
        return fused_vec, aux
