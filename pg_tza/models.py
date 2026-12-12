"""
Model Zoo for Breast Ultrasound Recognition & Auxiliary Lesion Segmentation:
1. PG-TZA-Net (Proposed): Physics-Guided Tri-Zone Collaborative Network with Calibrated Uncertainty
2. Nine SOTA Comparison Baselines:
   - resnet50
   - densenet201
   - efficientnetv2_s
   - convnext_tiny
   - pvt_v2_b2
   - swinv2_tiny
   - inception_unet_mt (transfer-learning Inception encoder + U-Net multi-task)
   - emcad_mt (CVPR 2024 Multi-Scale Convolutional Attention Decoder multi-task)
   - ukan_mt (AAAI 2025 Kolmogorov-Arnold Spline/RBF Network multi-task)
"""

from typing import Dict, Tuple, Sequence, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .wavelet_physics import WFSSM, TriZoneAnatomicalAttention


class LightFPNSegDecoder(nn.Module):
    """Lightweight Feature Pyramid Segmentation Decoder outputting stride-4 mask logits."""

    def __init__(self, in_channels: Sequence[int], fpn_dim: int = 128) -> None:
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, kernel_size=1, bias=False) for c in in_channels])
        self.smooths = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, groups=fpn_dim, bias=False),
                    nn.BatchNorm2d(fpn_dim),
                    nn.GELU(),
                    nn.Conv2d(fpn_dim, fpn_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(fpn_dim),
                    nn.GELU(),
                )
                for _ in in_channels
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * len(in_channels), fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.GELU(),
        )
        self.seg_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.GELU(),
            nn.Conv2d(fpn_dim // 2, 1, kernel_size=1),
        )

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        lats = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(len(lats) - 1, 0, -1):
            lats[i - 1] = lats[i - 1] + F.interpolate(
                lats[i], size=lats[i - 1].shape[-2:], mode="bilinear", align_corners=False
            )
        outs = [sm(lat) for sm, lat in zip(self.smooths, lats)]
        target_hw = outs[0].shape[-2:]
        upsampled = [
            outs[0]
            if i == 0
            else F.interpolate(outs[i], size=target_hw, mode="bilinear", align_corners=False)
            for i in range(len(outs))
        ]
        fused_pyramid = self.fuse(torch.cat(upsampled, dim=1))
        seg_logits = self.seg_head(fused_pyramid)
        return fused_pyramid, seg_logits


class PGTZANet(nn.Module):
    """
    Proposed Physics-Guided Tri-Zone Collaborative Network (PG-TZA-Net).
    Supports modular ablation of:
      - use_wf_ssm: Wavelet-Frequency Speckle Suppression Module
      - use_seg_branch: Multi-scale FPN auxiliary segmentation
      - use_tz_aca: Tri-Zone Anatomical Collaborative Attention
      - active_zones: subset of ('in', 'peri', 'post') for zone-level ablation
      - use_evidential: Dirichlet Evidential uncertainty head vs standard Softmax head
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        fpn_dim: int = 160,
        use_wf_ssm: bool = True,
        use_seg_branch: bool = True,
        use_tz_aca: bool = True,
        active_zones: Tuple[str, ...] = ("in", "peri", "post"),
        use_evidential: bool = True,
        halo_kernel: int = 7,
        ray_length: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_wf_ssm = use_wf_ssm
        self.use_seg_branch = use_seg_branch
        self.use_tz_aca = use_tz_aca
        self.active_zones = active_zones
        self.use_evidential = use_evidential

        self.encoder = timm.create_model(
            backbone_name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3)
        )
        enc_chs = self.encoder.feature_info.channels()

        if use_wf_ssm:
            self.wf_ssm1 = WFSSM(enc_chs[0])
            self.wf_ssm2 = WFSSM(enc_chs[1])

        self.fpn_decoder = LightFPNSegDecoder(enc_chs, fpn_dim=fpn_dim)

        # High-level semantic projection merged with stride-4 FPN map
        self.deep_proj = nn.Sequential(
            nn.Conv2d(enc_chs[-1], fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.GELU(),
        )
        self.spatial_merge = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.GELU(),
        )

        if use_tz_aca:
            self.tz_aca = TriZoneAnatomicalAttention(
                dim=fpn_dim,
                num_heads=4,
                halo_kernel=halo_kernel,
                ray_length=ray_length,
                dropout=0.1,
            )
            self.aux_zone_head = nn.Linear(fpn_dim * 3, num_classes)

        cls_in_dim = enc_chs[-1] + fpn_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(cls_in_dim),
            nn.Dropout(dropout),
            nn.Linear(cls_in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )
        if use_evidential:
            self.evidence_head = nn.Sequential(
                nn.LayerNorm(cls_in_dim + num_classes + 1),
                nn.Linear(cls_in_dim + num_classes + 1, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
            )

    def predict_probs_and_uncertainty(
        self,
        logits: torch.Tensor,
        s_ev: Optional[torch.Tensor] = None,
        temp: float = 1.0,
        ev_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_evidential and s_ev is not None:
            pi = F.softmax(logits / temp, dim=-1)
            alpha = (ev_scale * s_ev) * pi + 1.0
            S = alpha.sum(dim=-1, keepdim=True)
            probs = alpha / S
            uncertainty = float(self.num_classes) / S.squeeze(-1)
        else:
            probs = F.softmax(logits / temp, dim=-1)
            ent = -(probs * (probs + 1e-8).log()).sum(dim=-1)
            uncertainty = ent / math.log(float(self.num_classes))
        return probs, uncertainty

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        input_hw = x.shape[-2:]
        feats = list(self.encoder(x))
        # Ensure NCHW layout (some timm ViT/Swin models return NHWC if not careful)
        for idx, f in enumerate(feats):
            if f.ndim == 4 and f.shape[-1] == self.encoder.feature_info.channels()[idx] and f.shape[1] != f.shape[-1]:
                feats[idx] = f.permute(0, 3, 1, 2).contiguous()

        if self.use_wf_ssm:
            feats[0] = self.wf_ssm1(feats[0])
            feats[1] = self.wf_ssm2(feats[1])

        fpn_feat, seg_logits_s4 = self.fpn_decoder(feats)
        seg_logits = F.interpolate(seg_logits_s4, size=input_hw, mode="bilinear", align_corners=False)

        deep_up = F.interpolate(
            self.deep_proj(feats[-1]), size=fpn_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        rich_feat = self.spatial_merge(torch.cat([fpn_feat, deep_up], dim=1))
        deep_gap = feats[-1].mean(dim=(-2, -1))

        aux_zone_logits = None
        aux_dict: Dict[str, Optional[torch.Tensor]] = {}

        if self.use_tz_aca:
            if self.use_seg_branch:
                mask_prob = torch.sigmoid(seg_logits_s4)
            else:
                # Self-attention saliency map fallback when seg supervision is disabled
                mask_prob = torch.sigmoid(rich_feat.mean(dim=1, keepdim=True))

            w_in, w_peri, w_post = self.tz_aca.compute_tri_zones(mask_prob)
            # Support zone-subset ablation
            if "in" not in self.active_zones:
                w_in = torch.zeros_like(w_in)
            if "peri" not in self.active_zones:
                w_peri = torch.zeros_like(w_peri)
            if "post" not in self.active_zones:
                w_post = torch.zeros_like(w_post)

            z_glob = rich_feat.mean(dim=(-2, -1))
            z_in = self.tz_aca._masked_pool(rich_feat, w_in)
            z_peri = self.tz_aca._masked_pool(rich_feat, w_peri)
            z_post = self.tz_aca._masked_pool(rich_feat, w_post)

            tokens = torch.stack([z_glob, z_in, z_peri, z_post], dim=1) + self.tz_aca.zone_embed
            normed = self.tz_aca.norm1(tokens)
            attn_out, attn_weights = self.tz_aca.attn(
                normed, normed, normed, need_weights=True, average_attn_weights=True
            )
            tokens = tokens + attn_out
            tokens = tokens + self.tz_aca.ffn(self.tz_aca.norm2(tokens))

            area_stats = torch.cat(
                [w_in.mean(dim=(-2, -1)), w_peri.mean(dim=(-2, -1)), w_post.mean(dim=(-2, -1))], dim=-1
            )
            gate_w = self.tz_aca.zone_gate(torch.cat([z_glob, area_stats], dim=-1))
            tz_vec = (tokens * gate_w.unsqueeze(-1)).sum(dim=1)
            aux_zone_logits = self.aux_zone_head(torch.cat([z_in, z_peri, z_post], dim=-1))

            aux_dict = {
                "w_in": w_in,
                "w_peri": w_peri,
                "w_post": w_post,
                "z_glob": z_glob,
                "z_in": z_in,
                "z_peri": z_peri,
                "z_post": z_post,
                "zone_gates": gate_w,
                "attn_weights": attn_weights,
            }
        else:
            tz_vec = rich_feat.mean(dim=(-2, -1))

        cls_feat = torch.cat([deep_gap, tz_vec], dim=-1)
        raw_logits = self.classifier(cls_feat)
        logits = raw_logits - raw_logits.mean(dim=-1, keepdim=True)

        s_ev = None
        if self.use_evidential:
            pi_det = F.softmax(logits.detach(), dim=-1)
            norm_ent = -(pi_det * (pi_det + 1e-8).log()).sum(dim=-1, keepdim=True) / math.log(float(self.num_classes))
            conf_cue = 1.0 - norm_ent
            feat_sg = 0.05 * cls_feat + 0.95 * cls_feat.detach()
            ev_in = torch.cat([feat_sg, logits.detach(), conf_cue], dim=-1)
            s_ev = F.softplus(self.evidence_head(ev_in)) * 8.0 + 0.5

        probs, uncertainty = self.predict_probs_and_uncertainty(logits, s_ev=s_ev)

        return {
            "logits": logits,
            "s_ev": s_ev,
            "probs": probs,
            "uncertainty": uncertainty,
            "seg_logits": seg_logits if self.use_seg_branch else None,
            "aux_zone_logits": aux_zone_logits,
            "last_spatial_feat": rich_feat,
            **aux_dict,
        }


# ==============================================================================
# Baseline Architectures
# ==============================================================================
import math


class TimmClassifierBaseline(nn.Module):
    """Standard single-task CNN / Vision Transformer classifier wrapper."""

    def __init__(self, model_name: str, num_classes: int = 2, pretrained: bool = True, img_size: int = 256) -> None:
        super().__init__()
        self.num_classes = num_classes
        kwargs = {"pretrained": pretrained, "num_classes": num_classes, "drop_rate": 0.2}
        if "swin" in model_name or "vit" in model_name or "deit" in model_name:
            kwargs["img_size"] = img_size
        try:
            self.net = timm.create_model(model_name, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            self.net = timm.create_model(model_name, **kwargs)

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        logits = self.net(x)
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * (probs + 1e-8).log()).sum(dim=-1) / math.log(float(self.num_classes))
        return {
            "logits": logits,
            "probs": probs,
            "uncertainty": ent,
            "seg_logits": None,
            "aux_zone_logits": None,
        }


class MultiScaleConvAttentionBlock(nn.Module):
    """EMCAD-style Multi-Scale Depthwise Convolution + Channel/Spatial Gated Attention (CVPR 2024)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.spatial_gate = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = F.gelu(self.bn(self.dw3(x) + self.dw5(x) + self.dw7(x)))
        ms = self.pw(ms)
        avg_out = ms.mean(dim=1, keepdim=True)
        max_out = ms.amax(dim=1, keepdim=True)
        sa = torch.sigmoid(self.spatial_gate(torch.cat([avg_out, max_out], dim=1)))
        return x + ms * sa


class KANLinear(nn.Module):
    """Gaussian Radial Basis Function Kolmogorov-Arnold Layer (FastKAN / U-KAN formulation, AAAI 2025)."""

    def __init__(self, in_features: int, out_features: int, num_grids: int = 8) -> None:
        super().__init__()
        self.base_linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(in_features)
        grid = torch.linspace(-2.0, 2.0, num_grids)
        self.register_buffer("grid", grid)
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features * num_grids) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_linear(F.silu(x))
        x_norm = self.norm(x).unsqueeze(-1)  # (..., in, 1)
        basis = torch.exp(-((x_norm - self.grid) ** 2))  # (..., in, G)
        basis_flat = basis.reshape(*x.shape[:-1], -1)
        spline = F.linear(basis_flat, self.spline_weight)
        return base + spline


class MultiTaskEncoderDecoderBaseline(nn.Module):
    """
    Unified Multi-Task Segmentation + Classification Baseline supporting:
      - 'inception_unet_mt': InceptionV3/InceptionNeXt transfer-learning U-Net + ClsHead
      - 'emcad_mt': PVT-v2-B1/ResNet34 + EMCAD multi-scale convolutional attention decoder
      - 'ukan_mt': Conv/Tokenized KAN bottleneck U-Net + KAN classification head
    """

    def __init__(self, variant: str, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.variant = variant
        self.num_classes = num_classes

        if variant == "inception_unet_mt":
            enc_name = "inception_v3"
            out_idx = (0, 1, 2, 3)
        elif variant == "emcad_mt":
            enc_name = "pvt_v2_b1"
            out_idx = (0, 1, 2, 3)
        elif variant == "ukan_mt":
            enc_name = "resnet34"
            out_idx = (1, 2, 3, 4)
        else:
            raise ValueError(f"Unknown multi-task baseline variant: {variant}")

        self.encoder = timm.create_model(enc_name, pretrained=pretrained, features_only=True, out_indices=out_idx)
        chs = self.encoder.feature_info.channels()
        dec_dim = 128

        self.fpn = LightFPNSegDecoder(chs, fpn_dim=dec_dim)

        if variant == "emcad_mt":
            self.refine = MultiScaleConvAttentionBlock(dec_dim)
            self.cls_head = nn.Sequential(
                nn.Linear(chs[-1] + dec_dim, 192),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(192, num_classes),
            )
        elif variant == "ukan_mt":
            self.kan_spatial = KANLinear(dec_dim, dec_dim, num_grids=6)
            self.cls_head = nn.Sequential(
                KANLinear(chs[-1] + dec_dim, 128, num_grids=8),
                nn.Dropout(0.2),
                KANLinear(128, num_classes, num_grids=8),
            )
        else:
            self.refine = nn.Sequential(
                nn.Conv2d(dec_dim, dec_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(dec_dim),
                nn.ReLU(inplace=True),
            )
            self.cls_head = nn.Sequential(
                nn.Linear(chs[-1] + dec_dim, 192),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(192, num_classes),
            )

        self.seg_out = nn.Conv2d(dec_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        hw = x.shape[-2:]
        feats = list(self.encoder(x))
        for idx, f in enumerate(feats):
            if f.ndim == 4 and f.shape[-1] == self.encoder.feature_info.channels()[idx] and f.shape[1] != f.shape[-1]:
                feats[idx] = f.permute(0, 3, 1, 2).contiguous()

        dec_feat, _ = self.fpn(feats)
        if self.variant == "ukan_mt":
            b, c, h, w = dec_feat.shape
            tokens = dec_feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
            dec_feat = self.kan_spatial(tokens).reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        else:
            dec_feat = self.refine(dec_feat)

        seg_logits = F.interpolate(self.seg_out(dec_feat), size=hw, mode="bilinear", align_corners=False)
        mask_prob = torch.sigmoid(self.seg_out(dec_feat))
        lesion_pooled = (dec_feat * mask_prob).sum(dim=(-2, -1)) / (mask_prob.sum(dim=(-2, -1)) + 1e-4)
        cls_vec = torch.cat([feats[-1].mean(dim=(-2, -1)), 0.5 * dec_feat.mean(dim=(-2, -1)) + 0.5 * lesion_pooled], dim=-1)
        logits = self.cls_head(cls_vec)
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * (probs + 1e-8).log()).sum(dim=-1) / math.log(float(self.num_classes))

        return {
            "logits": logits,
            "probs": probs,
            "uncertainty": ent,
            "seg_logits": seg_logits,
            "aux_zone_logits": None,
        }


def build_model(
    arch_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    img_size: int = 256,
    **kwargs,
) -> nn.Module:
    """Factory function for PG-TZA-Net, its ablations, and 9 SOTA baselines."""
    arch = arch_name.lower()
    if arch == "pg_tza_net":
        return PGTZANet(num_classes=num_classes, pretrained=pretrained, **kwargs)
    elif arch == "resnet50":
        return TimmClassifierBaseline("resnet50", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch == "densenet201":
        return TimmClassifierBaseline("densenet201", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch == "efficientnetv2_s":
        return TimmClassifierBaseline("tf_efficientnetv2_s.in21k_ft_in1k", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch == "convnext_tiny":
        return TimmClassifierBaseline("convnext_tiny", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch == "pvt_v2_b2":
        return TimmClassifierBaseline("pvt_v2_b2", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch == "swinv2_tiny":
        return TimmClassifierBaseline("swinv2_tiny_window8_256", num_classes=num_classes, pretrained=pretrained, img_size=img_size)
    elif arch in ("inception_unet_mt", "emcad_mt", "ukan_mt"):
        return MultiTaskEncoderDecoderBaseline(arch, num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

