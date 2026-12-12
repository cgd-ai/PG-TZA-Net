"""
Loss functions for PG-TZA-Net and SOTA baseline comparisons:
1. Decoupled Subjective Logic Dirichlet Evidential Loss:
   - Primary discriminative cross-entropy on zero-mean logits z_tilde (preserving full
     feature discrimination without KL gradient interference).
   - Digamma Bayes risk + annealed KL divergence on alpha_k = s_ev * Softmax_k(z_tilde) + 1
     (driving high evidence s_ev on confident accurate predictions and high vacuity u = K/S
     on ambiguous or misclassified scans).
2. Hybrid Segmentation Loss (Binary Cross-Entropy + Laplace-Smoothed Soft Dice)
3. Tri-Zone Jensen-Shannon Consistency Regularization Loss
"""

from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


def edl_kl_divergence(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    """KL( Dir(p | alpha) || Dir(p | 1) ), shape (B,)."""
    ones = torch.ones((1, num_classes), dtype=alpha.dtype, device=alpha.device)
    sum_alpha = alpha.sum(dim=-1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
        - torch.lgamma(ones.sum(dim=-1, keepdim=True))
        + torch.lgamma(ones).sum(dim=-1, keepdim=True)
    )
    second_term = (
        (alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha))
    ).sum(dim=-1, keepdim=True)
    return (first_term + second_term).squeeze(-1)


class EvidentialClassificationLoss(nn.Module):
    """
    Decoupled Subjective Logic Dirichlet Loss (Sensoy et al., NeurIPS 2018; Fu et al., MedIA 2026):
      alpha_k = s_ev * pi_k + 1,  S = s_ev + K,  u = K / S.
    """

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        annealing_epochs: int = 15,
        kl_scale: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.annealing_epochs = max(annealing_epochs, 1)
        self.kl_scale = kl_scale
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        s_ev: torch.Tensor,
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> Dict[str, torch.Tensor]:
        pi_det = F.softmax(logits.detach(), dim=-1)
        alpha = s_ev * pi_det + 1.0
        S = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / S
        uncertainty = float(self.num_classes) / S.squeeze(-1)

        y_onehot = F.one_hot(targets, num_classes=self.num_classes).float()
        digamma_loss = y_onehot * (torch.digamma(S) - torch.digamma(alpha))
        if self.class_weights is not None:
            w = self.class_weights.to(logits.device).unsqueeze(0)
            risk = (digamma_loss * w).sum(dim=-1)
        else:
            risk = digamma_loss.sum(dim=-1)

        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        kl = edl_kl_divergence(alpha_tilde, self.num_classes)
        anneal = min(1.0, float(epoch + 1) / float(self.annealing_epochs))
        edl_loss = (risk + anneal * self.kl_scale * kl).mean()

        return {
            "loss": edl_loss,
            "probs": probs,
            "uncertainty": uncertainty,
            "alpha": alpha,
        }


class SegmentationHybridLoss(nn.Module):
    """BCE + Laplace-Smoothed Soft Dice loss supporting normal (all-zero) masks."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        seg_logits: torch.Tensor,
        gt_mask: torch.Tensor,
        has_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if seg_logits.shape[-2:] != gt_mask.shape[-2:]:
            gt_mask = F.interpolate(gt_mask.float(), size=seg_logits.shape[-2:], mode="nearest")
        else:
            gt_mask = gt_mask.float()

        bce = F.binary_cross_entropy_with_logits(seg_logits, gt_mask, reduction="none").mean(
            dim=(1, 2, 3)
        )
        probs = torch.sigmoid(seg_logits)
        dims = (1, 2, 3)
        inter = (probs * gt_mask).sum(dim=dims)
        denom = probs.sum(dim=dims) + gt_mask.sum(dim=dims)
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)

        per_sample = self.bce_weight * bce + self.dice_weight * dice_loss
        if has_mask is not None:
            valid = has_mask.float().to(seg_logits.device)
            if valid.sum() > 0:
                return (per_sample * valid).sum() / valid.sum()
            return seg_logits.sum() * 0.0
        return per_sample.mean()


class PGTZATotalLoss(nn.Module):
    """
    Unified training objective for PG-TZA-Net:
      L_total = L_CE + lambda_edl * L_EDL + lambda_seg * L_seg + lambda_cons * L_cons
    """

    def __init__(
        self,
        num_classes: int,
        use_evidential: bool = True,
        lambda_edl: float = 0.30,
        lambda_seg: float = 0.65,
        lambda_cons: float = 0.15,
        class_weights: Optional[torch.Tensor] = None,
        annealing_epochs: int = 15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_evidential = use_evidential
        self.lambda_edl = lambda_edl
        self.lambda_seg = lambda_seg
        self.lambda_cons = lambda_cons

        self.ce = nn.CrossEntropyLoss(
            weight=class_weights.float() if class_weights is not None else None,
            label_smoothing=0.05,
        )
        if use_evidential:
            self.edl = EvidentialClassificationLoss(
                num_classes=num_classes,
                class_weights=class_weights,
                annealing_epochs=annealing_epochs,
            )

        self.seg_loss = SegmentationHybridLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        gt_mask: Optional[torch.Tensor] = None,
        has_mask: Optional[torch.Tensor] = None,
        epoch: int = 0,
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        loss_cls = self.ce(logits, targets)
        probs_sm = F.softmax(logits, dim=-1)

        if self.use_evidential and outputs.get("s_ev") is not None:
            edl_out = self.edl(logits, outputs["s_ev"], targets, epoch=epoch)
            loss_cls = loss_cls + self.lambda_edl * edl_out["loss"]

        total = loss_cls
        loss_seg = torch.tensor(0.0, device=logits.device)
        loss_cons = torch.tensor(0.0, device=logits.device)

        if (
            self.lambda_seg > 0.0
            and "seg_logits" in outputs
            and outputs["seg_logits"] is not None
            and gt_mask is not None
        ):
            loss_seg = self.seg_loss(outputs["seg_logits"], gt_mask, has_mask=has_mask)
            total = total + self.lambda_seg * loss_seg

        if (
            self.lambda_cons > 0.0
            and "aux_zone_logits" in outputs
            and outputs["aux_zone_logits"] is not None
        ):
            aux_logits = outputs["aux_zone_logits"]
            aux_probs = F.softmax(aux_logits, dim=-1)
            aux_ce = F.cross_entropy(aux_logits, targets)
            m = 0.5 * (probs_sm.detach() + aux_probs)
            js = 0.5 * (
                F.kl_div((m + 1e-7).log(), probs_sm.detach(), reduction="batchmean")
                + F.kl_div((m + 1e-7).log(), aux_probs, reduction="batchmean")
            )
            loss_cons = 0.5 * aux_ce + 0.5 * js
            total = total + self.lambda_cons * loss_cons

        return {
            "loss": total,
            "loss_cls": loss_cls,
            "loss_seg": loss_seg,
            "loss_cons": loss_cons,
        }
