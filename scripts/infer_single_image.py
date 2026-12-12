#!/usr/bin/env python3
"""
Single-Image Clinical Inference & Interpretability Demo for PG-TZA-Net.
Requires ONLY a raw 2D B-mode ultrasound image (zero manual ROI/mask prompt needed!).
Outputs calibrated malignancy probability, Dirichlet epistemic vacuity u = K/S,
automatic lesion segmentation contour, and Tri-Zone anatomical overlay.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pg_tza.models import build_model
from pg_tza.datasets import gpu_normalize_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PG-TZA-Net inference on a single ultrasound image.")
    parser.add_argument("--image", required=True, help="Path to input B-mode ultrasound image (.png/.jpg).")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (e.g. checkpoints/busbra_pg_tza_net_f0.pt).")
    parser.add_argument("--num-classes", type=int, default=2, choices=[2, 3])
    parser.add_argument("--defer-threshold", type=float, default=0.18, help="Vacuity threshold u above which expert review is advised.")
    parser.add_argument("--out-vis", default="inference_result.png", help="Output visualization image path.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    img_pil = Image.open(args.image).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    img_np = np.asarray(img_pil, dtype=np.uint8)

    model = build_model("pg_tza_net", num_classes=args.num_classes, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    cal_temp = float(ckpt.get("cal_temp", 1.0)) if isinstance(ckpt, dict) else 1.0
    ev_scale = float(ckpt.get("evidence_scale", 1.0)) if isinstance(ckpt, dict) else 1.0
    model.load_state_dict(state_dict)
    model.eval()

    x_01 = torch.from_numpy(img_np.transpose(2, 0, 1)[None]).float().to(device) / 255.0
    x = gpu_normalize_eval(x_01)

    with torch.no_grad():
        out = model(x)
        probs, unc = model.predict_probs_and_uncertainty(
            out["logits"].float(), s_ev=out["s_ev"].float(), temp=cal_temp, ev_scale=ev_scale
        )
        probs_np = probs[0].cpu().numpy()
        unc_val = float(unc[0].item())
        seg_prob = torch.sigmoid(out["seg_logits"].float())[0, 0].cpu().numpy()
        w_in = F.interpolate(out["w_in"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        w_peri = F.interpolate(out["w_peri"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        w_post = F.interpolate(out["w_post"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy() if device.type == "cpu" else F.interpolate(out["w_post"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    cls_names = ["Benign", "Malignant"] if args.num_classes == 2 else ["Normal", "Benign", "Malignant"]
    pred_idx = int(probs_np.argmax())
    triage = "REFER TO SENIOR RADIOLOGIST (High Uncertainty)" if unc_val >= args.defer_threshold else "AUTOMATED REPORT (Confident)"

    print("=" * 64)
    print(f"Input Scan        : {args.image}")
    print(f"Predicted Class   : {cls_names[pred_idx]} ({probs_np[pred_idx]*100:.2f}%)")
    print(f"Class Probabilities: " + ", ".join(f"{n}={p*100:.2f}%" for n, p in zip(cls_names, probs_np)))
    print(f"Epistemic Vacuity : u = {unc_val:.4f} (threshold = {args.defer_threshold})")
    print(f"Clinical Triage   : {triage}")
    print("=" * 64)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
    axes[0].imshow(img_np)
    if seg_prob.max() >= 0.5:
        axes[0].contour(seg_prob, levels=[0.5], colors=["#FFD60A"], linewidths=1.6, linestyles="--")
    axes[0].set_title("B-Mode + Self-Predicted Contour", fontsize=9, fontweight="bold")

    base = (img_np.astype(np.float32) / 255.0) * 0.58
    ov = base.copy()
    ov[:, :, 0] = np.clip(ov[:, :, 0] + 0.55 * w_in + 0.55 * w_peri, 0, 1)
    ov[:, :, 1] = np.clip(ov[:, :, 1] + 0.12 * w_in + 0.48 * w_peri + 0.35 * w_post, 0, 1)
    ov[:, :, 2] = np.clip(ov[:, :, 2] + 0.10 * w_in + 0.05 * w_peri + 0.70 * w_post, 0, 1)
    axes[1].imshow(ov)
    axes[1].set_title("Tri-Zone Map (Red:Core, Gold:Halo, Blue:Post)", fontsize=8.5, fontweight="bold")

    axes[2].imshow(img_np)
    axes[2].imshow(seg_prob, cmap="magma", alpha=0.45)
    axes[2].set_title(f"{cls_names[pred_idx]} ({probs_np[pred_idx]*100:.1f}%) | u={unc_val:.2f}", fontsize=9, fontweight="bold")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])

    fig.tight_layout()
    fig.savefig(args.out_vis, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visual diagnostic report to: {args.out_vis}")


if __name__ == "__main__":
    main()
