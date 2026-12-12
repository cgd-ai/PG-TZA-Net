#!/usr/bin/env python3
"""
Unit & Smoke Test Suite for PG-TZA-Net:
1. Verifies machine-precision invertibility of 2D Haar DWT / IDWT (< 1e-5).
2. Verifies forward + backward pass for PG-TZA-Net and all 9 SOTA baselines.
3. Benchmarks parameter counts (M) and single-image inference latency / FPS.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
from pg_tza import HaarDWT2D, HaarIDWT2D, build_model, PGTZATotalLoss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PG-TZA-Net unit tests and complexity benchmark.")
    parser.add_argument("--pretrained", action="store_true", help="Download/use ImageNet pretrained weights.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[Smoke Test] Running on device: {device} (pretrained={args.pretrained})")

    # 1. Orthogonal 2D Haar DWT / IDWT invertibility check
    dwt = HaarDWT2D().to(device)
    idwt = HaarIDWT2D().to(device)
    x_test = torch.randn(2, 16, 256, 256, device=device)
    ll, lh, hl, hh = dwt(x_test)
    x_rec = idwt(ll, lh, hl, hh, target_hw=(256, 256))
    rec_err = (x_test - x_rec).abs().max().item()
    print(f"[Check 1] Haar DWT/IDWT max reconstruction error: {rec_err:.2e}")
    assert rec_err < 1e-5, f"Haar wavelet reconstruction error too high: {rec_err}"

    # 2. Forward + backward verification across all 10 architectures
    archs = [
        "pg_tza_net",
        "resnet50",
        "densenet201",
        "efficientnetv2_s",
        "convnext_tiny",
        "pvt_v2_b2",
        "swinv2_tiny",
        "inception_unet_mt",
        "emcad_mt",
        "ukan_mt",
    ]
    x = torch.randn(2, 3, 256, 256, device=device)
    m = (torch.rand(2, 1, 256, 256, device=device) > 0.75).float()
    y = torch.tensor([0, 1], device=device)

    records = {}
    for arch in archs:
        t0 = time.time()
        net = build_model(arch, num_classes=2, pretrained=args.pretrained).to(device)
        net.train()
        out = net(x)
        crit = PGTZATotalLoss(num_classes=2, use_evidential=(arch == "pg_tza_net")).to(device)
        loss_d = crit(out, y, m, epoch=5)
        loss_d["loss"].backward()

        params_m = sum(p.numel() for p in net.parameters()) / 1e6
        net.eval()
        x1 = torch.randn(1, 3, 256, 256, device=device)
        n_runs = 30 if device.type == "cuda" else 5
        with torch.no_grad():
            for _ in range(3):
                _ = net(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(n_runs):
                _ = net(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - ts) * 1000.0 / n_runs

        records[arch] = {
            "params_M": round(params_m, 2),
            "latency_ms": round(lat_ms, 2),
            "fps": round(1000.0 / lat_ms, 1),
        }
        print(
            f"[OK] {arch:18s} | Params={params_m:6.2f}M | Latency={lat_ms:6.2f}ms ({1000.0/lat_ms:5.1f} FPS) | Loss={loss_d['loss'].item():.4f}"
        )
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nAll unit tests passed successfully!")


if __name__ == "__main__":
    main()
