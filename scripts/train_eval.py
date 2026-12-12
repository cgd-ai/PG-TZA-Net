#!/usr/bin/env python3
"""
Single-Experiment CLI Runner for PG-TZA-Net and SOTA Baselines.
Example:
  python scripts/train_eval.py --dataset bus_bra --arch pg_tza_net --gpu 0
  python scripts/train_eval.py --dataset busi --num-classes 3 --arch pg_tza_net --gpu 0
"""

import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
from pg_tza.datasets import MultiCenterDataManager
from pg_tza.engine import DeviceDatasetBank, run_5fold_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a 5-fold BUS experiment.")
    parser.add_argument("--dataset", choices=["bus_bra", "busi"], default="bus_bra")
    parser.add_argument("--num-classes", type=int, default=0, help="2 for bus_bra, 3 for busi by default.")
    parser.add_argument("--arch", default="pg_tza_net")
    parser.add_argument("--exp-tag", default="")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--halo-kernel", type=int, default=7)
    parser.add_argument("--ray-length", type=int, default=16)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--save-f0-ckpt", action="store_true")
    args = parser.parse_args()

    num_cls = args.num_classes or (2 if args.dataset == "bus_bra" else 3)
    prefix = "busbra" if (args.dataset == "bus_bra" and num_cls == 2) else "busi3"
    exp_tag = args.exp_tag or f"{prefix}_{args.arch}"
    ext_ds = ["breast", "bus_uclm", "busi"] if num_cls == 2 else ["bus_uclm", "breast"]

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    dm = MultiCenterDataManager(data_dir=args.data_dir or None)
    needed = list({args.dataset, *ext_ds})
    bank = DeviceDatasetBank(dm, device=device, datasets=needed)

    mkw = {}
    if args.arch == "pg_tza_net":
        mkw = {"halo_kernel": args.halo_kernel, "ray_length": args.ray_length}

    run_5fold_experiment(
        exp_tag=exp_tag,
        dataset_name=args.dataset,
        num_classes=num_cls,
        arch_name=args.arch,
        bank=bank,
        results_root=args.results_dir,
        model_kwargs=mkw,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_checkpoint_f0=args.save_f0_ckpt,
        external_datasets=ext_ds,
    )


if __name__ == "__main__":
    main()
