#!/usr/bin/env python3
"""
Full 34-Experiment Multi-GPU Benchmark Orchestrator (170 Five-Fold Models Total).
Automatically scales across 1, 2, 4, or N available CUDA GPUs and supports
seamless checkpoint resumption (completed runs in results/runs/*.json are skipped).
"""

import os
import sys
import time
import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Any, List

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def build_experiment_specs() -> List[Dict[str, Any]]:
    ext_2cls = ["breast", "bus_uclm", "busi"]
    ext_3cls = ["bus_uclm", "breast"]
    specs: List[Dict[str, Any]] = []

    main_archs = [
        "pg_tza_net",
        "convnext_tiny",
        "resnet50",
        "densenet201",
        "efficientnetv2_s",
        "pvt_v2_b2",
        "swinv2_tiny",
        "inception_unet_mt",
        "emcad_mt",
        "ukan_mt",
    ]
    # 1. Main 2-Class Benchmark on BUS-BRA (10 models)
    for arch in main_archs:
        specs.append(
            {
                "exp_tag": f"busbra_{arch}",
                "dataset_name": "bus_bra",
                "num_classes": 2,
                "arch_name": arch,
                "model_kwargs": {},
                "epochs": 35,
                "save_checkpoint_f0": arch in ("pg_tza_net", "convnext_tiny", "emcad_mt", "ukan_mt"),
                "external_datasets": ext_2cls,
            }
        )

    # 2. Main 3-Class Benchmark on BUSI (10 models)
    for arch in main_archs:
        specs.append(
            {
                "exp_tag": f"busi3_{arch}",
                "dataset_name": "busi",
                "num_classes": 3,
                "arch_name": arch,
                "model_kwargs": {},
                "epochs": 35,
                "save_checkpoint_f0": arch == "pg_tza_net",
                "external_datasets": ext_3cls,
            }
        )

    # 3. Progressive Module & Anatomical Zone Ablations on BUS-BRA (6 variants + Full = 7 rows)
    ablations = [
        ("abl_0_backbone_ce", dict(use_wf_ssm=False, use_seg_branch=False, use_tz_aca=False, use_evidential=False)),
        ("abl_1_wfssm", dict(use_wf_ssm=True, use_seg_branch=False, use_tz_aca=False, use_evidential=False)),
        ("abl_2_wfssm_seg", dict(use_wf_ssm=True, use_seg_branch=True, use_tz_aca=False, use_evidential=False)),
        ("abl_3_zone_in", dict(use_wf_ssm=True, use_seg_branch=True, use_tz_aca=True, active_zones=("in",), use_evidential=False)),
        ("abl_4_zone_in_peri", dict(use_wf_ssm=True, use_seg_branch=True, use_tz_aca=True, active_zones=("in", "peri"), use_evidential=False)),
        ("abl_5_trizone_ce", dict(use_wf_ssm=True, use_seg_branch=True, use_tz_aca=True, active_zones=("in", "peri", "post"), use_evidential=False)),
    ]
    for tag, mkw in ablations:
        specs.append(
            {
                "exp_tag": tag,
                "dataset_name": "bus_bra",
                "num_classes": 2,
                "arch_name": "pg_tza_net",
                "model_kwargs": mkw,
                "epochs": 35,
                "save_checkpoint_f0": False,
                "external_datasets": ext_2cls,
            }
        )

    # 4. Hyperparameter Sensitivity Grid on BUS-BRA (8 variants, identical 35 epochs)
    for k in [3, 5, 9, 11]:
        specs.append(
            {
                "exp_tag": f"sens_halo_k{k}",
                "dataset_name": "bus_bra",
                "num_classes": 2,
                "arch_name": "pg_tza_net",
                "model_kwargs": {"halo_kernel": k, "ray_length": 16},
                "epochs": 35,
                "save_checkpoint_f0": False,
                "external_datasets": ["breast", "bus_uclm"],
            }
        )
    for ray in [8, 12, 20, 24]:
        specs.append(
            {
                "exp_tag": f"sens_ray_L{ray}",
                "dataset_name": "bus_bra",
                "num_classes": 2,
                "arch_name": "pg_tza_net",
                "model_kwargs": {"halo_kernel": 7, "ray_length": ray},
                "epochs": 35,
                "save_checkpoint_f0": False,
                "external_datasets": ["breast", "bus_uclm"],
            }
        )
    return specs


def gpu_worker(device_str: str, data_dir: str, results_dir: str, task_queue: mp.Queue) -> None:
    import torch
    torch.set_num_threads(2)
    from pg_tza.datasets import MultiCenterDataManager
    from pg_tza.engine import DeviceDatasetBank, run_5fold_experiment

    device = torch.device(device_str)
    dm = MultiCenterDataManager(data_dir=data_dir or None)
    bank = DeviceDatasetBank(dm, device)

    while True:
        try:
            spec = task_queue.get_nowait()
        except Exception:
            break
        run_5fold_experiment(
            exp_tag=spec["exp_tag"],
            dataset_name=spec["dataset_name"],
            num_classes=spec["num_classes"],
            arch_name=spec["arch_name"],
            bank=bank,
            results_root=results_dir,
            model_kwargs=spec["model_kwargs"],
            epochs=spec["epochs"],
            batch_size=32,
            save_checkpoint_f0=spec["save_checkpoint_f0"],
            external_datasets=spec["external_datasets"],
        )


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Run full 34-experiment benchmark suite.")
    parser.add_argument("--gpus", default="", help="Comma-separated GPU IDs, e.g. '0,1'. Auto-detected if empty.")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    if args.gpus:
        devices = [f"cuda:{g.strip()}" for g in args.gpus.split(",")]
    elif torch.cuda.is_available():
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        devices = ["cpu"]

    mp.set_start_method("spawn", force=True)
    specs = build_experiment_specs()
    print(f"Scheduling {len(specs)} 5-fold experiments across devices: {devices}")

    q: mp.Queue = mp.Queue()
    for s in specs:
        q.put(s)

    t0 = time.time()
    if len(devices) == 1:
        gpu_worker(devices[0], args.data_dir, args.results_dir, q)
    else:
        procs = [mp.Process(target=gpu_worker, args=(d, args.data_dir, args.results_dir, q)) for d in devices]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    print(f"Completed benchmark suite in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
