"""
Portable 5-Fold Cross-Validation & Multi-Center Zero-Shot Evaluation Engine.
Supports NVIDIA Ampere+ BF16, older CUDA FP16/FP32, and CPU execution cleanly.
"""

import os
import json
import math
import time
import random
import contextlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import MultiCenterDataManager, gpu_physics_augment, gpu_normalize_eval
from .models import build_model
from .losses import PGTZATotalLoss
from .metrics import (
    compute_classification_metrics,
    compute_segmentation_metrics_batch,
    compute_ece,
    compute_brier_score,
    bootstrap_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_autocast_ctx(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


class DeviceDatasetBank:
    """Stages compact uint8 CHW tensors onto the target device (or RAM if CPU)."""

    def __init__(self, dm: MultiCenterDataManager, device: torch.device, datasets: Optional[List[str]] = None) -> None:
        self.dm = dm
        self.device = device
        self.gpu_imgs: Dict[str, torch.Tensor] = {}
        self.gpu_msks: Dict[str, torch.Tensor] = {}
        names = datasets or ["bus_bra", "busi", "breast", "bus_uclm"]
        for name in names:
            imgs, msks, _ = dm.get_raw(name)
            t_img = torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 3, 1, 2))).to(device)
            t_msk = torch.from_numpy(np.ascontiguousarray(msks[:, None, :, :])).to(device)
            self.gpu_imgs[name] = t_img
            self.gpu_msks[name] = t_msk


@torch.no_grad()
def fit_val_evidence_scale(
    model: nn.Module,
    imgs_u8: torch.Tensor,
    val_idx: np.ndarray,
    all_labels: np.ndarray,
    device: torch.device,
    num_classes: int,
    use_evidential: bool,
) -> Tuple[float, float]:
    if not use_evidential:
        return 1.0, 1.0

    model.eval()
    logits_list, sev_list = [], []
    idx_t = torch.from_numpy(val_idx).long().to(device)
    for s in range(0, len(idx_t), 64):
        b_idx = idx_t[s : s + 64]
        x = gpu_normalize_eval(imgs_u8[b_idx].float() / 255.0)
        with get_autocast_ctx(device):
            out = model(x)
        logits_list.append(out["logits"].float().cpu())
        sev_list.append(out["s_ev"].float().cpu())

    logits = torch.cat(logits_list, dim=0)
    s_ev = torch.cat(sev_list, dim=0).numpy()
    labels = all_labels[val_idx]

    best_temp, best_scale = 1.0, 1.0
    best_obj = 1e9
    for temp in np.linspace(0.75, 1.55, 17):
        pi = F.softmax(logits / float(temp), dim=-1).numpy()
        for esc in np.linspace(0.5, 2.5, 11):
            alpha = (esc * s_ev) * pi + 1.0
            probs = alpha / alpha.sum(axis=-1, keepdims=True)
            brier = compute_brier_score(probs, labels, num_classes)
            ece = compute_ece(probs, labels, n_bins=10)
            obj = brier + 0.6 * ece
            if obj < best_obj:
                best_obj = obj
                best_temp = float(temp)
                best_scale = float(esc)
    return best_temp, best_scale


@torch.no_grad()
def evaluate_subset(
    model: nn.Module,
    imgs_u8: torch.Tensor,
    msks_u8: torch.Tensor,
    indices: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    num_classes: int,
    use_evidential: bool = False,
    cal_temp: float = 1.0,
    evidence_scale: float = 1.0,
    compute_seg: bool = False,
    collect_zones: bool = False,
) -> Dict[str, Any]:
    model.eval()
    all_probs, all_uncs, zone_gates_list = [], [], []
    seg_preds, seg_gts = [], []

    idx_t = torch.from_numpy(indices).long().to(device)
    for s in range(0, len(idx_t), 64):
        b_idx = idx_t[s : s + 64]
        x = gpu_normalize_eval(imgs_u8[b_idx].float() / 255.0)
        with get_autocast_ctx(device):
            out = model(x)

        logits = out["logits"].float()
        if use_evidential and out.get("s_ev") is not None:
            s_ev = out["s_ev"].float()
            pi = F.softmax(logits / cal_temp, dim=-1)
            alpha = (evidence_scale * s_ev) * pi + 1.0
            S = alpha.sum(dim=-1, keepdim=True)
            probs = (alpha / S).cpu().numpy()
            unc = (float(num_classes) / S.squeeze(-1)).cpu().numpy()
        else:
            probs = out["probs"].float().cpu().numpy()
            unc = out["uncertainty"].float().cpu().numpy()

        all_probs.append(probs)
        all_uncs.append(unc)

        if compute_seg and out.get("seg_logits") is not None:
            sp_128 = F.interpolate(
                torch.sigmoid(out["seg_logits"].float()), size=(128, 128), mode="bilinear", align_corners=False
            )
            gm_128 = F.interpolate(msks_u8[b_idx].float(), size=(128, 128), mode="nearest")
            seg_preds.append(sp_128.squeeze(1).cpu().numpy())
            seg_gts.append(gm_128.squeeze(1).cpu().numpy())

        if collect_zones and out.get("zone_gates") is not None:
            zone_gates_list.append(out["zone_gates"].float().cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    uncs_arr = np.concatenate(all_uncs, axis=0)
    sub_labels = labels[indices]

    metrics = compute_classification_metrics(probs_arr, sub_labels, uncertainties=uncs_arr)
    if compute_seg and seg_preds:
        sp_arr = np.concatenate(seg_preds, axis=0)
        gm_arr = np.concatenate(seg_gts, axis=0)
        metrics.update(compute_segmentation_metrics_batch(sp_arr, gm_arr, compute_hd95=False))

    result = {
        "metrics": metrics,
        "probs": probs_arr,
        "uncertainties": uncs_arr,
        "labels": sub_labels,
        "indices": indices,
    }
    if zone_gates_list:
        result["zone_gates"] = np.concatenate(zone_gates_list, axis=0)
    return result


def build_optimizer_and_scheduler(
    model: nn.Module, epochs: int, base_lr: float = 1.8e-4, head_lr: float = 4.5e-4, weight_decay: float = 1e-4
):
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder.") or name.startswith("net."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": base_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    warmup_epochs = 3

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def run_5fold_experiment(
    exp_tag: str,
    dataset_name: str,
    num_classes: int,
    arch_name: str,
    bank: DeviceDatasetBank,
    results_root: Optional[str] = None,
    checkpoints_root: Optional[str] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    loss_kwargs: Optional[Dict[str, Any]] = None,
    epochs: int = 35,
    batch_size: int = 32,
    save_checkpoint_f0: bool = False,
    external_datasets: Optional[List[str]] = None,
) -> Dict[str, Any]:
    res_base = results_root or str(REPO_ROOT / "results")
    out_dir = os.path.join(res_base, "runs")
    pred_dir = os.path.join(res_base, "oof_preds")
    ckpt_dir = checkpoints_root or str(REPO_ROOT / "checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{exp_tag}.json")
    if os.path.exists(json_path):
        print(f"[SKIP] {exp_tag} already completed at {json_path}", flush=True)
        with open(json_path, "r") as f:
            return json.load(f)

    device = bank.device
    dm = bank.dm
    imgs_u8 = bank.gpu_imgs[dataset_name]
    msks_u8 = bank.gpu_msks[dataset_name]
    model_kwargs = model_kwargs or {}
    loss_kwargs = loss_kwargs or {}

    is_pg = arch_name.lower() == "pg_tza_net"
    use_evidential = model_kwargs.get("use_evidential", True) if is_pg else False
    has_seg = (
        model_kwargs.get("use_seg_branch", True)
        if is_pg
        else (arch_name.lower() in ("inception_unet_mt", "emcad_mt", "ukan_mt"))
    )
    lambda_seg = loss_kwargs.get("lambda_seg", 0.65 if has_seg else 0.0)
    lambda_cons = loss_kwargs.get(
        "lambda_cons", 0.15 if (is_pg and model_kwargs.get("use_tz_aca", True)) else 0.0
    )

    ext_specs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if external_datasets:
        for ext_name in external_datasets:
            _, _, ext_meta = dm.get_raw(ext_name)
            lcol = "label_2cls" if num_classes == 2 else "label_3cls"
            valid_rows = ext_meta[ext_meta[lcol] >= 0]
            ext_specs[ext_name] = (valid_rows["idx"].values, ext_meta[lcol].values)

    fold_metrics_list = []
    ext_fold_metrics: Dict[str, List[Dict[str, float]]] = {k: [] for k in ext_specs}
    ext_fold_probs: Dict[str, List[np.ndarray]] = {k: [] for k in ext_specs}
    ext_fold_uncs: Dict[str, List[np.ndarray]] = {k: [] for k in ext_specs}
    ext_zone_gates: Dict[str, List[np.ndarray]] = {k: [] for k in ext_specs}

    oof_probs_list, oof_uncs_list, oof_labels_list, oof_indices_list = [], [], [], []
    epoch_history_f0 = []

    t_exp_start = time.time()
    print(f"\n>>> [{device}] Starting {exp_tag} ({arch_name} on {dataset_name}, {num_classes}-cls) ...", flush=True)

    use_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for fold in range(5):
        t_f0 = time.time()
        seed_everything(2026 + fold * 17)
        tr_idx, va_idx, te_idx, all_labels = dm.get_fold_indices(
            dataset_name, fold=fold, num_classes=num_classes
        )

        tr_lbls = all_labels[tr_idx]
        counts = np.bincount(tr_lbls, minlength=num_classes).astype(np.float32)
        cls_w = (counts.sum() / (num_classes * np.maximum(counts, 1.0))) ** 0.5
        cls_w = cls_w / cls_w.mean()
        cls_w_tensor = torch.tensor(cls_w, dtype=torch.float32, device=device)

        tr_idx_dev = torch.from_numpy(tr_idx).long().to(device)
        all_labels_dev = torch.from_numpy(all_labels.astype(np.int64)).to(device)

        model = build_model(arch_name, num_classes=num_classes, pretrained=True, **model_kwargs).to(device)
        criterion = PGTZATotalLoss(
            num_classes=num_classes,
            use_evidential=use_evidential,
            lambda_seg=lambda_seg,
            lambda_cons=lambda_cons,
            class_weights=cls_w_tensor,
            annealing_epochs=max(10, epochs // 2),
        ).to(device)

        optimizer, scheduler = build_optimizer_and_scheduler(model, epochs=epochs)
        best_score = -1.0
        best_state = None
        n_train = len(tr_idx_dev)

        for ep in range(epochs):
            model.train()
            running_loss = 0.0
            n_batches = 0
            perm = tr_idx_dev[torch.randperm(n_train, device=device)]
            for s in range(0, n_train - batch_size + 1, batch_size):
                b_idx = perm[s : s + batch_size]
                imgs_01 = imgs_u8[b_idx].float() / 255.0
                msks_01 = msks_u8[b_idx].float()
                lbls = all_labels_dev[b_idx]

                imgs, msks = gpu_physics_augment(imgs_01, msks_01)

                optimizer.zero_grad(set_to_none=True)
                with get_autocast_ctx(device):
                    out = model(imgs)
                    loss_d = criterion(out, lbls, gt_mask=msks, epoch=ep)
                    loss = loss_d["loss"]

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()

            if fold == 0 or ep >= 8:
                val_res = evaluate_subset(
                    model, imgs_u8, msks_u8, va_idx, all_labels, device,
                    num_classes=num_classes, use_evidential=use_evidential
                )
                vm = val_res["metrics"]
                score = vm["auc"] + 0.25 * vm["bal_acc"]
                if fold == 0:
                    epoch_history_f0.append(
                        {
                            "epoch": ep + 1,
                            "train_loss": round(running_loss / max(1, n_batches), 4),
                            "val_auc": round(vm["auc"], 4),
                            "val_acc": round(vm["acc"], 4),
                        }
                    )
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        cal_temp, ev_scale = fit_val_evidence_scale(
            model, imgs_u8, va_idx, all_labels, device,
            num_classes=num_classes, use_evidential=use_evidential
        )

        if fold == 0 and save_checkpoint_f0:
            torch.save(
                {"state_dict": best_state, "cal_temp": cal_temp, "evidence_scale": ev_scale},
                os.path.join(ckpt_dir, f"{exp_tag}_f0.pt"),
            )

        te_res = evaluate_subset(
            model, imgs_u8, msks_u8, te_idx, all_labels, device,
            num_classes=num_classes, use_evidential=use_evidential,
            cal_temp=cal_temp, evidence_scale=ev_scale, compute_seg=has_seg, collect_zones=is_pg
        )
        fold_metrics_list.append(te_res["metrics"])
        oof_probs_list.append(te_res["probs"])
        oof_uncs_list.append(te_res["uncertainties"])
        oof_labels_list.append(te_res["labels"])
        oof_indices_list.append(te_res["indices"])

        for ext_name, (ext_idx, ext_all_lbls) in ext_specs.items():
            ext_res = evaluate_subset(
                model, bank.gpu_imgs[ext_name], bank.gpu_msks[ext_name],
                ext_idx, ext_all_lbls, device,
                num_classes=num_classes, use_evidential=use_evidential,
                cal_temp=cal_temp, evidence_scale=ev_scale, compute_seg=has_seg, collect_zones=is_pg
            )
            ext_fold_metrics[ext_name].append(ext_res["metrics"])
            ext_fold_probs[ext_name].append(ext_res["probs"])
            ext_fold_uncs[ext_name].append(ext_res["uncertainties"])
            if "zone_gates" in ext_res:
                ext_zone_gates[ext_name].append(ext_res["zone_gates"])

        tm = te_res["metrics"]
        dice_str = f" | Dice={tm['dice']*100:.2f}%" if "dice" in tm else ""
        print(
            f"  [{exp_tag} F{fold}] Test AUC={tm['auc']*100:.2f}% | Acc={tm['acc']*100:.2f}% | F1={tm['f1']*100:.2f}% | ECE={tm['ece']*100:.2f}%{dice_str} ({time.time()-t_f0:.1f}s)",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def summarize_folds(mlist: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        keys = mlist[0].keys()
        return {
            k: {
                "mean": float(np.mean([m[k] for m in mlist])),
                "std": float(np.std([m[k] for m in mlist], ddof=1)),
                "folds": [float(m[k]) for m in mlist],
            }
            for k in keys
        }

    oof_probs = np.concatenate(oof_probs_list, axis=0)
    oof_uncs = np.concatenate(oof_uncs_list, axis=0)
    oof_labels = np.concatenate(oof_labels_list, axis=0)
    oof_indices = np.concatenate(oof_indices_list, axis=0)
    sort_ord = np.argsort(oof_indices)
    oof_probs = oof_probs[sort_ord]
    oof_uncs = oof_uncs[sort_ord]
    oof_labels = oof_labels[sort_ord]
    oof_indices = oof_indices[sort_ord]

    pooled_metrics = compute_classification_metrics(oof_probs, oof_labels, uncertainties=oof_uncs)
    auc_ci_lo, auc_ci_hi = bootstrap_ci(oof_labels, oof_probs, metric_key="auc", n_bootstraps=800)
    pooled_metrics["auc_ci95"] = [auc_ci_lo, auc_ci_hi]

    oof_save_dict = {
        "probs": oof_probs,
        "uncertainties": oof_uncs,
        "labels": oof_labels,
        "indices": oof_indices,
    }

    external_summary = {}
    for ext_name, (ext_idx, ext_all_lbls) in ext_specs.items():
        ens_probs = np.mean(np.stack(ext_fold_probs[ext_name], axis=0), axis=0)
        ens_uncs = np.mean(np.stack(ext_fold_uncs[ext_name], axis=0), axis=0)
        ext_lbls = ext_all_lbls[ext_idx]
        ens_metrics = compute_classification_metrics(ens_probs, ext_lbls, uncertainties=ens_uncs)
        external_summary[ext_name] = {
            "fold_summary": summarize_folds(ext_fold_metrics[ext_name]),
            "ensemble_metrics": ens_metrics,
        }
        oof_save_dict[f"ext_{ext_name}_probs"] = ens_probs
        oof_save_dict[f"ext_{ext_name}_uncs"] = ens_uncs
        oof_save_dict[f"ext_{ext_name}_labels"] = ext_lbls
        if ext_zone_gates[ext_name]:
            oof_save_dict[f"ext_{ext_name}_zone_gates"] = np.mean(
                np.stack(ext_zone_gates[ext_name], axis=0), axis=0
            )

    np.savez_compressed(os.path.join(pred_dir, f"{exp_tag}_preds.npz"), **oof_save_dict)

    summary_payload = {
        "exp_tag": exp_tag,
        "dataset": dataset_name,
        "num_classes": num_classes,
        "arch_name": arch_name,
        "model_kwargs": model_kwargs,
        "epochs": epochs,
        "elapsed_sec": round(time.time() - t_exp_start, 1),
        "cv_summary": summarize_folds(fold_metrics_list),
        "pooled_oof_metrics": pooled_metrics,
        "external_zero_shot": external_summary,
        "epoch_history_f0": epoch_history_f0,
    }
    with open(json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    cv_auc = summary_payload["cv_summary"]["auc"]
    cv_acc = summary_payload["cv_summary"]["acc"]
    cv_ece = summary_payload["cv_summary"]["ece"]
    print(
        f"<<< [DONE {device}] {exp_tag}: 5-Fold AUC={cv_auc['mean']*100:.2f}±{cv_auc['std']*100:.2f}% | Acc={cv_acc['mean']*100:.2f}±{cv_acc['std']*100:.2f}% | ECE={cv_ece['mean']*100:.2f}% ({summary_payload['elapsed_sec']}s)",
        flush=True,
    )
    return summary_payload
