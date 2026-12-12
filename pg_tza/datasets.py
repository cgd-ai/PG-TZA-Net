"""
Cross-Platform Ultrasound Dataset Loader & Physics-Preserving Augmentation:
- Deliberately excludes vertical flips to preserve axial ultrasound wave geometry
  (transducer at y=0, posterior acoustic shadowing/enhancement projecting along +y).
- Performs batched affine, TGC gamma/gain jitter, and multiplicative speckle
  perturbation directly on tensors.
- Enforces 100% patient-disjoint (BUS-BRA) and dHash-group-disjoint (BUSI) splits.
"""

import os
import math
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]


def get_default_data_dir() -> str:
    env_dir = os.environ.get("PG_TZA_DATA_DIR")
    if env_dir and os.path.exists(env_dir):
        return env_dir
    return str(REPO_ROOT / "data" / "processed")


@torch.no_grad()
def gpu_physics_augment(
    imgs_01: torch.Tensor, masks: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    imgs_01: (B, 3, H, W) float32 in [0, 1]
    masks:   (B, 1, H, W) float32 in {0, 1}
    """
    b, _, h, w = imgs_01.shape
    device = imgs_01.device

    # 1. Horizontal flip ONLY (never vertical flip, preserving +y acoustic beam axis)
    hflip = torch.rand(b, device=device) < 0.5
    if hflip.any():
        imgs_01[hflip] = torch.flip(imgs_01[hflip], dims=[3])
        masks[hflip] = torch.flip(masks[hflip], dims=[3])

    # 2. Batched mild affine transform (p=0.75): +/-12 deg, scale [0.90, 1.10], shift +/-5%
    do_aff = (torch.rand(b, device=device) < 0.75).float()
    angles = (torch.rand(b, device=device) * 24.0 - 12.0) * (math.pi / 180.0) * do_aff
    scales = 1.0 + (torch.rand(b, device=device) * 0.20 - 0.10) * do_aff
    tx = (torch.rand(b, device=device) * 0.10 - 0.05) * do_aff
    ty = (torch.rand(b, device=device) * 0.10 - 0.05) * do_aff

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = -sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, imgs_01.size(), align_corners=False)
    imgs_01 = F.grid_sample(imgs_01, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    masks = F.grid_sample(masks, grid, mode="nearest", padding_mode="zeros", align_corners=False)

    # 3. Scanner TGC / gamma & gain jitter (p=0.5)
    do_gam = (torch.rand(b, 1, 1, 1, device=device) < 0.5).float()
    gamma = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.32 - 0.15) * do_gam
    gain = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.16 - 0.08) * do_gam
    imgs_01 = torch.clamp((imgs_01.clamp(1e-6, 1.0) ** gamma) * gain, 0.0, 1.0)

    # 4. Multiplicative ultrasound speckle perturbation (p=0.35): I' = I * (1 + n_s)
    do_spk = (torch.rand(b, 1, 1, 1, device=device) < 0.35).float()
    sigma = (torch.rand(b, 1, 1, 1, device=device) * 0.05 + 0.02) * do_spk
    speckle = torch.randn((b, 1, h, w), device=device) * sigma
    imgs_01 = torch.clamp(imgs_01 * (1.0 + speckle), 0.0, 1.0)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    imgs_norm = (imgs_01 - mean) / std
    return imgs_norm, (masks > 0.5).float()


@torch.no_grad()
def gpu_normalize_eval(imgs_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=imgs_01.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=imgs_01.device).view(1, 3, 1, 1)
    return (imgs_01 - mean) / std


class MultiCenterDataManager:
    """Loads curated .npz and _meta.csv cohorts into memory."""

    def __init__(self, data_dir: Optional[str] = None) -> None:
        self.data_dir = data_dir or get_default_data_dir()
        self.cache = {}

    def get_raw(self, name: str):
        if name not in self.cache:
            npz_path = os.path.join(self.data_dir, f"{name}.npz")
            meta_path = os.path.join(self.data_dir, f"{name}_meta.csv")
            if not os.path.exists(npz_path):
                raise FileNotFoundError(
                    f"Processed dataset '{npz_path}' not found. Run `python scripts/download_datasets.py` "
                    f"and `python scripts/prepare_datasets.py` first."
                )
            npz = np.load(npz_path)
            meta = pd.read_csv(meta_path)
            self.cache[name] = (npz["images"], npz["masks"], meta)
        return self.cache[name]

    def get_fold_indices(
        self, dataset_name: str, fold: int, num_classes: int = 2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _, _, meta = self.get_raw(dataset_name)
        label_col = "label_2cls" if num_classes == 2 else "label_3cls"
        valid_mask = meta[label_col].values >= 0
        sub_meta = meta[valid_mask].copy()

        test_mask = sub_meta["test_fold"].values == fold
        test_idx = sub_meta.loc[test_mask, "idx"].values

        dev_meta = sub_meta.loc[~test_mask].copy()
        group_col = "patient_id" if "patient_id" in dev_meta.columns else "dhash"

        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=100 + fold)
        tr_rel, va_rel = next(sgkf.split(dev_meta, dev_meta[label_col], groups=dev_meta[group_col]))
        train_idx = dev_meta.iloc[tr_rel]["idx"].values
        val_idx = dev_meta.iloc[va_rel]["idx"].values

        g_tr = set(meta.iloc[train_idx][group_col])
        g_va = set(meta.iloc[val_idx][group_col])
        g_te = set(meta.iloc[test_idx][group_col])
        assert not (g_tr & g_te) and not (g_va & g_te) and not (g_tr & g_va)

        return train_idx, val_idx, test_idx, meta[label_col].values
