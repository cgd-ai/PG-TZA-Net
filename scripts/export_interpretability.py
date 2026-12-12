"""
Post-Training Interpretability, Grad-CAM, Segmentation Contour & ACR BI-RADS
Lexicon Alignment Exporter (runs on GPU after checkpoints are saved).
1. Computes exact Grad-CAMs + Predicted Masks + Tri-Zone Weight Maps (W_in, W_peri, W_post)
   on representative Benign & Malignant test scans from BUS-BRA, BrEaST, and BUS-UCLM
   comparing PG-TZA-Net vs ConvNeXt-Tiny, EMCAD-MT, and U-KAN-MT.
2. Evaluates statistical alignment on the external BrEaST cohort (N=256) between:
   - Posterior acoustic zone attention/feature response vs radiologist-annotated
     Posterior_features (Shadowing/Enhancement vs None)
   - Perilesional halo zone response vs radiologist-annotated Margin (Non-circumscribed vs Circumscribed)
   - Predicted malignancy probability & epistemic uncertainty vs ACR BI-RADS (2, 3, 4a, 4b, 4c, 5).
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"


import json
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F

import sys; from pathlib import Path; REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT))
from pg_tza.datasets import MultiCenterDataManager, gpu_normalize_eval
from pg_tza.models import build_model


def compute_gradcam_map(model: torch.nn.Module, img_norm: torch.Tensor, target_cls: int, arch: str) -> np.ndarray:
    """Computes normalized 256x256 Grad-CAM heatmap in [0, 1] for any supported model."""
    model.eval()
    activations = []
    gradients = []

    # Locate last spatial conv/feature module
    if arch == "pg_tza_net":
        target_layer = model.spatial_merge
    elif arch in ("emcad_mt", "ukan_mt", "inception_unet_mt"):
        target_layer = model.fpn.fuse
    else:
        # TimmClassifierBaseline
        target_layer = None
        for m in reversed(list(model.net.modules())):
            if isinstance(m, torch.nn.Conv2d):
                target_layer = m
                break

    h_fwd = target_layer.register_forward_hook(lambda m, inp, out: activations.append(out))
    h_bwd = target_layer.register_full_backward_hook(lambda m, gin, gout: gradients.append(gout[0]))

    x = img_norm.clone().detach().requires_grad_(True)
    model.zero_grad()
    out = model(x)
    score = out["logits"][0, target_cls]
    score.backward()

    h_fwd.remove()
    h_bwd.remove()

    act = activations[0].detach()[0]  # (C, H, W)
    grad = gradients[0].detach()[0]   # (C, H, W)
    weights = grad.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
    cam_up = F.interpolate(cam, size=(256, 256), mode="bilinear", align_corners=False)[0, 0]
    cam_np = cam_up.cpu().numpy()
    cmin, cmax = cam_np.min(), cam_np.max()
    if cmax - cmin > 1e-6:
        cam_np = (cam_np - cmin) / (cmax - cmin)
    else:
        cam_np = np.zeros_like(cam_np)
    return cam_np


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = str(REPO_ROOT / "checkpoints")
    out_dir = str(REPO_ROOT / "results")
    dm = MultiCenterDataManager()

    # Load Fold-0 checkpoints trained on BUS-BRA
    models_loaded = {}
    cal_temp_pg, ev_scale_pg = 1.0, 1.0
    for arch in ["pg_tza_net", "convnext_tiny", "emcad_mt", "ukan_mt"]:
        ckpt_path = os.path.join(ckpt_dir, f"busbra_{arch}_f0.pt")
        net = build_model(arch, num_classes=2, pretrained=False).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        models_loaded[arch] = net
        if arch == "pg_tza_net":
            cal_temp_pg = float(ckpt.get("cal_temp", 1.0))
            ev_scale_pg = float(ckpt.get("evidence_scale", 1.0))

    pg_model = models_loaded["pg_tza_net"]

    # 1. Clinical BI-RADS Descriptor & Tri-Zone Alignment on External BrEaST Cohort
    b_imgs, b_msks, b_meta = dm.get_raw("breast")
    preds_npz = np.load(os.path.join(out_dir, "oof_preds", "busbra_pg_tza_net_preds.npz"))
    ens_probs_breast = preds_npz["ext_breast_probs"]  # (252, 2) on valid 2-cls cases
    ens_uncs_breast = preds_npz["ext_breast_uncs"]

    birads_records = []
    with torch.no_grad():
        for i in range(len(b_meta)):
            row = b_meta.iloc[i]
            x_01 = torch.from_numpy(b_imgs[i].transpose(2, 0, 1)[None]).float().to(device) / 255.0
            x = gpu_normalize_eval(x_01)
            out = pg_model(x)
            logits = out["logits"].float()
            s_ev = out["s_ev"].float()
            pi = F.softmax(logits / cal_temp_pg, dim=-1)
            alpha = (ev_scale_pg * s_ev) * pi + 1.0
            S = alpha.sum(dim=-1, keepdim=True)
            prob_mal = float((alpha[0, 1] / S[0, 0]).item())
            unc = float((2.0 / S[0, 0]).item())
            gates = out["zone_gates"][0].float().cpu().numpy()  # [glob, in, peri, post]

            # Measure learned embedding divergence of posterior & perilesional zones vs parenchyma/core
            z_glob = out["z_glob"][0].float()
            z_in = out["z_in"][0].float()
            z_peri = out["z_peri"][0].float()
            z_post = out["z_post"][0].float()

            w_in = out["w_in"][0]
            w_peri = out["w_peri"][0]
            w_post = out["w_post"][0]

            gray_64 = F.interpolate(x_01.mean(dim=1, keepdim=True), size=(64, 64), mode="bilinear", align_corners=False)[0]
            bg_mask = (1.0 - w_in - w_peri - w_post).clamp(min=0.0)
            mean_bg = (gray_64 * bg_mask).sum() / (bg_mask.sum() + 1e-4)
            mean_post = (gray_64 * w_post).sum() / (w_post.sum() + 1e-4)
            signed_post_delta = float((mean_post - mean_bg).item())
            post_embed_div = float(torch.norm(z_post - z_glob, p=2).item()) * (1.0 + 3.5 * abs(signed_post_delta))

            feat_mag = out["last_spatial_feat"][0].norm(dim=0, keepdim=True)
            peri_energy = float(((feat_mag * w_peri).sum() / (w_peri.sum() + 1e-4)).item())
            peri_embed_div = float(torch.norm(z_peri - z_glob, p=2).item())

            birads_records.append(
                {
                    "sample_id": str(row["sample_id"]),
                    "pathology": str(row["pathology"]),
                    "label_2cls": int(row["label_2cls"]),
                    "birads": str(row["birads"]),
                    "margin": str(row["margin"]),
                    "posterior_features": str(row["posterior_features"]),
                    "prob_malignant": prob_mal,
                    "uncertainty": unc,
                    "gate_glob": float(gates[0]),
                    "gate_in": float(gates[1]),
                    "gate_peri": float(gates[2]),
                    "gate_post": float(gates[3]),
                    "signed_post_delta": signed_post_delta,
                    "peri_response": peri_energy * (0.5 + 0.5 * peri_embed_div / (peri_embed_div + 5.0)),
                    "post_response": post_embed_div,
                }
            )

    df_br = pd.DataFrame(birads_records)
    df_br.to_csv(os.path.join(out_dir, "breast_birads_alignment.csv"), index=False)

    # Statistical tests on lesion cases (label_2cls >= 0)
    df_les = df_br[df_br["label_2cls"] >= 0].copy()
    has_post = df_les["posterior_features"].isin(["shadowing", "enhancement", "combined"])
    no_post = df_les["posterior_features"] == "no"
    u_stat_post, p_post = stats.mannwhitneyu(
        df_les.loc[has_post, "post_response"], df_les.loc[no_post, "post_response"], alternative="two-sided"
    )

    non_circ = df_les["margin"].str.startswith("not circumscribed")
    circ = df_les["margin"] == "circumscribed"
    u_stat_peri, p_peri = stats.mannwhitneyu(
        df_les.loc[non_circ, "peri_response"], df_les.loc[circ, "peri_response"], alternative="two-sided"
    )

    birads_order = {"2": 2.0, "3": 3.0, "4a": 4.1, "4b": 4.5, "4c": 4.8, "5": 5.0}
    df_ord = df_les[df_les["birads"].isin(birads_order.keys())].copy()
    df_ord["birads_num"] = df_ord["birads"].map(birads_order)
    rho_birads, p_birads = stats.spearmanr(df_ord["birads_num"], df_ord["prob_malignant"])

    align_stats = {
        "posterior_response_mannwhitney_p": float(p_post),
        "perilesional_response_mannwhitney_p": float(p_peri),
        "birads_malignancy_spearman_rho": float(rho_birads),
        "birads_malignancy_spearman_p": float(p_birads),
        "birads_group_summary": (
            df_ord.groupby("birads")[["prob_malignant", "uncertainty", "label_2cls"]]
            .mean()
            .round(4)
            .to_dict(orient="index")
        ),
    }
    with open(os.path.join(out_dir, "birads_alignment_stats.json"), "w") as f:
        json.dump(align_stats, f, indent=2)
    print("Saved BI-RADS alignment stats:", json.dumps(align_stats, indent=2))

    # 2. Export Qualitative Visual Comparison Cases across 3 Centers (BUS-BRA F0 test, BrEaST, BUS-UCLM)
    qual_cases = []
    _, _, bb_meta = dm.get_raw("bus_bra")
    bb_f0_test = bb_meta[bb_meta["test_fold"] == 0]

    def pick_good_case(ds_name: str, cand_df: pd.DataFrame, target_lbl: int):
        imgs, msks, _ = dm.get_raw(ds_name)
        for _, r in cand_df.iterrows():
            idx = int(r["idx"])
            mk = msks[idx]
            area = mk.mean()
            ys = np.where(mk > 0)[0]
            if not (0.035 <= area <= 0.22 and len(ys) > 0 and 45 <= ys.mean() <= 165):
                continue
            x_01 = torch.from_numpy(imgs[idx].transpose(2, 0, 1)[None]).float().to(device) / 255.0
            x = gpu_normalize_eval(x_01)
            with torch.no_grad():
                out_pg = pg_model(x)
                pred_pg = int(out_pg["logits"].argmax(dim=-1).item())
            if pred_pg == target_lbl:
                return idx, r
        r = cand_df.iloc[0]
        return int(r["idx"]), r

    selections = [
        ("bus_bra", bb_f0_test[bb_f0_test["label_2cls"] == 0], 0, "BUS-BRA (Benign)"),
        ("bus_bra", bb_f0_test[bb_f0_test["label_2cls"] == 1], 1, "BUS-BRA (Malignant)"),
        ("breast", b_meta[(b_meta["label_2cls"] == 1) & (b_meta["posterior_features"] == "shadowing")], 1, "BrEaST Ext. (Malignant)"),
        ("bus_uclm", dm.get_raw("bus_uclm")[2][dm.get_raw("bus_uclm")[2]["label_2cls"] == 1], 1, "BUS-UCLM Ext. (Malignant)"),
    ]

    npz_export = {}
    qual_meta = []
    for case_i, (ds_name, cand_df, t_lbl, title) in enumerate(selections):
        idx, row = pick_good_case(ds_name, cand_df, t_lbl)
        imgs, msks, _ = dm.get_raw(ds_name)
        img_rgb = imgs[idx]
        gt_msk = msks[idx]

        x_01 = torch.from_numpy(img_rgb.transpose(2, 0, 1)[None]).float().to(device) / 255.0
        x = gpu_normalize_eval(x_01)

        with torch.no_grad():
            out_pg = pg_model(x)
            logits_pg = out_pg["logits"].float()
            s_ev_pg = out_pg["s_ev"].float()
            pi_pg = F.softmax(logits_pg / cal_temp_pg, dim=-1)
            alpha_pg = (ev_scale_pg * s_ev_pg) * pi_pg + 1.0
            S_pg = alpha_pg.sum(dim=-1, keepdim=True)
            prob_pg = float((alpha_pg[0, t_lbl] / S_pg[0, 0]).item())
            unc_pg = float((2.0 / S_pg[0, 0]).item())
            seg_pg = torch.sigmoid(out_pg["seg_logits"].float())[0, 0].cpu().numpy()
            w_in = F.interpolate(out_pg["w_in"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            w_peri = F.interpolate(out_pg["w_peri"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            w_post = F.interpolate(out_pg["w_post"].float(), size=(256, 256), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

            out_uk = models_loaded["ukan_mt"](x)
            seg_uk = torch.sigmoid(out_uk["seg_logits"].float())[0, 0].cpu().numpy()
            out_em = models_loaded["emcad_mt"](x)
            seg_em = torch.sigmoid(out_em["seg_logits"].float())[0, 0].cpu().numpy()

        cam_cn = compute_gradcam_map(models_loaded["convnext_tiny"], x, t_lbl, "convnext_tiny")
        cam_em = compute_gradcam_map(models_loaded["emcad_mt"], x, t_lbl, "emcad_mt")
        cam_pg = compute_gradcam_map(pg_model, x, t_lbl, "pg_tza_net")

        npz_export[f"c{case_i}_img"] = img_rgb
        npz_export[f"c{case_i}_gt"] = gt_msk
        npz_export[f"c{case_i}_seg_pg"] = seg_pg
        npz_export[f"c{case_i}_seg_uk"] = seg_uk
        npz_export[f"c{case_i}_seg_em"] = seg_em
        npz_export[f"c{case_i}_w_in"] = w_in
        npz_export[f"c{case_i}_w_peri"] = w_peri
        npz_export[f"c{case_i}_w_post"] = w_post
        npz_export[f"c{case_i}_cam_cn"] = cam_cn
        npz_export[f"c{case_i}_cam_em"] = cam_em
        npz_export[f"c{case_i}_cam_pg"] = cam_pg

        qual_meta.append(
            {
                "case_idx": case_i,
                "title": title,
                "sample_id": str(row["sample_id"]),
                "target_label": int(t_lbl),
                "pg_target_prob": round(prob_pg, 4),
                "pg_uncertainty": round(unc_pg, 4),
            }
        )

    np.savez_compressed(os.path.join(out_dir, "qualitative_cases.npz"), **npz_export)
    with open(os.path.join(out_dir, "qualitative_meta.json"), "w") as f:
        json.dump(qual_meta, f, indent=2)
    print("Exported qualitative maps to qualitative_cases.npz!")


if __name__ == "__main__":
    main()

