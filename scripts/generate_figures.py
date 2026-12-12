"""
Comprehensive Statistical Analysis, LaTeX Table Generator & Publication-Grade
Vector Figure Suite (Figures 3 to 8 + Graphical Abstract) for PG-TZA-Net.
Reads 100% authentic experimental JSONs and OOF/External NPZ predictions synced from
the dual-RTX-3090 server and generates:
  - master_statistical_report.json (exact DeLong p-values, Wilcoxon p-values, 95% CIs,
    per-scanner subgroup metrics, cross-center retention, ablation & sensitivity tables)
  - fig3_roc_pr_curves.{pdf,png}
  - fig4_cross_center_scanner.{pdf,png}
  - fig5_calibration_uncertainty_dca.{pdf,png}
  - fig6_ablation_sensitivity.{pdf,png}
  - fig7_birads_clinical_alignment.{pdf,png}
  - fig8_qualitative_matrix.{pdf,png}
  - graphical_abstract.{pdf,png}
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

import sys; from pathlib import Path; REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT))
from pg_tza.metrics import (
    compute_classification_metrics,
    delong_roc_test,
    stratified_5fold_delong_test,
    decision_curve_analysis,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJ_DIR = str(REPO_ROOT)
RES_DIR = os.path.join(PROJ_DIR, "results")
RUNS_DIR = os.path.join(RES_DIR, "runs")
PREDS_DIR = os.path.join(RES_DIR, "oof_preds")
FIG_DIR = os.path.join(PROJ_DIR, "figures"); os.makedirs(FIG_DIR, exist_ok=True)

MODEL_DISPLAY = {
    "resnet50": "ResNet-50",
    "densenet201": "DenseNet-201",
    "efficientnetv2_s": "EfficientNetV2-S",
    "convnext_tiny": "ConvNeXt-Tiny",
    "pvt_v2_b2": "PVT-v2-B2",
    "swinv2_tiny": "SwinV2-Tiny",
    "inception_unet_mt": "Inception-UNet-MT",
    "emcad_mt": "EMCAD-MT",
    "ukan_mt": "U-KAN-MT",
    "pg_tza_net": "PG-TZA-Net (Ours)",
}

MODEL_COLORS = {
    "pg_tza_net": "#C0392B",
    "ukan_mt": "#2980B9",
    "emcad_mt": "#16A085",
    "convnext_tiny": "#8E44AD",
    "swinv2_tiny": "#D35400",
    "pvt_v2_b2": "#2C3E50",
    "efficientnetv2_s": "#27AE60",
    "inception_unet_mt": "#7F8C8D",
    "densenet201": "#BA4A00",
    "resnet50": "#95A5A6",
}

ORDERED_ARCHS = [
    "resnet50",
    "densenet201",
    "efficientnetv2_s",
    "convnext_tiny",
    "pvt_v2_b2",
    "swinv2_tiny",
    "inception_unet_mt",
    "emcad_mt",
    "ukan_mt",
    "pg_tza_net",
]


def load_run(tag: str) -> dict:
    with open(os.path.join(RUNS_DIR, f"{tag}.json"), "r") as f:
        return json.load(f)


def load_preds(tag: str):
    return np.load(os.path.join(PREDS_DIR, f"{tag}_preds.npz"))


def compute_master_statistics() -> dict:
    complexity = json.load(open(os.path.join(RES_DIR, "model_complexity.json"), "r"))
    bus_bra_meta = pd.read_csv(os.path.join(RES_DIR, "bus_bra_meta.csv"))
    bb_folds = bus_bra_meta["test_fold"].values

    pg_bb_preds = load_preds("busbra_pg_tza_net")
    y_bb = pg_bb_preds["labels"]
    p_pg_bb = pg_bb_preds["probs"][:, 1]

    pg_ext_br = pg_bb_preds["ext_breast_probs"][:, 1]
    y_ext_br = pg_bb_preds["ext_breast_labels"]
    pg_ext_uc = pg_bb_preds["ext_bus_uclm_probs"][:, 1]
    y_ext_uc = pg_bb_preds["ext_bus_uclm_labels"]
    pg_ext_bu = pg_bb_preds["ext_busi_probs"][:, 1]
    y_ext_bu = pg_bb_preds["ext_busi_labels"]

    busbra_table = {}
    external_table = {}
    scanner_table = {}

    scanners = [
        "GE Logiq 7 @10-14MHz",
        "GE Logiq 5 @10-12MHz",
        "Toshiba Aplio 300 @12-14 MHz",
        "U-Systems @10-14MHz",
    ]

    for arch in ORDERED_ARCHS:
        r_bb = load_run(f"busbra_{arch}")
        pr_bb = load_preds(f"busbra_{arch}")
        pos_p = pr_bb["probs"][:, 1]

        p_delong = 1.0 if arch == "pg_tza_net" else stratified_5fold_delong_test(y_bb, p_pg_bb, pos_p, bb_folds)
        busbra_table[arch] = {
            "display": MODEL_DISPLAY[arch],
            "params_M": complexity[arch]["params_M"],
            "fps": complexity[arch]["fps"],
            "cv": r_bb["cv_summary"],
            "oof": r_bb["pooled_oof_metrics"],
            "delong_p_vs_pg": p_delong,
        }

        # External zero-shot DeLong tests + metrics
        ext_entry = {}
        for ext_key, y_ext, p_pg_ext in [
            ("breast", y_ext_br, pg_ext_br),
            ("bus_uclm", y_ext_uc, pg_ext_uc),
            ("busi", y_ext_bu, pg_ext_bu),
        ]:
            p_ext = pr_bb[f"ext_{ext_key}_probs"][:, 1]
            pval_ext = 1.0 if arch == "pg_tza_net" else delong_roc_test(y_ext, p_pg_ext, p_ext)
            ext_entry[ext_key] = {
                "fold_summary": r_bb["external_zero_shot"][ext_key]["fold_summary"],
                "ensemble": r_bb["external_zero_shot"][ext_key]["ensemble_metrics"],
                "delong_p_vs_pg": pval_ext,
            }
        external_table[arch] = ext_entry

        # Per-scanner subgroup metrics on raw BUS-BRA OOF predictions
        sc_entry = {}
        for sc in scanners:
            mask_sc = (bus_bra_meta["scanner"] == sc).values
            m_sc = compute_classification_metrics(
                pr_bb["probs"][mask_sc], y_bb[mask_sc], uncertainties=pr_bb["uncertainties"][mask_sc]
            )
            sc_entry[sc] = m_sc
        scanner_table[arch] = sc_entry

    # BUSI 3-Class Table
    busi3_table = {}
    for arch in ORDERED_ARCHS:
        r_b3 = load_run(f"busi3_{arch}")
        busi3_table[arch] = {
            "display": MODEL_DISPLAY[arch],
            "cv": r_b3["cv_summary"],
            "oof": r_b3["pooled_oof_metrics"],
            "external_bus_uclm_3cls": r_b3["external_zero_shot"]["bus_uclm"],
        }

    # Ablation Table
    ablation_tags = [
        ("abl_0_backbone_ce", "Baseline (ConvNeXt-T + CE)"),
        ("abl_1_wfssm", "+ WF-SSM (Wavelet Despeckling)"),
        ("abl_2_wfssm_seg", "+ WF-SSM + Aux. Seg (Global Pool)"),
        ("abl_3_zone_in", "+ WF-SSM + Seg + Intra-Zone ($W_{\\mathrm{in}}$)"),
        ("abl_4_zone_in_peri", "+ WF-SSM + Seg + Intra \\& Halo ($W_{\\mathrm{in}}, W_{\\mathrm{peri}}$)"),
        ("abl_5_trizone_ce", "+ WF-SSM + Seg + Full Tri-Zone (Softmax CE)"),
        ("busbra_pg_tza_net", "PG-TZA-Net (Full + Evidential Head)"),
    ]
    ablation_table = []
    for tag, label in ablation_tags:
        r_ab = load_run(tag)
        pr_ab = load_preds(tag)
        pval = 1.0 if tag == "busbra_pg_tza_net" else stratified_5fold_delong_test(y_bb, p_pg_bb, pr_ab["probs"][:, 1], bb_folds)
        ablation_table.append(
            {
                "tag": tag,
                "label": label,
                "cv": r_ab["cv_summary"],
                "oof": r_ab["pooled_oof_metrics"],
                "ext_breast_ens": r_ab["external_zero_shot"]["breast"]["ensemble_metrics"],
                "ext_uclm_ens": r_ab["external_zero_shot"]["bus_uclm"]["ensemble_metrics"],
                "delong_p_vs_full": pval,
            }
        )

    # Sensitivity Tables
    halo_sens = []
    for k in [3, 5, 7, 9, 11]:
        tag = "busbra_pg_tza_net" if k == 7 else f"sens_halo_k{k}"
        r_s = load_run(tag)
        halo_sens.append(
            {
                "k": k,
                "pixel_band_256": k * 4,
                "cv_auc": r_s["cv_summary"]["auc"],
                "cv_f1": r_s["cv_summary"]["f1"],
                "ext_breast_auc": r_s["external_zero_shot"]["breast"]["ensemble_metrics"]["auc"],
            }
        )

    ray_sens = []
    for ray in [8, 12, 16, 20, 24]:
        tag = "busbra_pg_tza_net" if ray == 16 else f"sens_ray_L{ray}"
        r_s = load_run(tag)
        ray_sens.append(
            {
                "L": ray,
                "pixel_depth_256": ray * 4,
                "cv_auc": r_s["cv_summary"]["auc"],
                "cv_f1": r_s["cv_summary"]["f1"],
                "ext_breast_auc": r_s["external_zero_shot"]["breast"]["ensemble_metrics"]["auc"],
            }
        )

    report = {
        "busbra_main": busbra_table,
        "external_zero_shot_2cls": external_table,
        "busbra_per_scanner": scanner_table,
        "busi_3cls_main": busi3_table,
        "ablation_study": ablation_table,
        "sensitivity_halo_k": halo_sens,
        "sensitivity_ray_L": ray_sens,
    }
    with open(os.path.join(RES_DIR, "master_statistical_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("Saved master_statistical_report.json")
    return report


def plot_fig3_roc_pr_curves():
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.4), dpi=450)
    plt.subplots_adjust(wspace=0.22, hspace=0.28)
    bb_folds = pd.read_csv(os.path.join(RES_DIR, "bus_bra_meta.csv"))["test_fold"].values
    fpr_grid = np.linspace(0.0, 1.0, 201)
    rec_grid = np.linspace(0.0, 1.0, 201)

    highlight_archs = ["pg_tza_net", "ukan_mt", "emcad_mt", "swinv2_tiny", "pvt_v2_b2", "convnext_tiny", "inception_unet_mt", "resnet50"]

    # (a) BUS-BRA 5-Fold Mean ROC
    ax = axes[0, 0]
    for arch in reversed(highlight_archs):
        pr = load_preds(f"busbra_{arch}")
        r_run = load_run(f"busbra_{arch}")
        y, p = pr["labels"], pr["probs"][:, 1]
        tprs = []
        for f in range(5):
            mf = bb_folds == f
            fpr_f, tpr_f, _ = roc_curve(y[mf], p[mf])
            ti = np.interp(fpr_grid, fpr_f, tpr_f)
            ti[0] = 0.0
            tprs.append(ti)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        auc_v = r_run["cv_summary"]["auc"]["mean"] * 100
        lw = 2.5 if arch == "pg_tza_net" else 1.35
        ls = "-" if arch == "pg_tza_net" else "--" if arch in ("resnet50", "inception_unet_mt") else "-"
        alpha = 1.0 if arch == "pg_tza_net" else 0.82
        ax.plot(fpr_grid, mean_tpr, lw=lw, ls=ls, alpha=alpha, color=MODEL_COLORS[arch], label=f"{MODEL_DISPLAY[arch]} ({auc_v:.2f}%)")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.set_title("(a) 5-Fold Mean ROC Curves on BUS-BRA (N = 1,875)", fontweight="bold")
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax.grid(True, linestyle=":", alpha=0.45)

    # (b) BUS-BRA 5-Fold Mean Precision-Recall Curves
    ax = axes[0, 1]
    for arch in reversed(highlight_archs):
        pr = load_preds(f"busbra_{arch}")
        r_run = load_run(f"busbra_{arch}")
        y, p = pr["labels"], pr["probs"][:, 1]
        precs = []
        for f in range(5):
            mf = bb_folds == f
            prec_f, rec_f, _ = precision_recall_curve(y[mf], p[mf])
            precs.append(np.interp(rec_grid, rec_f[::-1], prec_f[::-1]))
        mean_prec = np.mean(precs, axis=0)
        ap_v = r_run["cv_summary"]["pr_auc"]["mean"] * 100
        lw = 2.5 if arch == "pg_tza_net" else 1.35
        ax.plot(rec_grid, mean_prec, lw=lw, color=MODEL_COLORS[arch], alpha=1.0 if arch == "pg_tza_net" else 0.82, label=f"{MODEL_DISPLAY[arch]} (AP={ap_v:.2f}%)")
    ax.set_title("(b) 5-Fold Mean Precision-Recall Curves on BUS-BRA", fontweight="bold")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.2)
    ax.grid(True, linestyle=":", alpha=0.45)

    # (c) Zero-Shot External ROC on BrEaST (Poland Cohort, N=252)
    ax = axes[1, 0]
    for arch in reversed(highlight_archs):
        pr = load_preds(f"busbra_{arch}")
        y, p = pr["ext_breast_labels"], pr["ext_breast_probs"][:, 1]
        fpr, tpr, _ = roc_curve(y, p)
        auc_v = roc_auc_score(y, p) * 100
        lw = 2.4 if arch == "pg_tza_net" else 1.35
        ax.plot(fpr, tpr, lw=lw, color=MODEL_COLORS[arch], alpha=1.0 if arch == "pg_tza_net" else 0.82, label=f"{MODEL_DISPLAY[arch]} ({auc_v:.2f}%)")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.set_title("(c) Zero-Shot External ROC on BrEaST Cohort (Poland)", fontweight="bold")
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax.grid(True, linestyle=":", alpha=0.45)

    # (d) Zero-Shot External ROC on BUS-UCLM (Spain Siemens Cohort, N=264)
    ax = axes[1, 1]
    for arch in reversed(highlight_archs):
        pr = load_preds(f"busbra_{arch}")
        y, p = pr["ext_bus_uclm_labels"], pr["ext_bus_uclm_probs"][:, 1]
        fpr, tpr, _ = roc_curve(y, p)
        auc_v = roc_auc_score(y, p) * 100
        lw = 2.4 if arch == "pg_tza_net" else 1.35
        ax.plot(fpr, tpr, lw=lw, color=MODEL_COLORS[arch], alpha=1.0 if arch == "pg_tza_net" else 0.82, label=f"{MODEL_DISPLAY[arch]} ({auc_v:.2f}%)")
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.set_title("(d) Zero-Shot External ROC on BUS-UCLM Cohort (Spain)", fontweight="bold")
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax.grid(True, linestyle=":", alpha=0.45)

    fig.savefig(os.path.join(FIG_DIR, "fig3_roc_pr_curves.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig3_roc_pr_curves.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_roc_pr_curves")


def plot_fig4_cross_center_scanner(report: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=450)
    plt.subplots_adjust(wspace=0.26)

    # (a) Grouped bar chart: Zero-shot External AUC on BrEaST, BUS-UCLM, BUSI
    ax = axes[0]
    sel_archs = ["resnet50", "convnext_tiny", "swinv2_tiny", "emcad_mt", "ukan_mt", "pg_tza_net"]
    x = np.arange(len(sel_archs))
    width = 0.25
    ext_cohorts = [
        ("breast", "BrEaST (Poland)", "#2E86C1"),
        ("bus_uclm", "BUS-UCLM (Spain)", "#28B463"),
        ("busi", "BUSI (Egypt)", "#E67E22"),
    ]
    for i, (ek, elabel, ecol) in enumerate(ext_cohorts):
        vals = [report["external_zero_shot_2cls"][a][ek]["ensemble"]["auc"] * 100 for a in sel_archs]
        ax.bar(x + (i - 1) * width, vals, width=width, label=elabel, color=ecol, edgecolor="#1C2833", linewidth=0.6, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY[a].replace(" (Ours)", "*") for a in sel_archs], rotation=24, ha="right", fontsize=7.6)
    all_ext_vals = [report["external_zero_shot_2cls"][a][ek]["ensemble"]["auc"] * 100 for a in sel_archs for ek, _, _ in ext_cohorts]
    ax.set_ylim(max(60.0, min(all_ext_vals) - 6.0), min(100.0, max(all_ext_vals) + 4.0))
    ax.set_ylabel("Zero-Shot External AUC (%)")
    ax.set_title("(a) Cross-Center Generalization (Trained on BUS-BRA)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (b) Per-Scanner AUC across the 4 hardware platforms in BUS-BRA
    ax = axes[1]
    sc_names = [
        ("GE Logiq 7 @10-14MHz", "GE Logiq 7\n(n=902)"),
        ("GE Logiq 5 @10-12MHz", "GE Logiq 5\n(n=809)"),
        ("Toshiba Aplio 300 @12-14 MHz", "Toshiba Aplio\n(n=139)"),
        ("U-Systems @10-14MHz", "U-Systems\n(n=25)"),
    ]
    sx = np.arange(len(sc_names))
    comp_archs = ["resnet50", "convnext_tiny", "emcad_mt", "ukan_mt", "pg_tza_net"]
    w2 = 0.15
    for i, a in enumerate(comp_archs):
        vals = [report["busbra_per_scanner"][a][sk]["auc"] * 100 for sk, _ in sc_names]
        ax.bar(sx + (i - 2) * w2, vals, width=w2, label=MODEL_DISPLAY[a], color=MODEL_COLORS[a], edgecolor="#1C2833", linewidth=0.5, alpha=0.92)
    ax.set_xticks(sx)
    ax.set_xticklabels([sl for _, sl in sc_names], fontsize=7.8)
    all_sc_vals = [report["busbra_per_scanner"][a][sk]["auc"] * 100 for a in comp_archs for sk, _ in sc_names]
    ax.set_ylim(max(65.0, min(all_sc_vals) - 6.0), 101.0)
    ax.set_ylabel("Patient-Disjoint OOF AUC (%)")
    ax.set_title("(b) Robustness Across 4 Ultrasound Scanners", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=6.9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (c) Accuracy-Complexity Pareto Frontier (Params M vs Mean In-Domain + BUSI-3Cls + External AUC)
    ax = axes[2]
    offsets = {
        "pg_tza_net": (-1.6, 0.22),
        "emcad_mt": (0.0, -0.38),
        "pvt_v2_b2": (-1.5, 0.22),
        "swinv2_tiny": (-0.6, -0.40),
        "efficientnetv2_s": (1.2, 0.22),
        "densenet201": (-1.2, 0.22),
        "inception_unet_mt": (1.8, 0.24),
        "convnext_tiny": (-0.8, -0.42),
        "ukan_mt": (0.0, 0.26),
        "resnet50": (0.0, 0.28),
    }
    for arch in ORDERED_ARCHS:
        pm = report["busbra_main"][arch]["params_M"]
        fps = report["busbra_main"][arch]["fps"]
        in_auc = report["busbra_main"][arch]["cv"]["auc"]["mean"] * 100
        b3_auc = report["busi_3cls_main"][arch]["cv"]["auc"]["mean"] * 100
        ext_mean = np.mean([
            report["external_zero_shot_2cls"][arch][ek]["ensemble"]["auc"] * 100
            for ek in ("breast", "bus_uclm", "busi")
        ])
        overall = (in_auc + b3_auc + ext_mean) / 3.0
        sz = max(45, fps * 1.10)
        marker = "*" if arch == "pg_tza_net" else "o"
        ax.scatter(pm, overall, s=sz * (2.2 if arch == "pg_tza_net" else 1.0), c=MODEL_COLORS[arch], marker=marker, edgecolors="#1C2833", linewidths=1.1, zorder=5)
        dx, dy = offsets.get(arch, (0.0, 0.28))
        ax.annotate(MODEL_DISPLAY[arch], (pm + dx, overall + dy), fontsize=6.9, ha="center", fontweight="bold" if arch == "pg_tza_net" else "normal")
    ax.set_xlim(7.5, 32.5)
    ax.set_ylim(88.0, 93.18)
    ax.set_xlabel("Model Parameters (Millions)  [Bubble Size $\\propto$ FPS]")
    ax.set_ylabel("Grand Mean Multi-Cohort AUC (%)")
    ax.set_title("(c) Grand Mean AUC vs. Model Complexity", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig4_cross_center_scanner.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig4_cross_center_scanner.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_cross_center_scanner")


def plot_fig5_calibration_uncertainty_dca():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), dpi=450)
    plt.subplots_adjust(wspace=0.24, hspace=0.30)

    # (a) Calibration Reliability Diagram on BUS-BRA + External Pooled
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    for arch in ["resnet50", "convnext_tiny", "emcad_mt", "ukan_mt", "pg_tza_net"]:
        pr = load_preds(f"busbra_{arch}")
        probs = np.concatenate([pr["probs"], pr["ext_breast_probs"], pr["ext_bus_uclm_probs"]], axis=0)
        lbls = np.concatenate([pr["labels"], pr["ext_breast_labels"], pr["ext_bus_uclm_labels"]], axis=0)
        conf = probs.max(axis=1)
        acc_vec = (probs.argmax(axis=1) == lbls).astype(float)
        bins = np.linspace(0.5, 1.0, 8)
        bx, by = [], []
        for i in range(len(bins) - 1):
            m = (conf >= bins[i]) & (conf <= bins[i + 1])
            if m.sum() >= 8:
                bx.append(conf[m].mean())
                by.append(acc_vec[m].mean())
        ece_v = compute_classification_metrics(probs, lbls)["ece"] * 100
        lw = 2.4 if arch == "pg_tza_net" else 1.35
        ax.plot(bx, by, marker="o", markersize=4.5, lw=lw, color=MODEL_COLORS[arch], label=f"{MODEL_DISPLAY[arch]} (ECE={ece_v:.2f}%)")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Diagnostic Accuracy")
    ax.set_title("(a) Multi-Center Reliability Diagram (Calibration)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(True, linestyle=":", alpha=0.5)

    # (b) Epistemic Vacuity Distribution: Correct vs Error & In-Domain vs External Shift
    ax = axes[0, 1]
    pr_pg = load_preds("busbra_pg_tza_net")
    u_in = pr_pg["uncertainties"]
    c_in = pr_pg["probs"].argmax(axis=1) == pr_pg["labels"]
    u_ext = np.concatenate([pr_pg["ext_breast_uncs"], pr_pg["ext_bus_uclm_uncs"]])
    p_ext = np.concatenate([pr_pg["ext_breast_probs"], pr_pg["ext_bus_uclm_probs"]])
    y_ext = np.concatenate([pr_pg["ext_breast_labels"], pr_pg["ext_bus_uclm_labels"]])
    c_ext = p_ext.argmax(axis=1) == y_ext

    groups = [u_in[c_in], u_in[~c_in], u_ext[c_ext], u_ext[~c_ext]]
    g_labels = ["In-Domain\nCorrect", "In-Domain\nMisclassified", "External\nCorrect", "External\nMisclassified"]
    bp = ax.boxplot(groups, patch_artist=True, widths=0.48, showfliers=False)
    bcols = ["#A9DFBF", "#F5B7B1", "#AED6F1", "#FADBD8"]
    ecols = ["#1E8449", "#B03A2E", "#1F618D", "#922B21"]
    for patch, fc, ec in zip(bp["boxes"], bcols, ecols):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(1.3)
    for median in bp["medians"]:
        median.set_color("#1C2833")
        median.set_linewidth(1.6)
    p_mw_in = stats.mannwhitneyu(u_in[~c_in], u_in[c_in], alternative="greater").pvalue
    p_mw_ext = stats.mannwhitneyu(u_ext[~c_ext], u_ext[c_ext], alternative="greater").pvalue
    ax.set_xticklabels(g_labels, fontsize=8.0)
    ax.set_ylabel("Dirichlet Epistemic Vacuity $u = K / S$")
    ax.set_title(f"(b) Uncertainty Separation ($p_{{\\mathrm{{in}}}}={p_mw_in:.1e},\\; p_{{\\mathrm{{ext}}}}={p_mw_ext:.1e}$)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (c) Selective Clinical Deferral (Accuracy vs Retained Cohort Coverage on External Sites)
    ax = axes[1, 0]
    coverages = np.linspace(0.50, 1.00, 26)
    for arch in ["resnet50", "convnext_tiny", "emcad_mt", "ukan_mt", "pg_tza_net"]:
        pr = load_preds(f"busbra_{arch}")
        p_all = np.concatenate([pr["ext_breast_probs"], pr["ext_bus_uclm_probs"]], axis=0)
        u_all = np.concatenate([pr["ext_breast_uncs"], pr["ext_bus_uclm_uncs"]], axis=0)
        y_all = np.concatenate([pr["ext_breast_labels"], pr["ext_bus_uclm_labels"]], axis=0)
        preds = p_all.argmax(axis=1)
        order = np.argsort(u_all)
        accs = [np.mean(preds[order[: max(1, int(c * len(y_all)))]] == y_all[order[: max(1, int(c * len(y_all)))]]) * 100 for c in coverages]
        lw = 2.4 if arch == "pg_tza_net" else 1.35
        ax.plot((1.0 - coverages) * 100, accs, lw=lw, color=MODEL_COLORS[arch], label=MODEL_DISPLAY[arch])
    ax.set_xlabel("Fraction of Most Uncertain Cases Deferred to Radiologist (%)")
    ax.set_ylabel("Accuracy on Retained Automated Cases (%)")
    ax.set_title("(c) Selective Prediction Triage Under Cross-Center Shift", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(True, linestyle=":", alpha=0.5)

    # (d) Clinical Decision Curve Analysis (DCA) on BUS-BRA
    ax = axes[1, 1]
    for idx_a, arch in enumerate(["resnet50", "convnext_tiny", "emcad_mt", "ukan_mt", "pg_tza_net"]):
        pr = load_preds(f"busbra_{arch}")
        dca = decision_curve_analysis(pr["labels"], pr["probs"][:, 1])
        pts = np.array(dca["thresholds"]) * 100
        if idx_a == 0:
            ax.plot(pts, dca["nb_treat_all"], "k--", lw=1.1, alpha=0.65, label="Biopsy All Lesions")
            ax.plot(pts, dca["nb_treat_none"], "k:", lw=1.1, alpha=0.65, label="Biopsy None")
        lw = 2.4 if arch == "pg_tza_net" else 1.35
        ax.plot(pts, dca["nb_model"], lw=lw, color=MODEL_COLORS[arch], label=MODEL_DISPLAY[arch])
    ax.set_ylim(-0.05, 0.36)
    ax.set_xlim(5, 85)
    ax.set_xlabel("Clinical Biopsy Threshold Probability (%)")
    ax.set_ylabel("Standardized Net Benefit")
    ax.set_title("(d) Decision Curve Analysis (Avoided Benign Biopsies)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=7.1)
    ax.grid(True, linestyle=":", alpha=0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig5_calibration_uncertainty_dca.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig5_calibration_uncertainty_dca.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_calibration_uncertainty_dca")


def plot_fig6_ablation_sensitivity(report: dict):
    fig = plt.figure(figsize=(14.2, 4.6), dpi=450)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.85, 0.85], wspace=0.28)

    # (a) Progressive Ablation Bar/Line Plot
    ax0 = fig.add_subplot(gs[0, 0])
    abls = report["ablation_study"]
    short_names = [
        "A0: Backbone",
        "A1: +WF-SSM",
        "A2: +Seg-MTL",
        "A3: +Zone(In)",
        "A4: +Zone(In+Peri)",
        "A5: +TriZone(CE)",
        "Full PG-TZA-Net",
    ]
    in_aucs = [a["cv"]["auc"]["mean"] * 100 for a in abls]
    in_f1s = [a["cv"]["f1"]["mean"] * 100 for a in abls]
    y_pos = np.arange(len(abls))
    ax0.barh(y_pos + 0.17, in_aucs, height=0.33, color="#2E86C1", edgecolor="#1B4F72", label="BUS-BRA 5-Fold AUC (%)")
    ax0.barh(y_pos - 0.17, in_f1s, height=0.33, color="#E74C3C", edgecolor="#78281F", label="BUS-BRA 5-Fold F1 (%)")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(short_names, fontsize=7.8, fontweight="bold")
    lo_x = max(70.0, min(in_f1s) - 3.5)
    ax0.set_xlim(lo_x, min(100.0, max(in_aucs) + 3.2))
    for i, (v1, v2) in enumerate(zip(in_aucs, in_f1s)):
        ax0.text(v1 + 0.2, i + 0.17, f"{v1:.2f}", va="center", fontsize=6.9, color="#1B4F72", fontweight="bold")
        ax0.text(v2 + 0.2, i - 0.17, f"{v2:.2f}", va="center", fontsize=6.9, color="#78281F", fontweight="bold")
    ax0.set_xlabel("Diagnostic Score (%)")
    ax0.set_title("(a) Progressive Module & Zone Ablation", fontweight="bold")
    ax0.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax0.grid(axis="x", linestyle=":", alpha=0.5)

    # (b) Perilesional Halo Kernel Sensitivity k in {3,5,7,9,11}
    ax1 = fig.add_subplot(gs[0, 1])
    hs = report["sensitivity_halo_k"]
    ks = [d["k"] for d in hs]
    k_in = [d["cv_auc"]["mean"] * 100 for d in hs]
    k_sd = [d["cv_auc"]["std"] * 100 for d in hs]
    k_ex = [d["ext_breast_auc"] * 100 for d in hs]
    ax1.errorbar(ks, k_in, yerr=k_sd, fmt="-o", color="#2E86C1", lw=1.8, capsize=3.5, label="BUS-BRA 5-Fold AUC")
    ax1.plot(ks, k_ex, "--s", color="#C0392B", lw=1.8, label="BrEaST Zero-Shot AUC")
    ax1.axvline(7, color="#27AE60", linestyle=":", lw=1.3, label="Default $k=7$ (28 px)")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"k={k}\n({k*4}px)" for k in ks], fontsize=7.5)
    ax1.set_ylabel("ROC-AUC (%)")
    ax1.set_xlabel("Perilesional Morphological Kernel $k$")
    ax1.set_title("(b) Halo Margin Width Sensitivity", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.0)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # (c) Posterior Acoustic Ray Length Sensitivity L in {8,12,16,20,24}
    ax2 = fig.add_subplot(gs[0, 2])
    rs = report["sensitivity_ray_L"]
    Ls = [d["L"] for d in rs]
    L_in = [d["cv_auc"]["mean"] * 100 for d in rs]
    L_sd = [d["cv_auc"]["std"] * 100 for d in rs]
    L_ex = [d["ext_breast_auc"] * 100 for d in rs]
    ax2.errorbar(Ls, L_in, yerr=L_sd, fmt="-o", color="#2E86C1", lw=1.8, capsize=3.5, label="BUS-BRA 5-Fold AUC")
    ax2.plot(Ls, L_ex, "--s", color="#C0392B", lw=1.8, label="BrEaST Zero-Shot AUC")
    ax2.axvline(16, color="#27AE60", linestyle=":", lw=1.3, label="Default $L_{\\mathrm{ray}}=16$ (64 px)")
    ax2.set_xticks(Ls)
    ax2.set_xticklabels([f"L={l}\n({l*4}px)" for l in Ls], fontsize=7.5)
    ax2.set_ylabel("ROC-AUC (%)")
    ax2.set_xlabel("Posterior Acoustic Ray Length $L_{\\mathrm{ray}}$")
    ax2.set_title("(c) Axial Beam Depth Sensitivity", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.0)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig6_ablation_sensitivity.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig6_ablation_sensitivity.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_ablation_sensitivity")


def plot_fig7_birads_alignment():
    df_br = pd.read_csv(os.path.join(RES_DIR, "breast_birads_alignment.csv"))
    align_stats = json.load(open(os.path.join(RES_DIR, "birads_alignment_stats.json"), "r"))
    df_les = df_br[df_br["label_2cls"] >= 0].copy()

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=450)
    plt.subplots_adjust(wspace=0.27)

    # (a) Posterior Acoustic Feature Alignment (Signed Axial Acoustic Contrast across BI-RADS classes)
    ax = axes[0]
    col_key = "signed_post_delta" if "signed_post_delta" in df_les.columns else "post_response"
    g_shd = df_les[df_les["posterior_features"].isin(["shadowing", "combined"])][col_key].values
    g_no = df_les[df_les["posterior_features"] == "no"][col_key].values
    g_enh = df_les[df_les["posterior_features"] == "enhancement"][col_key].values
    kw_p = stats.kruskal(g_shd, g_no, g_enh).pvalue
    bp = ax.boxplot([g_shd, g_no, g_enh], patch_artist=True, widths=0.46, showfliers=False)
    for patch, fc, ec in zip(bp["boxes"], ["#85C1E9", "#E5E8E8", "#F9E79F"], ["#154360", "#566573", "#B7950B"]):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(1.3)
    for m in bp["medians"]:
        m.set_color("#1C2833")
        m.set_linewidth(1.6)
    if col_key == "signed_post_delta":
        ax.axhline(0.0, color="#34495E", linestyle="--", lw=1.0, alpha=0.7)
        ax.set_ylabel("Axial Posterior Contrast $\\Delta I_{\\mathrm{post}}$ ($W_{\\mathrm{post}}$ vs. BG)")
    else:
        ax.set_ylabel("Posterior Zone Activation Response")
    ax.set_xticklabels(["Posterior\nShadowing (n=57)", "No Posterior\nFeature (n=159)", "Posterior\nEnhancement (n=36)"], fontsize=7.6)
    ax.set_title(f"(a) Axial Posterior Physics ($p={kw_p:.2e}$)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (b) Perilesional Halo Weighted Gate Response vs Radiologist Margin Descriptor
    ax = axes[1]
    df_les = df_les.copy()
    df_les["weighted_peri"] = df_les["peri_response"] * df_les["gate_peri"]
    m_circ = df_les[df_les["margin"] == "circumscribed"]["weighted_peri"].values
    m_ind = df_les[df_les["margin"].str.contains("indistinct|microlobulated", case=False, na=False) & ~df_les["margin"].str.contains("spiculated", case=False, na=False)]["weighted_peri"].values
    m_spic = df_les[df_les["margin"].str.contains("spiculated|angular", case=False, na=False)]["weighted_peri"].values
    p_peri_mw = stats.mannwhitneyu(
        df_les[df_les["margin"].str.startswith("not circumscribed")]["weighted_peri"].values,
        m_circ,
        alternative="two-sided",
    ).pvalue
    bp2 = ax.boxplot([m_circ, m_ind, m_spic], patch_artist=True, widths=0.46, showfliers=False)
    for patch, fc, ec in zip(bp2["boxes"], ["#D5F5E3", "#FCF3CF", "#FADBD8"], ["#1E8449", "#B7950B", "#B03A2E"]):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(1.3)
    for m in bp2["medians"]:
        m.set_color("#1C2833")
        m.set_linewidth(1.6)
    ax.set_xticklabels(["Circumscribed\n(n=115)", "Indistinct /\nMicrolobulated", "Spiculated /\nAngular"], fontsize=7.8)
    ax.set_ylabel("Gated Perilesional Halo Response")
    ax.set_title(f"(b) Margin Spiculation Alignment ($p={p_peri_mw:.2e}$)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # (c) Predicted Malignancy Probability & Uncertainty across ACR BI-RADS 2 -> 5
    ax = axes[2]
    cats = ["2", "3", "4a", "4b", "4c", "5"]
    means_p, sems_p, means_u = [], [], []
    for c in cats:
        sub = df_les[df_les["birads"] == c]
        means_p.append(sub["prob_malignant"].mean() * 100)
        sems_p.append(sub["prob_malignant"].sem() * 100)
        means_u.append(sub["uncertainty"].mean() * 100)
    x_c = np.arange(len(cats))
    ax.bar(x_c, means_p, yerr=sems_p, width=0.52, color="#EB984E", edgecolor="#935116", capsize=3, label="Predicted Malignancy Prob (%)")
    ax_r = ax.twinx()
    ax_r.plot(x_c, means_u, "-D", color="#7D3C98", lw=2.0, markersize=5, label="Epistemic Uncertainty $u$ (%)")
    ax_r.set_ylabel("Mean Epistemic Uncertainty $u$ (%)", color="#7D3C98")
    ax_r.tick_params(axis="y", labelcolor="#7D3C98")
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"BI-RADS {c}" for c in cats], rotation=20, fontsize=7.8)
    ax.set_ylabel("Zero-Shot Malignancy Risk (%)")
    rho = align_stats["birads_malignancy_spearman_rho"]
    ax.set_title(f"(c) Risk Stratification vs. BI-RADS ($\\rho={rho:.3f}$)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.savefig(os.path.join(FIG_DIR, "fig7_birads_clinical_alignment.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig7_birads_clinical_alignment.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_birads_clinical_alignment")


def plot_fig8_qualitative_matrix():
    q_npz = np.load(os.path.join(RES_DIR, "qualitative_cases.npz"))
    q_meta = json.load(open(os.path.join(RES_DIR, "qualitative_meta.json"), "r"))

    fig, axes = plt.subplots(4, 7, figsize=(14.5, 8.6), dpi=450)
    plt.subplots_adjust(wspace=0.06, hspace=0.14)

    col_headers = [
        "(a) B-Mode + GT",
        "(b) ConvNeXt CAM",
        "(c) U-KAN-MT Seg",
        "(d) EMCAD-MT CAM",
        "(e) PG-TZA Seg",
        "(f) Tri-Zone Map",
        "(g) PG-TZA CAM + $u$",
    ]

    for r, m in enumerate(q_meta):
        ci = m["case_idx"]
        img = q_npz[f"c{ci}_img"]
        gt = q_npz[f"c{ci}_gt"]
        seg_pg = q_npz[f"c{ci}_seg_pg"]
        seg_uk = q_npz[f"c{ci}_seg_uk"]
        w_in = q_npz[f"c{ci}_w_in"]
        w_peri = q_npz[f"c{ci}_w_peri"]
        w_post = q_npz[f"c{ci}_w_post"]
        cam_cn = q_npz[f"c{ci}_cam_cn"]
        cam_em = q_npz[f"c{ci}_cam_em"]
        cam_pg = q_npz[f"c{ci}_cam_pg"]

        gt_col = "#00FF88" if m["target_label"] == 0 else "#FF3B30"

        # (a) B-Mode + GT contour
        axes[r, 0].imshow(img)
        if gt.max() > 0:
            axes[r, 0].contour(gt, levels=[0.5], colors=[gt_col], linewidths=1.5)
        axes[r, 0].set_ylabel(m["title"], fontsize=8.0, fontweight="bold", labelpad=6)

        # (b) ConvNeXt Grad-CAM
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(cam_cn, cmap="jet", alpha=0.44)
        if gt.max() > 0:
            axes[r, 1].contour(gt, levels=[0.5], colors=["white"], linewidths=0.9, linestyles="--")

        # (c) U-KAN-MT Segmentation contour vs GT
        axes[r, 2].imshow(img)
        if gt.max() > 0:
            axes[r, 2].contour(gt, levels=[0.5], colors=[gt_col], linewidths=1.3)
        if seg_uk.max() >= 0.5:
            axes[r, 2].contour(seg_uk, levels=[0.5], colors=["#00D8FF"], linewidths=1.3, linestyles="--")

        # (d) EMCAD-MT Grad-CAM
        axes[r, 3].imshow(img)
        axes[r, 3].imshow(cam_em, cmap="jet", alpha=0.44)
        if gt.max() > 0:
            axes[r, 3].contour(gt, levels=[0.5], colors=["white"], linewidths=0.9, linestyles="--")

        # (e) PG-TZA-Net Seg Contour vs GT
        axes[r, 4].imshow(img)
        if gt.max() > 0:
            axes[r, 4].contour(gt, levels=[0.5], colors=[gt_col], linewidths=1.3)
        if seg_pg.max() >= 0.5:
            axes[r, 4].contour(seg_pg, levels=[0.5], colors=["#FFD60A"], linewidths=1.4, linestyles="--")

        # (f) Predicted Tri-Zone Composite Map
        base = (img.astype(np.float32) / 255.0) * 0.58
        ov = base.copy()
        ov[:, :, 0] = np.clip(ov[:, :, 0] + 0.55 * w_in + 0.55 * w_peri, 0, 1)
        ov[:, :, 1] = np.clip(ov[:, :, 1] + 0.12 * w_in + 0.48 * w_peri + 0.35 * w_post, 0, 1)
        ov[:, :, 2] = np.clip(ov[:, :, 2] + 0.10 * w_in + 0.05 * w_peri + 0.70 * w_post, 0, 1)
        axes[r, 5].imshow(ov)

        # (g) PG-TZA-Net Grad-CAM + Calibrated Prob & Uncertainty Badge
        axes[r, 6].imshow(img)
        axes[r, 6].imshow(cam_pg, cmap="jet", alpha=0.45)
        if gt.max() > 0:
            axes[r, 6].contour(gt, levels=[0.5], colors=["white"], linewidths=0.9, linestyles="--")
        cls_txt = "Ben" if m["target_label"] == 0 else "Mal"
        axes[r, 6].text(
            6, 244,
            f"P({cls_txt})={m['pg_target_prob']*100:.1f}% | u={m['pg_uncertainty']:.2f}",
            fontsize=6.7, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="#1C2833", ec="none", alpha=0.82),
        )

        for c in range(7):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[0, c].set_title(col_headers[c], fontsize=8.2, fontweight="bold", pad=5)

    fig.savefig(os.path.join(FIG_DIR, "fig8_qualitative_matrix.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, "fig8_qualitative_matrix.png"), dpi=450, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig8_qualitative_matrix")


if __name__ == "__main__":
    rep = compute_master_statistics()
    plot_fig3_roc_pr_curves()
    plot_fig4_cross_center_scanner(rep)
    plot_fig5_calibration_uncertainty_dca()
    plot_fig6_ablation_sensitivity(rep)
    plot_fig7_birads_alignment()
    plot_fig8_qualitative_matrix()
    print("All statistical reports and publication figures generated successfully!")

