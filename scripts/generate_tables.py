"""
Auto-generates LaTeX booktabs tables (Tables 2, 3, 4, 5, 6) directly from
master_statistical_report.json so every single number, standard deviation,
and DeLong p-value in the Elsevier manuscript is 100% programmatically synchronized.
"""

import os
import json

from pathlib import Path; PROJ_DIR = str(Path(__file__).resolve().parents[1])
RES_DIR = os.path.join(PROJ_DIR, "results")
MAN_DIR = os.path.join(PROJ_DIR, "results", "latex_tables")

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


def fmt_ms(d: dict, scale: float = 100.0, bold: bool = False, underline: bool = False) -> str:
    s = f"{d['mean']*scale:.2f}$\\pm${d['std']*scale:.2f}"
    if bold:
        return f"\\textbf{{{s}}}"
    if underline:
        return f"\\underline{{{s}}}"
    return s


def fmt_val(v: float, scale: float = 100.0, bold: bool = False, underline: bool = False) -> str:
    s = f"{v*scale:.2f}"
    if bold:
        return f"\\textbf{{{s}}}"
    if underline:
        return f"\\underline{{{s}}}"
    return s


def fmt_p(p: float) -> str:
    if p >= 0.9999:
        return "---"
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def rank_flags(vals: list, higher_better: bool = True):
    arr = list(enumerate(vals))
    arr_sorted = sorted(arr, key=lambda x: x[1], reverse=higher_better)
    best_i = arr_sorted[0][0]
    sec_i = arr_sorted[1][0] if len(arr_sorted) > 1 else -1
    return best_i, sec_i


def main():
    rep = json.load(open(os.path.join(RES_DIR, "master_statistical_report.json"), "r"))
    bb = rep["busbra_main"]
    ext = rep["external_zero_shot_2cls"]
    sc_rep = rep["busbra_per_scanner"]
    b3 = rep["busi_3cls_main"]
    abls = rep["ablation_study"]

    tex_blocks = []

    # =========================================================================
    # Table 2: Main 5-Fold Patient-Disjoint Benchmark on BUS-BRA (N=1,875)
    # =========================================================================
    metrics_t2 = [
        ("auc", True),
        ("acc", True),
        ("f1", True),
        ("sensitivity", True),
        ("specificity", True),
        ("mcc", True),
        ("ece", False),
    ]
    ranks_t2 = {}
    for mk, hb in metrics_t2:
        vals = [bb[a]["cv"][mk]["mean"] for a in ORDERED_ARCHS]
        ranks_t2[mk] = rank_flags(vals, higher_better=hb)

    seg_archs = [a for a in ORDERED_ARCHS if "dice" in bb[a]["cv"]]
    best_dice_a = max(seg_archs, key=lambda a: bb[a]["cv"]["dice"]["mean"])

    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Five-fold patient-disjoint cross-validation performance (Mean$\\pm$SD, \\%) and computational complexity on the multi-scanner \\textbf{BUS-BRA} benchmark ($N=1,875$ images, $1,064$ patients). Best results are in \\textbf{bold} and second-best are \\underline{underlined}. $p$-values compare correlated ROC curves against PG-TZA-Net via exact fold-stratified two-sided DeLong's test.}",
        "\\label{tab:busbra_main}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc c}",
        "\\toprule",
        "Method & Params (M) & FPS & AUC (\\%) $\\uparrow$ & Acc (\\%) $\\uparrow$ & F1 (\\%) $\\uparrow$ & Sens (\\%) $\\uparrow$ & Spec (\\%) $\\uparrow$ & ECE (\\%) $\\downarrow$ & Aux. Dice (\\%) $\\uparrow$ & DeLong $p$ \\\\",
        "\\midrule",
    ]
    for idx, a in enumerate(ORDERED_ARCHS):
        if idx == 9:
            lines.append("\\midrule")
        row_cells = [
            f"\\textbf{{{bb[a]['display']}}}" if a == "pg_tza_net" else bb[a]["display"],
            f"{bb[a]['params_M']:.2f}",
            f"{bb[a]['fps']:.1f}",
        ]
        for mk in ["auc", "acc", "f1", "sensitivity", "specificity", "ece"]:
            b_i, s_i = ranks_t2[mk]
            row_cells.append(fmt_ms(bb[a]["cv"][mk], bold=(idx == b_i), underline=(idx == s_i)))
        if "dice" in bb[a]["cv"]:
            row_cells.append(fmt_ms(bb[a]["cv"]["dice"], bold=(a == best_dice_a)))
        else:
            row_cells.append("---")
        row_cells.append(fmt_p(bb[a]["delong_p_vs_pg"]))
        lines.append(" & ".join(row_cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    tex_blocks.append("\n".join(lines))

    # =========================================================================
    # Table 3: Main 5-Fold Benchmark on BUSI 3-Class (Normal / Benign / Malignant) + Zero-Shot BUS-UCLM 3-Class
    # =========================================================================
    ranks_t3 = {}
    for mk, hb in [("auc", True), ("acc", True), ("f1", True), ("sensitivity", True), ("specificity", True), ("ece", False)]:
        ranks_t3[mk] = rank_flags([b3[a]["cv"][mk]["mean"] for a in ORDERED_ARCHS], hb)
    b3_ext_auc_r = rank_flags([b3[a]["external_bus_uclm_3cls"]["ensemble_metrics"]["auc"] for a in ORDERED_ARCHS], True)
    b3_ext_acc_r = rank_flags([b3[a]["external_bus_uclm_3cls"]["ensemble_metrics"]["acc"] for a in ORDERED_ARCHS], True)

    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Three-class diagnostic performance (Normal vs.\\ Benign vs.\\ Malignant, Mean$\\pm$SD, \\%) on \\textbf{BUSI} ($N=780$, dHash duplicate-protected 5-fold CV) and zero-shot 3-class cross-center generalization to \\textbf{BUS-UCLM} ($N=683$, Spain).}",
        "\\label{tab:busi_3cls}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc cc}",
        "\\toprule",
        " & \\multicolumn{6}{c}{In-Domain BUSI 3-Class (5-Fold Group-Disjoint CV)} & \\multicolumn{2}{c}{Zero-Shot BUS-UCLM (3-Class)} \\\\",
        "\\cmidrule(lr){2-7} \\cmidrule(lr){8-9}",
        "Method & Macro-AUC $\\uparrow$ & Acc $\\uparrow$ & Macro-F1 $\\uparrow$ & Macro-Sens $\\uparrow$ & Macro-Spec $\\uparrow$ & ECE $\\downarrow$ & Ext. AUC $\\uparrow$ & Ext. Acc $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for idx, a in enumerate(ORDERED_ARCHS):
        if idx == 9:
            lines.append("\\midrule")
        cells = [f"\\textbf{{{b3[a]['display']}}}" if a == "pg_tza_net" else b3[a]["display"]]
        for mk in ["auc", "acc", "f1", "sensitivity", "specificity", "ece"]:
            bi, si = ranks_t3[mk]
            cells.append(fmt_ms(b3[a]["cv"][mk], bold=(idx == bi), underline=(idx == si)))
        em = b3[a]["external_bus_uclm_3cls"]["ensemble_metrics"]
        cells.append(fmt_val(em["auc"], bold=(idx == b3_ext_auc_r[0]), underline=(idx == b3_ext_auc_r[1])))
        cells.append(fmt_val(em["acc"], bold=(idx == b3_ext_acc_r[0]), underline=(idx == b3_ext_acc_r[1])))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    tex_blocks.append("\n".join(lines))

    # =========================================================================
    # Table 4: Zero-Shot Cross-Center Generalization Across 3 Unseen International Cohorts
    # =========================================================================
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Zero-shot cross-center generalization performance (\\%) of models trained exclusively on \\textbf{BUS-BRA} (Brazil) and evaluated directly without fine-tuning on three independent international clinical cohorts: \\textbf{BrEaST} (Poland, $N=252$), \\textbf{BUS-UCLM} (Spain, Siemens ACUSON S2000, $N=264$), and \\textbf{BUSI} (Egypt, $N=647$).}",
        "\\label{tab:cross_center}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l ccc ccc ccc c}",
        "\\toprule",
        " & \\multicolumn{3}{c}{BrEaST Cohort (Poland)} & \\multicolumn{3}{c}{BUS-UCLM Cohort (Spain)} & \\multicolumn{3}{c}{BUSI Cohort (Egypt)} & Mean Ext. \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
        "Method & AUC $\\uparrow$ & F1 $\\uparrow$ & $p$-val & AUC $\\uparrow$ & F1 $\\uparrow$ & $p$-val & AUC $\\uparrow$ & F1 $\\uparrow$ & $p$-val & AUC $\\uparrow$ \\\\",
        "\\midrule",
    ]
    br_auc_r = rank_flags([ext[a]["breast"]["ensemble"]["auc"] for a in ORDERED_ARCHS], True)
    br_f1_r = rank_flags([ext[a]["breast"]["ensemble"]["f1"] for a in ORDERED_ARCHS], True)
    uc_auc_r = rank_flags([ext[a]["bus_uclm"]["ensemble"]["auc"] for a in ORDERED_ARCHS], True)
    uc_f1_r = rank_flags([ext[a]["bus_uclm"]["ensemble"]["f1"] for a in ORDERED_ARCHS], True)
    bu_auc_r = rank_flags([ext[a]["busi"]["ensemble"]["auc"] for a in ORDERED_ARCHS], True)
    bu_f1_r = rank_flags([ext[a]["busi"]["ensemble"]["f1"] for a in ORDERED_ARCHS], True)
    mean_ext_vals = [
        (ext[a]["breast"]["ensemble"]["auc"] + ext[a]["bus_uclm"]["ensemble"]["auc"] + ext[a]["busi"]["ensemble"]["auc"]) / 3.0
        for a in ORDERED_ARCHS
    ]
    m_ext_r = rank_flags(mean_ext_vals, True)

    for idx, a in enumerate(ORDERED_ARCHS):
        if idx == 9:
            lines.append("\\midrule")
        cells = [f"\\textbf{{{bb[a]['display']}}}" if a == "pg_tza_net" else bb[a]["display"]]
        for ek, ra, rf in [("breast", br_auc_r, br_f1_r), ("bus_uclm", uc_auc_r, uc_f1_r), ("busi", bu_auc_r, bu_f1_r)]:
            e = ext[a][ek]["ensemble"]
            cells.append(fmt_val(e["auc"], bold=(idx == ra[0]), underline=(idx == ra[1])))
            cells.append(fmt_val(e["f1"], bold=(idx == rf[0]), underline=(idx == rf[1])))
            cells.append(fmt_p(ext[a][ek]["delong_p_vs_pg"]))
        cells.append(fmt_val(mean_ext_vals[idx], bold=(idx == m_ext_r[0]), underline=(idx == m_ext_r[1])))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    tex_blocks.append("\n".join(lines))

    # =========================================================================
    # Table 5: Per-Scanner Subgroup Diagnostic Performance Across 4 Hardware Platforms in BUS-BRA
    # =========================================================================
    sc_keys = [
        "GE Logiq 7 @10-14MHz",
        "GE Logiq 5 @10-12MHz",
        "Toshiba Aplio 300 @12-14 MHz",
        "U-Systems @10-14MHz",
    ]
    sc_ranks = {sk: rank_flags([sc_rep[a][sk]["auc"] for a in ORDERED_ARCHS], True) for sk in sc_keys}
    lines = [
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{Subgroup ROC-AUC (\\%) stratified across the four distinct clinical ultrasound scanner platforms within BUS-BRA, evaluating intra-cohort hardware invariance.}",
        "\\label{tab:scanner_subgroups}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & GE Logiq 7 & GE Logiq 5 & Toshiba Aplio & U-Systems \\\\",
        " & ($n=902$) & ($n=809$) & ($n=139$) & ($n=25$) \\\\",
        "\\midrule",
    ]
    for idx, a in enumerate(ORDERED_ARCHS):
        if idx == 9:
            lines.append("\\midrule")
        cells = [f"\\textbf{{{bb[a]['display']}}}" if a == "pg_tza_net" else bb[a]["display"]]
        for sk in sc_keys:
            bi, si = sc_ranks[sk]
            cells.append(fmt_val(sc_rep[a][sk]["auc"], bold=(idx == bi), underline=(idx == si)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex_blocks.append("\n".join(lines))

    # =========================================================================
    # Table 6: Systematic Component & Anatomical Zone Ablation Study
    # =========================================================================
    ab_in_auc_r = rank_flags([x["cv"]["auc"]["mean"] for x in abls], True)
    ab_in_f1_r = rank_flags([x["cv"]["f1"]["mean"] for x in abls], True)
    ab_ece_r = rank_flags([x["cv"]["ece"]["mean"] for x in abls], False)
    ab_dice_vals = [x["cv"]["dice"]["mean"] if "dice" in x["cv"] else -1.0 for x in abls]
    ab_dice_r = rank_flags(ab_dice_vals, True)
    ab_br_r = rank_flags([x["ext_breast_ens"]["auc"] for x in abls], True)
    ab_uc_r = rank_flags([x["ext_uclm_ens"]["auc"] for x in abls], True)

    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Progressive ablation study of architectural modules, anatomical zones ($W_{\\mathrm{in}}, W_{\\mathrm{peri}}, W_{\\mathrm{post}}$), and Dirichlet evidential calibration on \\textbf{BUS-BRA} (5-fold CV) and external zero-shot cohorts (\\textbf{BrEaST} and \\textbf{BUS-UCLM}).}",
        "\\label{tab:ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l cccc cc c}",
        "\\toprule",
        "Configuration & BUS-BRA AUC $\\uparrow$ & BUS-BRA F1 $\\uparrow$ & ECE (\\%) $\\downarrow$ & Seg. Dice $\\uparrow$ & BrEaST AUC $\\uparrow$ & BUS-UCLM AUC $\\uparrow$ & DeLong $p$ \\\\",
        "\\midrule",
    ]
    for idx, row in enumerate(abls):
        if idx == len(abls) - 1:
            lines.append("\\midrule")
        lbl = f"\\textbf{{{row['label']}}}" if idx == len(abls) - 1 else row["label"]
        dice_s = (
            fmt_ms(row["cv"]["dice"], bold=(idx == ab_dice_r[0]), underline=(idx == ab_dice_r[1]))
            if "dice" in row["cv"]
            else "---"
        )
        cells = [
            lbl,
            fmt_ms(row["cv"]["auc"], bold=(idx == ab_in_auc_r[0]), underline=(idx == ab_in_auc_r[1])),
            fmt_ms(row["cv"]["f1"], bold=(idx == ab_in_f1_r[0]), underline=(idx == ab_in_f1_r[1])),
            fmt_ms(row["cv"]["ece"], bold=(idx == ab_ece_r[0]), underline=(idx == ab_ece_r[1])),
            dice_s,
            fmt_val(row["ext_breast_ens"]["auc"], bold=(idx == ab_br_r[0]), underline=(idx == ab_br_r[1])),
            fmt_val(row["ext_uclm_ens"]["auc"], bold=(idx == ab_uc_r[0]), underline=(idx == ab_uc_r[1])),
            fmt_p(row["delong_p_vs_full"]),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    tex_blocks.append("\n".join(lines))

    os.makedirs(MAN_DIR, exist_ok=True)
    for i, blk in enumerate(tex_blocks, start=2):
        with open(os.path.join(MAN_DIR, f"table_{i}.tex"), "w", encoding="utf-8") as f:
            f.write(blk + "\n")
    with open(os.path.join(MAN_DIR, "tables_all.tex"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(tex_blocks) + "\n")
    print("Generated table_2.tex .. table_6.tex and tables_all.tex!")


if __name__ == "__main__":
    main()

