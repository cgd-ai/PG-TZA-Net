"""
Comprehensive Medical Image Recognition & Segmentation Evaluation Suite:
1. Classification metrics: Accuracy, Balanced Accuracy, AUC-ROC, PR-AUC, F1,
   Sensitivity (Recall), Specificity, Precision, MCC
2. Reliability & Calibration: Expected Calibration Error (ECE), Brier Score,
   Selective Prediction Risk-Coverage / Accuracy-Retention under Uncertainty Deferral
3. Clinical Decision Curve Analysis (DCA): Net Benefit across threshold probabilities
4. Statistical Hypothesis Testing: Exact DeLong's Test for correlated ROC AUCs (Sun & Xu 2014),
   Paired Wilcoxon Signed-Rank Test, Stratified Bootstrap 95% Confidence Intervals
5. Lesion Segmentation Auxiliary Metrics: Dice Similarity Coefficient (DSC), IoU, HD95
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy import stats
from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (Guo et al., ICML 2017)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        prop = in_bin.mean()
        if prop > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += np.abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Multi-class / binary normalized Brier score."""
    onehot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)) / num_classes)


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    uncertainties: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    probs: (N, C), labels: (N,)
    Supports binary (C=2: 0=Benign, 1=Malignant) and multi-class (C=3: 0=Normal, 1=Benign, 2=Malignant).
    """
    num_classes = probs.shape[1]
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    mcc = float(matthews_corrcoef(labels, preds))
    ece = compute_ece(probs, labels, n_bins=10)
    brier = compute_brier_score(probs, labels, num_classes=num_classes)

    if num_classes == 2:
        pos_probs = probs[:, 1]
        auc = float(roc_auc_score(labels, pos_probs)) if len(np.unique(labels)) > 1 else 0.0
        pr_auc = float(average_precision_score(labels, pos_probs)) if len(np.unique(labels)) > 1 else 0.0
        f1 = float(f1_score(labels, preds, zero_division=0))
        sens = float(recall_score(labels, preds, zero_division=0))
        prec = float(precision_score(labels, preds, zero_division=0))
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp + 1e-8))
    else:
        try:
            auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
        except ValueError:
            auc = 0.0
        onehot = np.eye(num_classes)[labels]
        pr_auc = float(average_precision_score(onehot, probs, average="macro"))
        f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        sens = float(recall_score(labels, preds, average="macro", zero_division=0))
        prec = float(precision_score(labels, preds, average="macro", zero_division=0))
        cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
        specs = []
        for c in range(num_classes):
            tp_c = cm[c, c]
            fp_c = cm[:, c].sum() - tp_c
            fn_c = cm[c, :].sum() - tp_c
            tn_c = cm.sum() - tp_c - fp_c - fn_c
            specs.append(tn_c / (tn_c + fp_c + 1e-8))
        spec = float(np.mean(specs))

    res = {
        "acc": acc,
        "bal_acc": bal_acc,
        "auc": auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "mcc": mcc,
        "ece": ece,
        "brier": brier,
    }

    if uncertainties is not None:
        # Selective deferral: retain 80% lowest-uncertainty samples (defer top 20% uncertain to clinician)
        order = np.argsort(uncertainties)
        keep_80 = order[: max(1, int(0.80 * len(labels)))]
        keep_90 = order[: max(1, int(0.90 * len(labels)))]
        res["acc_retain90"] = float(accuracy_score(labels[keep_90], preds[keep_90]))
        res["acc_retain80"] = float(accuracy_score(labels[keep_80], preds[keep_80]))
        # Area Under Risk-Coverage Curve (AURC, lower is better)
        coverages = np.linspace(0.5, 1.0, 21)
        risks = []
        for cov in coverages:
            k = max(1, int(cov * len(labels)))
            sub_idx = order[:k]
            risks.append(1.0 - accuracy_score(labels[sub_idx], preds[sub_idx]))
        trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        res["aurc"] = float(trapz_fn(risks, coverages) / (1.0 - 0.5))

    return res


def compute_segmentation_metrics_batch(
    pred_probs: np.ndarray, gt_masks: np.ndarray, threshold: float = 0.5, compute_hd95: bool = False
) -> Dict[str, float]:
    """
    pred_probs: (N, H, W) in [0, 1], gt_masks: (N, H, W) in {0, 1}.
    Evaluated over lesion-positive samples (where gt_masks.sum() > 0) for Dice/IoU.
    """
    g_bin_all = gt_masks > 0.5
    pos_mask = g_bin_all.reshape(len(gt_masks), -1).sum(axis=1) > 0
    if not pos_mask.any():
        return {"dice": 0.0, "iou": 0.0}

    g_pos = g_bin_all[pos_mask]
    p_pos = pred_probs[pos_mask] >= threshold

    inter = np.logical_and(p_pos, g_pos).reshape(len(g_pos), -1).sum(axis=1)
    union = np.logical_or(p_pos, g_pos).reshape(len(g_pos), -1).sum(axis=1)
    denom = p_pos.reshape(len(p_pos), -1).sum(axis=1) + g_pos.reshape(len(g_pos), -1).sum(axis=1)

    dices = (2.0 * inter + 1e-6) / (denom + 1e-6)
    ious = (inter + 1e-6) / (union + 1e-6)
    res = {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
    }
    if compute_hd95:
        hd95s = []
        for p_bin, g_bin in zip(p_pos, g_pos):
            if p_bin.sum() == 0:
                hd95s.append(float(np.hypot(*g_bin.shape) * 0.5))
            else:
                p_border = np.logical_xor(p_bin, binary_erosion(p_bin))
                g_border = np.logical_xor(g_bin, binary_erosion(g_bin))
                if not p_border.any():
                    p_border = p_bin
                if not g_border.any():
                    g_border = g_bin
                dt_g = distance_transform_edt(~g_border)
                dt_p = distance_transform_edt(~p_border)
                dists = np.concatenate([dt_g[p_border], dt_p[g_border]])
                hd95s.append(float(np.percentile(dists, 95)))
        res["hd95"] = float(np.mean(hd95s))
    return res


# ==============================================================================
# Exact Fast DeLong's Test for Correlated ROC Curves (Sun & Xu, IEEE SPL 2014)
# ==============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        a = i
        while a < n and z[a] == z[i]:
            a += 1
        t[i:a] = 0.5 * (i + a - 1) + 1.0
        i = a
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_variance_pair(y_true: np.ndarray, y_pred_1: np.ndarray, y_pred_2: np.ndarray) -> Tuple[float, float]:
    """Returns (auc_1 - auc_2, var(auc_1 - auc_2)) on a single cohort via exact fast DeLong."""
    y_true = np.asarray(y_true, dtype=int)
    order = np.argsort(-y_true)
    m = int((y_true == 1).sum())
    preds = np.vstack([y_pred_1[order], y_pred_2[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(max(0.0, cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]))
    return diff, var


def delong_roc_test(y_true: np.ndarray, y_pred_1: np.ndarray, y_pred_2: np.ndarray) -> float:
    """Two-sided p-value comparing two correlated binary ROC AUCs via DeLong's test."""
    diff, var = delong_roc_variance_pair(y_true, y_pred_1, y_pred_2)
    if var <= 1e-12:
        return 1.0
    z = diff / np.sqrt(var)
    return float(2.0 * stats.norm.sf(abs(z)))


def stratified_5fold_delong_test(
    y_true: np.ndarray, y_pred_1: np.ndarray, y_pred_2: np.ndarray, folds: np.ndarray
) -> float:
    """Exact stratified two-sided DeLong test across K patient-disjoint test folds."""
    unique_f = np.unique(folds)
    k = float(len(unique_f))
    diffs, vars_f = [], []
    for f in unique_f:
        mf = folds == f
        d_f, v_f = delong_roc_variance_pair(y_true[mf], y_pred_1[mf], y_pred_2[mf])
        diffs.append(d_f)
        vars_f.append(v_f)
    mean_diff = float(np.mean(diffs))
    var_mean = float(np.sum(vars_f)) / (k * k)
    if var_mean <= 1e-12:
        return 1.0
    z = mean_diff / np.sqrt(var_mean)
    return float(2.0 * stats.norm.sf(abs(z)))


def bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric_key: str = "auc",
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Stratified bootstrap 95% confidence interval."""
    rng = np.random.RandomState(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < len(np.unique(y_true)):
            continue
        m = compute_classification_metrics(probs[idx], y_true[idx])
        vals.append(m[metric_key])
    if not vals:
        return 0.0, 0.0
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def decision_curve_analysis(
    y_true: np.ndarray, pos_probs: np.ndarray, thresholds: Optional[np.ndarray] = None
) -> Dict[str, List[float]]:
    """Clinical Decision Curve Analysis (Vickers & Elkin, Med Decis Making 2006)."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.85, 81)
    n = float(len(y_true))
    prevalence = float((y_true == 1).mean())
    nb_model, nb_all, nb_none = [], [], []
    for pt in thresholds:
        preds = (pos_probs >= pt).astype(int)
        tp = float(((preds == 1) & (y_true == 1)).sum())
        fp = float(((preds == 1) & (y_true == 0)).sum())
        w = pt / (1.0 - pt)
        nb_m = (tp / n) - (fp / n) * w
        nb_a = prevalence - (1.0 - prevalence) * w
        nb_model.append(nb_m)
        nb_all.append(nb_a)
        nb_none.append(0.0)
    return {
        "thresholds": thresholds.tolist(),
        "nb_model": nb_model,
        "nb_treat_all": nb_all,
        "nb_treat_none": nb_none,
    }
