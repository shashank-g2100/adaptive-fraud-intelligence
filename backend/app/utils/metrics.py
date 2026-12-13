from typing import Any, Dict, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    max_curve_points: int = 80,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    fpr_val = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tpr_val = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    has_both_classes = len(np.unique(y_true)) > 1
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5

    pr_curve_pts: List[Dict[str, float]] = []
    roc_curve_pts: List[Dict[str, float]] = []

    if has_both_classes:
        prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
        step = max(1, len(prec_arr) // max_curve_points)
        for p, r in zip(prec_arr[::step], rec_arr[::step]):
            pr_curve_pts.append({"recall": round(float(r), 4), "precision": round(float(p), 4)})
        if pr_curve_pts[-1]["recall"] != round(float(rec_arr[-1]), 4):
            pr_curve_pts.append({"recall": round(float(rec_arr[-1]), 4), "precision": round(float(prec_arr[-1]), 4)})

        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        rstep = max(1, len(fpr_arr) // max_curve_points)
        for f_v, t_v in zip(fpr_arr[::rstep], tpr_arr[::rstep]):
            roc_curve_pts.append({"fpr": round(float(f_v), 4), "tpr": round(float(t_v), 4)})
        if roc_curve_pts[-1]["fpr"] != 1.0:
            roc_curve_pts.append({"fpr": 1.0, "tpr": 1.0})

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)) if has_both_classes else 0.0, 6),
        "fpr": round(fpr_val, 6),
        "tpr": round(tpr_val, 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "pr_curve": pr_curve_pts,
        "roc_curve": roc_curve_pts,
    }


def classify_risk_level(
    fraud_probability: float,
    low_max: float = 0.25,
    medium_max: float = 0.50,
    high_max: float = 0.75,
) -> str:
    if fraud_probability < low_max:
        return "Low"
    if fraud_probability < medium_max:
        return "Medium"
    if fraud_probability < high_max:
        return "High"
    return "Critical"
