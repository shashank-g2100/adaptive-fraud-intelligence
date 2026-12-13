from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from river.drift import ADWIN
from river.drift.binary import DDM, EDDM

from app.utils.metrics import compute_classification_metrics


def calculate_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) < 10 or len(cur) < 10:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(1, len(ref)), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), 1e-4, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def build_river_detector(detector_name: str):
    name = detector_name.upper()
    if name == "ADWIN":
        return ADWIN(delta=0.002)
    if name == "DDM":
        return DDM(warm_start=30, warning_threshold=2.0, drift_threshold=3.0)
    if name == "EDDM":
        return EDDM(warm_start=30, alpha=0.95, beta=0.90)
    raise ValueError(f"Unsupported drift detector: {detector_name}")


def evaluate_stream_drift(
    reference_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    ref_probs: np.ndarray,
    stream_probs: np.ndarray,
    detector_name: str = "ADWIN",
    window_size: int = 500,
    labels_available: bool = True,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Monitors three distinct drift dimensions:
    1. Data Drift (unsupervised): KS-test & PSI on Amount, tx arrival intervals, and prediction probability distribution.
    2. Concept Drift (supervised, updated ONLY when ground-truth labels are available): River ADWIN/DDM/EDDM on classification error stream.
    3. Performance Degradation: Rolling Precision, Recall, F1, PR-AUC across chronological windows.
    """
    detector = build_river_detector(detector_name)
    events: List[Dict[str, Any]] = []
    window_timeline: List[Dict[str, Any]] = []

    ref_amt = reference_df["Amount"].to_numpy(dtype=float)
    ref_td = reference_df["Time"].diff().fillna(0.0).to_numpy(dtype=float)

    n = len(stream_df)
    n_windows = max(1, int(np.ceil(n / window_size)))

    y_true_all = stream_df["Class"].astype(int).to_numpy() if ("Class" in stream_df.columns and labels_available) else None
    y_pred_all = (stream_probs >= threshold).astype(int)

    baseline_metrics = None
    if y_true_all is not None and len(reference_df) >= 20 and "Class" in reference_df.columns:
        baseline_metrics = compute_classification_metrics(
            reference_df["Class"].astype(int).to_numpy(),
            ref_probs,
            threshold=threshold,
        )

    for w_idx in range(n_windows):
        start = w_idx * window_size
        end = min(n, (w_idx + 1) * window_size)
        if end - start < 20:
            continue

        win_df = stream_df.iloc[start:end]
        win_probs = stream_probs[start:end]

        # 1. Unsupervised Data Drift checks (never mislabeled as confirmed concept drift)
        win_amt = win_df["Amount"].to_numpy(dtype=float)
        win_td = win_df["Time"].diff().fillna(0.0).to_numpy(dtype=float)

        ks_amt = ks_2samp(ref_amt, win_amt)
        psi_amt = calculate_psi(ref_amt, win_amt)
        psi_pred = calculate_psi(ref_probs, win_probs)
        ks_freq = ks_2samp(ref_td, win_td)

        data_drift_detected = (psi_amt > 0.25) or (ks_amt.pvalue < 0.001 and psi_amt > 0.15) or (psi_pred > 0.25)

        # 2. Supervised Concept Drift via River (only when labels are available)
        concept_drift_in_window = False
        warning_in_window = False
        win_metrics: Dict[str, Any] = {}

        if y_true_all is not None:
            win_y = y_true_all[start:end]
            win_p = y_pred_all[start:end]
            errors = (win_y != win_p).astype(int)

            for err_val in errors:
                detector.update(int(err_val))
                if getattr(detector, "drift_detected", False):
                    concept_drift_in_window = True
                elif getattr(detector, "warning_detected", False):
                    warning_in_window = True

            win_metrics = compute_classification_metrics(win_y, win_probs, threshold=threshold)

        # 3. Performance degradation comparison vs baseline
        perf_degraded = False
        if baseline_metrics and win_metrics:
            pr_drop = baseline_metrics["pr_auc"] - win_metrics["pr_auc"]
            rec_drop = baseline_metrics["recall"] - win_metrics["recall"]
            if pr_drop > 0.08 or rec_drop > 0.10:
                perf_degraded = True

        status = "Stable"
        if concept_drift_in_window:
            status = "Drift Detected"
        elif warning_in_window or data_drift_detected or perf_degraded:
            status = "Warning"

        window_timeline.append(
            {
                "window_index": w_idx + 1,
                "row_start": start,
                "row_end": end,
                "time_start": round(float(win_df["Time"].min()), 2),
                "time_end": round(float(win_df["Time"].max()), 2),
                "psi_amount": psi_amt,
                "psi_prediction": psi_pred,
                "ks_amount_p": round(float(ks_amt.pvalue), 6),
                "ks_frequency_p": round(float(ks_freq.pvalue), 6),
                "precision": win_metrics.get("precision"),
                "recall": win_metrics.get("recall"),
                "f1_score": win_metrics.get("f1_score"),
                "pr_auc": win_metrics.get("pr_auc"),
                "status": status,
                "concept_drift": concept_drift_in_window,
                "data_drift": data_drift_detected,
                "performance_degraded": perf_degraded,
            }
        )

        if concept_drift_in_window:
            events.append(
                {
                    "detector_name": detector_name,
                    "drift_category": "concept_drift",
                    "drift_status": "Drift Detected",
                    "severity": "high" if perf_degraded else "medium",
                    "detection_reason": (
                        f"{detector_name} error-rate detector triggered concept drift in chronological window {w_idx + 1} "
                        f"(PSI Amount={psi_amt}, PR-AUC={win_metrics.get('pr_auc', 'N/A')})."
                    ),
                    "affected_metric_or_feature": "classification_error_rate",
                    "window_index": w_idx + 1,
                    "metric_before": baseline_metrics or {},
                    "metric_after": win_metrics,
                    "requires_adaptation": True,
                    "labels_available": True,
                }
            )
        elif data_drift_detected:
            affected = "Amount" if psi_amt >= psi_pred else "prediction_distribution"
            events.append(
                {
                    "detector_name": "KS_PSI",
                    "drift_category": "data_drift",
                    "drift_status": "Warning",
                    "severity": "medium",
                    "detection_reason": (
                        f"Feature/score distribution shift detected in window {w_idx + 1} "
                        f"(PSI Amount={psi_amt}, PSI Score={psi_pred}). Classified as Data Drift pending label verification."
                    ),
                    "affected_metric_or_feature": affected,
                    "window_index": w_idx + 1,
                    "metric_before": {"psi_amount": 0.0, "psi_prediction": 0.0},
                    "metric_after": {"psi_amount": psi_amt, "psi_prediction": psi_pred},
                    "requires_adaptation": False,
                    "labels_available": labels_available,
                }
            )
        elif perf_degraded and not concept_drift_in_window:
            events.append(
                {
                    "detector_name": detector_name,
                    "drift_category": "performance_degradation",
                    "drift_status": "Warning",
                    "severity": "high",
                    "detection_reason": (
                        f"Window {w_idx + 1} PR-AUC dropped from {baseline_metrics['pr_auc']:.3f} "
                        f"to {win_metrics['pr_auc']:.3f} without binary error detector trigger."
                    ),
                    "affected_metric_or_feature": "pr_auc",
                    "window_index": w_idx + 1,
                    "metric_before": baseline_metrics or {},
                    "metric_after": win_metrics,
                    "requires_adaptation": True,
                    "labels_available": True,
                }
            )

    overall_status = "Stable"
    if any(e["drift_category"] == "concept_drift" for e in events):
        overall_status = "Drift Detected"
    elif events:
        overall_status = "Warning"

    return {
        "overall_status": overall_status,
        "detector_name": detector_name,
        "labels_available": labels_available,
        "total_windows": len(window_timeline),
        "events_detected": len(events),
        "events": events,
        "timeline": window_timeline,
        "baseline_metrics": baseline_metrics or {},
    }
