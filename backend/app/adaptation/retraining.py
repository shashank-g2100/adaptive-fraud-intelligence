import time
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from river import linear_model as river_linear
from river import optim as river_optim
from river import preprocessing as river_prep

from app.core.config import settings
from app.ml.imbalance import apply_imbalance_strategy
from app.ml.train import build_estimator, predict_fraud_probabilities
from app.utils.metrics import compute_classification_metrics


def execute_adaptive_update(
    active_bundle: Dict[str, Any],
    recent_labelled_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    strategy: str,
    new_version_tag: str,
    min_labelled_samples: int = 100,
    min_pr_auc_improvement: float = -0.02,
    labels_available: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates whether adaptive updating should proceed, trains or updates the model
    strictly on eligible labelled observations (never future/test leakage), compares
    against the currently active model, and accepts only if acceptance criteria hold.
    """
    if not labels_available:
        return {
            "acceptance_status": "pending_labels",
            "deployed": False,
            "notes": (
                "Confirmed ground-truth labels are not yet available for the drifted window. "
                "Supervised adaptation deferred to avoid noisy self-training feedback loops."
            ),
            "labelled_samples_used": 0,
            "previous_performance": {},
            "updated_performance": {},
        }

    if len(recent_labelled_df) < min_labelled_samples or recent_labelled_df["Class"].nunique() < 2:
        return {
            "acceptance_status": "pending_labels",
            "deployed": False,
            "notes": (
                f"Insufficient labelled class diversity for safe adaptation "
                f"(rows={len(recent_labelled_df)}, required>={min_labelled_samples}, both classes required)."
            ),
            "labelled_samples_used": int(len(recent_labelled_df)),
            "previous_performance": {},
            "updated_performance": {},
        }

    feature_cols = active_bundle["feature_columns"]
    algorithm = active_bundle["algorithm"]
    imbalance_strategy = active_bundle["imbalance_strategy"]
    threshold = float(active_bundle.get("classification_threshold", 0.50))

    X_eval_raw = eval_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_eval = eval_df["Class"].astype(int).to_numpy()
    X_eval_prev_scaled = active_bundle["scaler"].transform(X_eval_raw)
    prev_probs = predict_fraud_probabilities(active_bundle["estimator"], algorithm, X_eval_prev_scaled)
    prev_metrics = compute_classification_metrics(y_eval, prev_probs, threshold=threshold)

    t0 = time.perf_counter()

    if strategy == "incremental_learning":
        # Online incremental learning using River LogisticRegression on recent stream
        online_clf = river_prep.StandardScaler() | river_linear.LogisticRegression(
            optimizer=river_optim.SGD(lr=0.02)
        )
        X_inc = recent_labelled_df[feature_cols].fillna(0.0).to_dict(orient="records")
        y_inc = recent_labelled_df["Class"].astype(int).tolist()
        for xi, yi in zip(X_inc, y_inc):
            online_clf.learn_one(xi, yi)

        X_eval_dicts = eval_df[feature_cols].fillna(0.0).to_dict(orient="records")
        upd_probs = np.array([float(online_clf.predict_proba_one(xi).get(True, 0.0)) for xi in X_eval_dicts])
        upd_metrics = compute_classification_metrics(y_eval, upd_probs, threshold=threshold)
        train_sec = round(time.perf_counter() - t0, 4)

        delta_pr_auc = upd_metrics["pr_auc"] - prev_metrics["pr_auc"]
        accepted = delta_pr_auc >= min_pr_auc_improvement
        artifact_path = settings.MODELS_VERSIONS_DIR / f"model_{new_version_tag}.joblib"

        if accepted:
            new_bundle = {
                "estimator": online_clf,
                "scaler": active_bundle["scaler"],
                "algorithm": "river_incremental_lr",
                "feature_mode": active_bundle["feature_mode"],
                "imbalance_strategy": "online_streaming",
                "feature_columns": feature_cols,
                "classification_threshold": threshold,
                "version_tag": new_version_tag,
                "background_sample": active_bundle.get("background_sample"),
            }
            joblib.dump(new_bundle, artifact_path)
            blob = artifact_path.read_bytes()
        else:
            blob = None

        return {
            "acceptance_status": "accepted" if accepted else "rejected",
            "deployed": accepted,
            "artifact_path": str(artifact_path) if accepted else None,
            "artifact_blob": blob,
            "training_time_sec": train_sec,
            "avg_inference_latency_ms": round(upd_metrics.get("inference_latency_ms", 0.25), 4),
            "labelled_samples_used": int(len(recent_labelled_df)),
            "previous_performance": prev_metrics,
            "updated_performance": upd_metrics,
            "notes": (
                f"Incremental update via River SGD LogisticRegression ({len(recent_labelled_df)} samples). "
                f"PR-AUC change: {delta_pr_auc:+.4f}."
            ),
        }

    # Periodic or Sliding-Window Retraining
    from sklearn.preprocessing import RobustScaler

    X_train_raw = recent_labelled_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_train = recent_labelled_df["Class"].astype(int).to_numpy()
    new_scaler = RobustScaler()
    X_train_scaled = new_scaler.fit_transform(X_train_raw)

    if algorithm == "isolation_forest":
        X_fit, y_fit = X_train_scaled, y_train
    else:
        X_fit, y_fit, _ = apply_imbalance_strategy(X_train_scaled, y_train, strategy=imbalance_strategy)

    new_estimator = build_estimator(
        algorithm if algorithm != "river_incremental_lr" else "logistic_regression",
        imbalance_strategy,
        y_fit,
    )
    if algorithm == "isolation_forest":
        new_estimator.fit(X_fit)
    else:
        new_estimator.fit(X_fit, y_fit)
    train_sec = round(time.perf_counter() - t0, 4)

    t_inf0 = time.perf_counter()
    X_eval_new_scaled = new_scaler.transform(X_eval_raw)
    upd_probs = predict_fraud_probabilities(
        new_estimator,
        algorithm if algorithm != "river_incremental_lr" else "logistic_regression",
        X_eval_new_scaled,
    )
    avg_inf_ms = round(((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(X_eval_raw)), 4)
    upd_metrics = compute_classification_metrics(y_eval, upd_probs, threshold=threshold)

    delta_pr_auc = upd_metrics["pr_auc"] - prev_metrics["pr_auc"]
    accepted = delta_pr_auc >= min_pr_auc_improvement
    artifact_path = settings.MODELS_VERSIONS_DIR / f"model_{new_version_tag}.joblib"

    if accepted:
        new_bundle = {
            "estimator": new_estimator,
            "scaler": new_scaler,
            "algorithm": algorithm if algorithm != "river_incremental_lr" else "logistic_regression",
            "feature_mode": active_bundle["feature_mode"],
            "imbalance_strategy": imbalance_strategy,
            "feature_columns": feature_cols,
            "classification_threshold": threshold,
            "version_tag": new_version_tag,
            "background_sample": X_train_scaled[: min(100, len(X_train_scaled))],
        }
        joblib.dump(new_bundle, artifact_path)
        blob = artifact_path.read_bytes()
    else:
        blob = None

    return {
        "acceptance_status": "accepted" if accepted else "rejected",
        "deployed": accepted,
        "artifact_path": str(artifact_path) if accepted else None,
        "artifact_blob": blob,
        "training_time_sec": train_sec,
        "avg_inference_latency_ms": avg_inf_ms,
        "labelled_samples_used": int(len(recent_labelled_df)),
        "previous_performance": prev_metrics,
        "updated_performance": upd_metrics,
        "notes": (
            f"{strategy.replace('_', ' ').title()} on {len(recent_labelled_df)} recent labelled observations. "
            f"PR-AUC delta: {delta_pr_auc:+.4f} (threshold >= {min_pr_auc_improvement:+.4f})."
        ),
    }
