import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from app.core.config import settings
from app.ml.imbalance import apply_imbalance_strategy
from app.utils.metrics import compute_classification_metrics


def select_feature_columns(df: pd.DataFrame, feature_mode: str) -> List[str]:
    pca_cols = sorted(
        [c for c in df.columns if c.startswith("V") and c[1:].isdigit()],
        key=lambda x: int(x[1:]),
    )
    base_cols = [c for c in ["Time", "Amount"] if c in df.columns] + pca_cols
    if feature_mode == "original":
        return base_cols
    tc_cols = sorted([c for c in df.columns if c.startswith("tc_")])
    return base_cols + tc_cols


def build_estimator(
    algorithm: str,
    imbalance_strategy: str,
    y_train_res: np.ndarray,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Any:
    hp = hyperparameters or {}
    pos = max(1, int((y_train_res == 1).sum()))
    neg = max(1, int((y_train_res == 0).sum()))
    scale_pos = float(neg / pos) if imbalance_strategy == "class_weighted" else 1.0
    class_weight = "balanced" if imbalance_strategy == "class_weighted" else None

    if algorithm == "logistic_regression":
        return LogisticRegression(
            C=float(hp.get("C", 1.0)),
            max_iter=int(hp.get("max_iter", 1000)),
            class_weight=class_weight,
            solver="lbfgs",
            random_state=42,
        )

    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(hp.get("n_estimators", 120)),
            max_depth=hp.get("max_depth", 10),
            min_samples_leaf=int(hp.get("min_samples_leaf", 2)),
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
        )

    if algorithm == "xgboost":
        return XGBClassifier(
            n_estimators=int(hp.get("n_estimators", 150)),
            max_depth=int(hp.get("max_depth", 5)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            subsample=float(hp.get("subsample", 0.85)),
            colsample_bytree=float(hp.get("colsample_bytree", 0.85)),
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        )

    if algorithm == "lightgbm":
        if not HAS_LIGHTGBM:
            raise ValueError("LightGBM is not installed in the runtime environment.")
        return LGBMClassifier(
            n_estimators=int(hp.get("n_estimators", 150)),
            max_depth=int(hp.get("max_depth", 6)),
            learning_rate=float(hp.get("learning_rate", 0.08)),
            scale_pos_weight=scale_pos,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    if algorithm == "isolation_forest":
        contamination = float(hp.get("contamination", min(0.15, max(0.002, pos / max(1, pos + neg)))))
        return IsolationForest(
            n_estimators=int(hp.get("n_estimators", 120)),
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unsupported algorithm: {algorithm}")


def predict_fraud_probabilities(estimator: Any, algorithm: str, X_scaled: np.ndarray) -> np.ndarray:
    if algorithm == "isolation_forest":
        # decision_function: higher = more normal, negative = anomaly
        raw_scores = -estimator.decision_function(X_scaled)
        # Sigmoid calibration into [0, 1]
        probs = 1.0 / (1.0 + np.exp(-raw_scores * 4.0))
        return np.clip(probs, 0.0, 1.0)
    if hasattr(estimator, "predict_proba"):
        return np.clip(estimator.predict_proba(X_scaled)[:, 1], 0.0, 1.0)
    raw = estimator.decision_function(X_scaled)
    return np.clip(1.0 / (1.0 + np.exp(-raw)), 0.0, 1.0)


def train_fraud_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    algorithm: str,
    feature_mode: str,
    imbalance_strategy: str,
    hyperparameters: Optional[Dict[str, Any]] = None,
    classification_threshold: float = 0.50,
    version_tag: str = "v1.0.0",
) -> Dict[str, Any]:
    feature_cols = select_feature_columns(train_df, feature_mode)
    if not feature_cols:
        raise ValueError("No valid feature columns found in dataset.")

    X_train_raw = train_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_train = train_df["Class"].astype(int).to_numpy()
    X_val_raw = val_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_val = val_df["Class"].astype(int).to_numpy()
    X_test_raw = test_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_test = test_df["Class"].astype(int).to_numpy()

    # Fit scaler strictly on training split
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Resample strictly on training split
    if algorithm == "isolation_forest":
        X_train_fit, y_train_fit = X_train_scaled, y_train
        imbalance_meta = {"strategy": "unsupervised_anomaly", "original_train_pos": int((y_train == 1).sum())}
    else:
        X_train_fit, y_train_fit, imbalance_meta = apply_imbalance_strategy(
            X_train_scaled, y_train, strategy=imbalance_strategy
        )

    estimator = build_estimator(algorithm, imbalance_strategy, y_train_fit, hyperparameters)

    t0 = time.perf_counter()
    if algorithm == "isolation_forest":
        estimator.fit(X_train_fit)
    else:
        estimator.fit(X_train_fit, y_train_fit)
    training_time_sec = round(time.perf_counter() - t0, 4)

    # Validation & Chronological Test Evaluation
    val_probs = predict_fraud_probabilities(estimator, algorithm, X_val_scaled)
    val_metrics = compute_classification_metrics(y_val, val_probs, threshold=classification_threshold)

    t_inf0 = time.perf_counter()
    test_probs = predict_fraud_probabilities(estimator, algorithm, X_test_scaled)
    total_inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    avg_latency_ms = round(total_inf_ms / max(1, len(X_test_scaled)), 4)

    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=classification_threshold)

    # Persist model bundle + background sample for SHAP
    bg_size = min(100, len(X_train_scaled))
    background_sample = X_train_scaled[:bg_size]

    bundle = {
        "estimator": estimator,
        "scaler": scaler,
        "algorithm": algorithm,
        "feature_mode": feature_mode,
        "imbalance_strategy": imbalance_strategy,
        "feature_columns": feature_cols,
        "classification_threshold": classification_threshold,
        "version_tag": version_tag,
        "background_sample": background_sample,
    }

    artifact_path = settings.MODELS_VERSIONS_DIR / f"model_{version_tag}.joblib"
    joblib.dump(bundle, artifact_path)
    artifact_blob = artifact_path.read_bytes()

    return {
        "artifact_path": str(artifact_path),
        "artifact_blob": artifact_blob,
        "feature_columns": feature_cols,
        "imbalance_meta": imbalance_meta,
        "training_time_sec": training_time_sec,
        "avg_inference_latency_ms": avg_latency_ms,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_probabilities": test_probs,
    }
