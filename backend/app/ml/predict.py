import time
from datetime import datetime, timezone
from pathlib import Path
import io
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from app.ml.train import predict_fraud_probabilities
from app.utils.metrics import classify_risk_level


def load_model_bundle(artifact_path: str, artifact_blob: Optional[bytes] = None) -> Dict[str, Any]:
    path = Path(artifact_path)
    if path.exists():
        return joblib.load(path)
    if artifact_blob:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(artifact_blob)
        return joblib.load(io.BytesIO(artifact_blob))
    raise FileNotFoundError(f"Model artifact not found at {artifact_path} or in database blob storage.")


def score_single_transaction(
    bundle: Dict[str, Any],
    transaction_dict: Dict[str, Any],
    model_name: str,
    model_version_tag: str,
    transaction_identifier: str,
    low_max: float = 0.25,
    medium_max: float = 0.50,
    high_max: float = 0.75,
) -> Dict[str, Any]:
    feature_cols: List[str] = bundle["feature_columns"]
    row_vec = np.array([[float(transaction_dict.get(col, 0.0)) for col in feature_cols]], dtype=np.float64)

    t0 = time.perf_counter()
    X_scaled = bundle["scaler"].transform(row_vec)
    prob = float(predict_fraud_probabilities(bundle["estimator"], bundle["algorithm"], X_scaled)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    threshold = float(bundle.get("classification_threshold", 0.50))
    pred_class = int(prob >= threshold)
    risk = classify_risk_level(prob, low_max=low_max, medium_max=medium_max, high_max=high_max)

    return {
        "transaction_id": transaction_identifier,
        "fraud_probability": round(prob, 6),
        "predicted_class": pred_class,
        "classification_threshold": threshold,
        "risk_level": risk,
        "model_name": model_name,
        "model_version": model_version_tag,
        "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
        "prediction_latency_ms": latency_ms,
        "scaled_vector": X_scaled[0],
    }


def score_dataframe_batch(
    bundle: Dict[str, Any],
    df: pd.DataFrame,
    low_max: float = 0.25,
    medium_max: float = 0.50,
    high_max: float = 0.75,
) -> Dict[str, Any]:
    feature_cols: List[str] = bundle["feature_columns"]
    work = pd.DataFrame(index=df.index)
    for col in feature_cols:
        work[col] = df[col].astype(float) if col in df.columns else 0.0
    work = work.fillna(0.0)

    t0 = time.perf_counter()
    X_scaled = bundle["scaler"].transform(work.to_numpy(dtype=np.float64))
    probs = predict_fraud_probabilities(bundle["estimator"], bundle["algorithm"], X_scaled)
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = round(total_ms / max(1, len(work)), 4)

    threshold = float(bundle.get("classification_threshold", 0.50))
    preds = (probs >= threshold).astype(int)
    risks = [classify_risk_level(float(p), low_max=low_max, medium_max=medium_max, high_max=high_max) for p in probs]

    return {
        "probabilities": probs,
        "predicted_classes": preds,
        "risk_levels": risks,
        "avg_latency_ms": avg_ms,
        "threshold": threshold,
    }
