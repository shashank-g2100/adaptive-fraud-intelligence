from typing import Any, Dict, List
import numpy as np
import shap


def _build_explainer(bundle: Dict[str, Any]):
    estimator = bundle["estimator"]
    algorithm = bundle["algorithm"]
    bg = bundle.get("background_sample")

    if algorithm in {"xgboost", "lightgbm", "random_forest"}:
        return shap.TreeExplainer(estimator), "TreeExplainer"
    if algorithm == "logistic_regression":
        return shap.LinearExplainer(estimator, bg), "LinearExplainer"

    # Fallback for Isolation Forest or River incremental model
    def predict_fn(X: np.ndarray) -> np.ndarray:
        if algorithm == "isolation_forest":
            raw = -estimator.decision_function(X)
            return 1.0 / (1.0 + np.exp(-raw * 4.0))
        return estimator.predict_proba(X)[:, 1]

    bg_small = bg[:25] if bg is not None and len(bg) > 25 else bg
    return shap.KernelExplainer(predict_fn, bg_small), "KernelExplainer"


def _extract_positive_class_shap(shap_vals: Any, expected_val: Any) -> tuple[np.ndarray, float]:
    # Handle binary/multiclass list or 3D ndarray returned by TreeExplainer on RandomForest
    if isinstance(shap_vals, list):
        vals = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
    else:
        vals = np.asarray(shap_vals, dtype=float)
        if vals.ndim == 3:
            vals = vals[:, :, 1] if vals.shape[2] > 1 else vals[:, :, 0]

    if isinstance(expected_val, (list, np.ndarray)):
        ev_arr = np.asarray(expected_val, dtype=float).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(expected_val)

    return vals, base


def compute_local_shap_explanation(
    bundle: Dict[str, Any],
    transaction_dict: Dict[str, Any],
    fraud_probability: float,
    predicted_class: int,
) -> Dict[str, Any]:
    feature_cols: List[str] = bundle["feature_columns"]
    raw_vec = np.array([[float(transaction_dict.get(c, 0.0)) for c in feature_cols]], dtype=np.float64)
    X_scaled = bundle["scaler"].transform(raw_vec)

    explainer, explainer_name = _build_explainer(bundle)
    raw_shap = explainer.shap_values(X_scaled)
    vals, base_value = _extract_positive_class_shap(raw_shap, explainer.expected_value)
    row_shap = vals[0]

    contributions = []
    for idx, col in enumerate(feature_cols):
        contributions.append(
            {
                "feature": col,
                "feature_value": round(float(raw_vec[0, idx]), 4),
                "shap_value": round(float(row_shap[idx]), 6),
                "abs_shap": round(abs(float(row_shap[idx])), 6),
                "direction": "increases_fraud_risk" if float(row_shap[idx]) >= 0 else "decreases_fraud_risk",
            }
        )

    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
    top_positive = [c for c in contributions if c["shap_value"] > 0][:5]
    top_negative = [c for c in contributions if c["shap_value"] < 0][:5]

    # Dynamic human-readable summary grounded in real SHAP values
    top_names = [c["feature"] for c in (top_positive[:3] if predicted_class == 1 or fraud_probability >= 0.25 else contributions[:3])]
    readable_names = ", ".join(top_names) if top_names else "transaction features"
    risk_phrase = (
        "an elevated fraud probability"
        if fraud_probability >= 0.50
        else ("a moderate fraud probability" if fraud_probability >= 0.25 else "a low fraud probability")
    )
    summary = (
        f"The model assigned this transaction {risk_phrase} ({fraud_probability * 100:.2f}%) "
        f"primarily driven by {readable_names}. "
        f"Note: SHAP quantifies each feature's mathematical contribution to the model's output score and does not independently prove fraudulent intent."
    )

    return {
        "explainer_type": explainer_name,
        "base_value": round(base_value, 6),
        "fraud_probability": round(float(fraud_probability), 6),
        "predicted_class": int(predicted_class),
        "top_contributions": contributions[:12],
        "positive_contributions": top_positive,
        "negative_contributions": top_negative,
        "explanation_summary": summary,
    }


def compute_global_shap_summary(
    bundle: Dict[str, Any],
    sample_df,
    max_samples: int = 120,
) -> Dict[str, Any]:
    feature_cols: List[str] = bundle["feature_columns"]
    sub = sample_df.iloc[:max_samples]
    raw_mat = np.column_stack(
        [sub[c].fillna(0.0).to_numpy(dtype=np.float64) if c in sub.columns else np.zeros(len(sub)) for c in feature_cols]
    )
    X_scaled = bundle["scaler"].transform(raw_mat)

    explainer, explainer_name = _build_explainer(bundle)
    raw_shap = explainer.shap_values(X_scaled)
    vals, base_value = _extract_positive_class_shap(raw_shap, explainer.expected_value)

    mean_abs = np.mean(np.abs(vals), axis=0)
    ranking = sorted(
        [
            {"feature": col, "mean_abs_shap": round(float(mean_abs[i]), 6)}
            for i, col in enumerate(feature_cols)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    top_features = [r["feature"] for r in ranking[:10]]
    beeswarm_points: List[Dict[str, Any]] = []
    for feat in top_features:
        f_idx = feature_cols.index(feat)
        col_raw = raw_mat[:, f_idx]
        c_min, c_max = float(np.min(col_raw)), float(np.max(col_raw))
        span = max(1e-9, c_max - c_min)
        for row_i in range(min(40, len(sub))):
            beeswarm_points.append(
                {
                    "feature": feat,
                    "shap_value": round(float(vals[row_i, f_idx]), 5),
                    "normalized_value": round((float(col_raw[row_i]) - c_min) / span, 3),
                }
            )

    return {
        "explainer_type": explainer_name,
        "samples_evaluated": int(len(sub)),
        "base_value": round(base_value, 6),
        "global_importance": ranking[:18],
        "beeswarm_points": beeswarm_points,
    }
