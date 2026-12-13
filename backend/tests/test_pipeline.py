import numpy as np
import pandas as pd
import pytest

from app.adaptation.retraining import execute_adaptive_update
from app.drift.detectors import evaluate_stream_drift
from app.explainability.shap_explainer import compute_global_shap_summary, compute_local_shap_explanation
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle, score_single_transaction
from app.ml.preprocessing import chronological_split_and_preprocess, validate_dataset_dataframe
from app.ml.train import train_fraud_model
from app.utils.metrics import compute_classification_metrics


def _make_synthetic_creditcard_df(n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    times = np.sort(rng.uniform(0, 172800, size=n))
    amounts = np.round(np.exp(rng.normal(3.1, 1.2, size=n)), 2)
    labels = np.zeros(n, dtype=int)
    # Place fraud evenly across chronological splits so train/val/test all have both classes
    fraud_idx = np.linspace(10, n - 5, 36, dtype=int)
    labels[fraud_idx] = 1

    data = {"Time": times}
    for i in range(1, 29):
        col = rng.normal(0, 1.0, size=n)
        if i in {4, 11, 14}:
            col = col + labels * 3.0
        data[f"V{i}"] = col
    data["Amount"] = amounts + labels * 120.0
    data["Class"] = labels
    return pd.DataFrame(data)


def test_dataset_validation_and_chronological_split():
    df = _make_synthetic_creditcard_df(300)
    # Shuffle intentionally to verify chronological sort restores ordering
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    meta = validate_dataset_dataframe(shuffled)
    assert meta["has_customer_id"] is False

    tr, va, te, _, summary = chronological_split_and_preprocess(shuffled, 0.70, 0.15, 0.15)
    assert summary["chronological_sorted"] is True
    assert tr["Time"].max() <= va["Time"].min()
    assert va["Time"].max() <= te["Time"].min()
    assert len(tr) + len(va) + len(te) == len(shuffled)


def test_causal_temporal_features_no_future_leakage():
    df = _make_synthetic_creditcard_df(200)
    feat_full, cols = generate_temporal_contextual_features(df, window_sizes=[5, 20], time_windows_seconds=[300, 1800])
    assert len(cols) >= 12

    # Alter future rows (second half) dramatically and ensure first 80 rows' causal features stay identical
    df_perturbed = df.copy()
    df_perturbed.iloc[120:, df_perturbed.columns.get_loc("Amount")] *= 50.0
    feat_pert, _ = generate_temporal_contextual_features(df_perturbed, window_sizes=[5, 20], time_windows_seconds=[300, 1800])

    for col in cols:
        if col == "tc_rel_time_norm":
            continue  # normalized over Time span
        np.testing.assert_allclose(
            feat_full[col].iloc[:80].to_numpy(),
            feat_pert[col].iloc[:80].to_numpy(),
            rtol=1e-5,
            atol=1e-6,
            err_msg=f"Future leakage detected in feature {col}",
        )


def test_training_prediction_drift_adaptation_and_shap():
    df = _make_synthetic_creditcard_df(360)
    tr, va, te, _, _ = chronological_split_and_preprocess(df)
    combined = pd.concat([tr, va, te], ignore_index=True)
    featured, _ = generate_temporal_contextual_features(combined)

    tr_f = featured[featured["split_partition"] == "train"]
    va_f = featured[featured["split_partition"] == "val"]
    te_f = featured[featured["split_partition"] == "test"]

    for algo in ["logistic_regression", "random_forest", "xgboost"]:
        out = train_fraud_model(
            tr_f, va_f, te_f,
            algorithm=algo,
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            version_tag=f"pytest_{algo}",
        )
        assert 0.0 <= out["test_metrics"]["pr_auc"] <= 1.0
        assert out["training_time_sec"] >= 0.0

    # Score & SHAP on XGBoost bundle
    bundle = load_model_bundle(out["artifact_path"])
    sample_row = te_f.iloc[0].to_dict()
    scored = score_single_transaction(bundle, sample_row, "XGB", "pytest_xgboost", "TX-TEST-1")
    assert 0.0 <= scored["fraud_probability"] <= 1.0
    assert scored["risk_level"] in {"Low", "Medium", "High", "Critical"}

    local_shap = compute_local_shap_explanation(bundle, sample_row, scored["fraud_probability"], scored["predicted_class"])
    assert len(local_shap["top_contributions"]) > 0
    assert "SHAP" in local_shap["explanation_summary"]

    global_shap = compute_global_shap_summary(bundle, te_f, max_samples=30)
    assert len(global_shap["global_importance"]) > 0

    # Drift detection (ADWIN, DDM, EDDM)
    for det in ["ADWIN", "DDM", "EDDM"]:
        d_res = evaluate_stream_drift(
            reference_df=tr_f,
            stream_df=te_f,
            ref_probs=np.full(len(tr_f), 0.1),
            stream_probs=out["test_probabilities"],
            detector_name=det,
            window_size=25,
            labels_available=True,
        )
        assert d_res["detector_name"] == det
        assert d_res["total_windows"] >= 1

    # Adaptive update (pending when labels unavailable, accepted/evaluated when available)
    pending = execute_adaptive_update(bundle, va_f, te_f, "sliding_window", "v_pend", labels_available=False)
    assert pending["acceptance_status"] == "pending_labels"

    adapt = execute_adaptive_update(
        bundle, pd.concat([tr_f, va_f]), te_f, "sliding_window", "v_adapt_ok", min_labelled_samples=20, labels_available=True
    )
    assert adapt["acceptance_status"] in {"accepted", "rejected"}


def test_metrics_calculation():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.9, 0.7, 0.6, 0.3])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert pytest.approx(m["precision"], 0.01) == 2 / 3
    assert pytest.approx(m["recall"], 0.01) == 2 / 3
