import io
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _sample_csv_bytes(n: int = 240, include_pci: bool = False) -> bytes:
    rng = np.random.default_rng(99)
    times = np.sort(rng.uniform(0, 86400, size=n)).round(1)
    amounts = np.round(np.exp(rng.normal(3.0, 1.1, size=n)), 2)
    labels = np.zeros(n, dtype=int)
    labels[np.linspace(8, n - 5, 24, dtype=int)] = 1

    data = {"Time": times}
    for i in range(1, 29):
        data[f"V{i}"] = np.round(rng.normal(0, 1.0, size=n) + labels * (2.5 if i in {4, 14} else 0.0), 5)
    data["Amount"] = amounts
    data["Class"] = labels
    if include_pci:
        data["card_number"] = ["4111111111111111"] * n

    buf = io.StringIO()
    pd.DataFrame(data).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_end_to_end_api_workflow():
    # 1. Health check
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["database_status"] == "connected"

    # 2. Reject PCI columns
    r_pci = client.post(
        "/api/datasets/upload",
        files={"file": ("bad.csv", _sample_csv_bytes(include_pci=True), "text/csv")},
        data={"name": "Bad PCI"},
    )
    assert r_pci.status_code == 400

    # 3. Upload valid dataset
    r_up = client.post(
        "/api/datasets/upload",
        files={"file": ("sample_cc.csv", _sample_csv_bytes(), "text/csv")},
        data={"name": "Pytest Credit Card Sample", "activate": "true"},
    )
    assert r_up.status_code == 201
    ds_id = r_up.json()["id"]

    # 4. Preprocessing
    r_prep = client.post("/api/preprocessing/run", json={"dataset_id": ds_id})
    assert r_prep.status_code == 200
    assert r_prep.json()["summary"]["chronological_sorted"] is True

    # 5. Feature engineering
    r_fe = client.post(
        "/api/features/generate",
        json={"dataset_id": ds_id, "window_sizes": [5, 20], "time_windows_seconds": [300, 1800], "run_comparison_benchmark": False},
    )
    assert r_fe.status_code == 200
    assert r_fe.json()["engineered_count"] > 0

    # 6. Train model
    r_tr = client.post(
        "/api/models/train",
        json={
            "dataset_id": ds_id,
            "model_name": "Pytest LR",
            "algorithm": "logistic_regression",
            "feature_mode": "temporal_contextual",
            "imbalance_strategy": "class_weighted",
            "activate": True,
        },
    )
    assert r_tr.status_code == 200
    mv_id = r_tr.json()["model_version_id"]

    # 7. Dashboard overview uses actual DB data
    r_dash = client.get("/api/dashboard/overview")
    assert r_dash.status_code == 200
    assert r_dash.json()["total_transactions"] == 240

    # 8. Transaction investigation & SHAP
    r_txs = client.get("/api/transactions")
    assert r_txs.status_code == 200
    tx_id = r_txs.json()["items"][0]["id"]

    r_shap = client.post("/api/explainability/shap", json={"transaction_id": tx_id, "model_version_id": mv_id})
    assert r_shap.status_code == 200
    assert "explanation_summary" in r_shap.json()

    r_inv = client.patch(
        f"/api/transactions/{tx_id}/investigation",
        json={"status": "Under Investigation", "notes": "Checked SHAP", "confirm_ground_truth": False},
    )
    assert r_inv.status_code == 200

    # 9. Drift & Adaptation
    r_drift = client.post(
        "/api/drift/start",
        json={"dataset_id": ds_id, "detector_name": "ADWIN", "window_size": 50, "simulate_concept_drift": True},
    )
    assert r_drift.status_code == 200

    r_adapt = client.post(
        "/api/adaptation/trigger",
        json={"dataset_id": ds_id, "strategy": "sliding_window", "min_labelled_samples": 30},
    )
    assert r_adapt.status_code == 200

    # 10. Experiment & Report generation
    r_exp = client.post(
        "/api/experiments/run",
        json={
            "dataset_id": ds_id,
            "name": "API Exp B",
            "experiment_code": "Exp-B",
            "algorithm": "logistic_regression",
            "feature_mode": "temporal_contextual",
            "imbalance_strategy": "class_weighted",
        },
    )
    assert r_exp.status_code == 200

    r_rep = client.post("/api/reports/generate", json={"report_type": "research_pdf"})
    assert r_rep.status_code == 200
    rep_id = r_rep.json()["id"]
    r_dl = client.get(f"/api/reports/{rep_id}/download")
    assert r_dl.status_code == 200
    assert r_dl.headers["content-type"] == "application/pdf"
