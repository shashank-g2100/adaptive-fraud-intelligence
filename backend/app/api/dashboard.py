from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session, defer

from app.db.database import get_db
from app.db.models import DriftEvent, MLModel, ModelVersion, Prediction, Transaction
from app.services.dataset_service import get_active_dataset

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/overview")
def dashboard_overview(
    dataset_id: Optional[int] = None,
    time_start: Optional[float] = None,
    time_end: Optional[float] = None,
    db: Session = Depends(get_db),
):
    ds = get_active_dataset(db, dataset_id)
    active_mv = (
        db.query(ModelVersion)
        .options(defer(ModelVersion.artifact_blob))
        .filter(ModelVersion.is_active == True)  # noqa: E712
        .order_by(ModelVersion.id.desc())
        .first()
    )
    active_model = db.query(MLModel).filter(MLModel.id == active_mv.model_id).first() if active_mv else None

    if not ds:
        return {
            "has_dataset": False,
            "total_transactions": 0,
            "fraud_detected": 0,
            "legitimate_transactions": 0,
            "fraud_detection_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "pr_auc": 0.0,
            "false_positive_rate": 0.0,
            "drift_events_count": 0,
            "current_model_version": "None",
            "current_model_algorithm": "None",
            "risk_distribution": [],
            "amount_histogram": [],
            "recent_alerts": [],
        }

    # Compute KPIs from active dataset & active model predictions (or ground truth before first model)
    total_tx = ds.row_count
    fraud_tx = ds.fraud_count
    legit_tx = ds.legit_count

    if time_start is not None or time_end is not None:
        tq = db.query(Transaction).filter(Transaction.dataset_id == ds.id)
        if time_start is not None:
            tq = tq.filter(Transaction.time_seconds >= time_start)
        if time_end is not None:
            tq = tq.filter(Transaction.time_seconds <= time_end)
        total_tx = tq.count()
        fraud_tx = tq.filter(Transaction.actual_class == 1).count()
        legit_tx = max(0, total_tx - fraud_tx)

    metrics = active_mv.metrics if active_mv and active_mv.metrics else {}
    drift_count = db.query(DriftEvent).filter(DriftEvent.dataset_id == ds.id).count()

    # Risk distribution from predictions of active model
    risk_counts = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    recent_alerts = []

    if active_mv:
        rows = (
            db.query(Prediction.risk_level, func.count(Prediction.id))
            .join(Transaction, Transaction.id == Prediction.transaction_id)
            .filter(Transaction.dataset_id == ds.id, Prediction.model_version_id == active_mv.id)
            .group_by(Prediction.risk_level)
            .all()
        )
        for r_lvl, cnt in rows:
            if r_lvl in risk_counts:
                risk_counts[r_lvl] = int(cnt)

        alert_rows = (
            db.query(Prediction, Transaction)
            .join(Transaction, Transaction.id == Prediction.transaction_id)
            .filter(Transaction.dataset_id == ds.id, Prediction.model_version_id == active_mv.id)
            .order_by(Prediction.fraud_probability.desc())
            .limit(12)
            .all()
        )
        for pred, tx in alert_rows:
            recent_alerts.append(
                {
                    "transaction_id": tx.id,
                    "tx_external_id": tx.tx_external_id,
                    "time_seconds": tx.time_seconds,
                    "amount": tx.amount,
                    "fraud_probability": pred.fraud_probability,
                    "predicted_class": pred.predicted_class,
                    "actual_class": tx.actual_class,
                    "risk_level": pred.risk_level,
                    "model_version": active_mv.version_tag,
                }
            )
    else:
        # Before model training, list highest-amount/fraud indexed transactions for inspection
        tx_rows = (
            db.query(Transaction)
            .filter(Transaction.dataset_id == ds.id)
            .order_by(Transaction.actual_class.desc(), Transaction.amount.desc())
            .limit(10)
            .all()
        )
        for tx in tx_rows:
            recent_alerts.append(
                {
                    "transaction_id": tx.id,
                    "tx_external_id": tx.tx_external_id,
                    "time_seconds": tx.time_seconds,
                    "amount": tx.amount,
                    "fraud_probability": None,
                    "predicted_class": None,
                    "actual_class": tx.actual_class,
                    "risk_level": "Pending Model",
                    "model_version": "Untrained",
                }
            )

    stats = ds.statistics or {}
    return {
        "has_dataset": True,
        "dataset_id": ds.id,
        "dataset_name": ds.name,
        "total_transactions": total_tx,
        "fraud_detected": fraud_tx,
        "legitimate_transactions": legit_tx,
        "fraud_detection_rate": round((fraud_tx / max(1, total_tx)) * 100.0, 4),
        "precision": round(float(metrics.get("precision", 0.0)), 4),
        "recall": round(float(metrics.get("recall", 0.0)), 4),
        "pr_auc": round(float(metrics.get("pr_auc", 0.0)), 4),
        "false_positive_rate": round(float(metrics.get("fpr", 0.0)), 5),
        "drift_events_count": drift_count,
        "current_model_version": active_mv.version_tag if active_mv else "None",
        "current_model_algorithm": active_model.algorithm if active_model else "None",
        "risk_distribution": [{"level": k, "count": v} for k, v in risk_counts.items()],
        "amount_histogram": stats.get("amount_histogram", []),
        "recent_alerts": recent_alerts,
    }


@router.get("/fraud-trends")
def dashboard_fraud_trends(
    dataset_id: Optional[int] = None,
    time_start: Optional[float] = None,
    time_end: Optional[float] = None,
    db: Session = Depends(get_db),
):
    ds = get_active_dataset(db, dataset_id)
    if not ds:
        return {"series": []}
    stats = ds.statistics or {}
    series = stats.get("time_distribution", [])
    if time_start is not None:
        series = [pt for pt in series if pt["time_end"] >= time_start]
    if time_end is not None:
        series = [pt for pt in series if pt["time_start"] <= time_end]
    return {"dataset_id": ds.id, "series": series}


@router.get("/drift-summary")
def dashboard_drift_summary(dataset_id: Optional[int] = None, db: Session = Depends(get_db)):
    ds = get_active_dataset(db, dataset_id)
    q = db.query(DriftEvent)
    if ds:
        q = q.filter(DriftEvent.dataset_id == ds.id)
    events = q.order_by(DriftEvent.detected_at.asc()).all()
    return {
        "events": [
            {
                "id": e.id,
                "detector": e.detector_name,
                "category": e.drift_category,
                "status": e.drift_status,
                "severity": e.severity,
                "window_index": e.window_index,
                "affected": e.affected_metric_or_feature,
                "detected_at": e.detected_at,
            }
            for e in events
        ]
    }


@router.get("/model-performance")
def dashboard_model_performance(db: Session = Depends(get_db)):
    versions = (
        db.query(ModelVersion)
        .options(defer(ModelVersion.artifact_blob))
        .order_by(ModelVersion.id.desc())
        .limit(8)
        .all()
    )
    models_map = {m.id: m for m in db.query(MLModel).all()}
    items = []
    for v in versions:
        m = v.metrics or {}
        model_obj = models_map.get(v.model_id)
        items.append(
            {
                "id": v.id,
                "version_tag": v.version_tag,
                "algorithm": model_obj.algorithm if model_obj else "unknown",
                "feature_mode": v.feature_mode,
                "precision": round(float(m.get("precision", 0.0)), 4),
                "recall": round(float(m.get("recall", 0.0)), 4),
                "f1_score": round(float(m.get("f1_score", 0.0)), 4),
                "pr_auc": round(float(m.get("pr_auc", 0.0)), 4),
                "is_active": v.is_active,
            }
        )
    return {"models": items}
