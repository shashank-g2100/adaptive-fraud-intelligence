from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.logging import record_audit_log
from app.core.security import AuthContext, get_current_auth
from app.db.database import get_db
from app.db.models import (
    DriftEvent,
    InvestigationRecord,
    MLModel,
    ModelVersion,
    Prediction,
    Transaction,
)
from app.db.schemas import InvestigationUpdateRequest, TransactionPredictRequest
from app.explainability.shap_explainer import compute_local_shap_explanation
from app.ml.predict import load_model_bundle, score_single_transaction
from app.services.dataset_service import get_active_dataset

router = APIRouter(prefix="/api/transactions", tags=["Transactions"])


@router.get("")
def list_transactions(
    dataset_id: Optional[int] = None,
    predicted_class: Optional[int] = None,
    risk_level: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    time_start: Optional[float] = None,
    time_end: Optional[float] = None,
    model_version_id: Optional[int] = None,
    search: Optional[str] = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=200),
    db: Session = Depends(get_db),
):
    ds = get_active_dataset(db, dataset_id)
    if not ds:
        return {"items": [], "total": 0, "page": page, "page_size": page_size}

    q = db.query(Transaction).filter(Transaction.dataset_id == ds.id)
    if min_amount is not None:
        q = q.filter(Transaction.amount >= min_amount)
    if max_amount is not None:
        q = q.filter(Transaction.amount <= max_amount)
    if time_start is not None:
        q = q.filter(Transaction.time_seconds >= time_start)
    if time_end is not None:
        q = q.filter(Transaction.time_seconds <= time_end)
    if search:
        q = q.filter(Transaction.tx_external_id.ilike(f"%{search}%"))

    active_mv = (
        db.query(ModelVersion).filter(ModelVersion.id == model_version_id).first()
        if model_version_id
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )

    if predicted_class is not None or risk_level is not None:
        if active_mv:
            q = q.join(Prediction, Prediction.transaction_id == Transaction.id).filter(
                Prediction.model_version_id == active_mv.id
            )
            if predicted_class is not None:
                q = q.filter(Prediction.predicted_class == predicted_class)
            if risk_level:
                q = q.filter(Prediction.risk_level == risk_level)
        elif predicted_class is not None:
            q = q.filter(Transaction.actual_class == predicted_class)

    total = q.count()
    txs = q.order_by(Transaction.time_seconds.desc()).offset((page - 1) * page_size).limit(page_size).all()
    tx_ids = [t.id for t in txs]

    preds_map = {}
    if tx_ids and active_mv:
        preds = (
            db.query(Prediction)
            .filter(Prediction.transaction_id.in_(tx_ids), Prediction.model_version_id == active_mv.id)
            .all()
        )
        preds_map = {p.transaction_id: p for p in preds}

    inv_map = {}
    if tx_ids:
        invs = (
            db.query(InvestigationRecord)
            .filter(InvestigationRecord.transaction_id.in_(tx_ids))
            .order_by(InvestigationRecord.id.asc())
            .all()
        )
        for inv in invs:
            inv_map[inv.transaction_id] = inv

    items = []
    for t in txs:
        p = preds_map.get(t.id)
        inv = inv_map.get(t.id)
        items.append(
            {
                "id": t.id,
                "tx_external_id": t.tx_external_id,
                "time_seconds": t.time_seconds,
                "amount": t.amount,
                "actual_class": t.actual_class if t.label_confirmed else None,
                "predicted_class": p.predicted_class if p else None,
                "fraud_probability": p.fraud_probability if p else None,
                "risk_level": p.risk_level if p else None,
                "model_version": active_mv.version_tag if (p and active_mv) else None,
                "prediction_latency_ms": p.prediction_latency_ms if p else None,
                "investigation_status": inv.status if inv else "Unreviewed",
                "split_partition": t.split_partition,
            }
        )

    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/{transaction_id}")
def get_transaction_detail(transaction_id: int, db: Session = Depends(get_db)):
    tx = db.query(Transaction).filter(Transaction.id == transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found.")

    pred = db.query(Prediction).filter(Prediction.transaction_id == tx.id).order_by(Prediction.id.desc()).first()
    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == pred.model_version_id).first()
        if pred
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )
    ml_model = db.query(MLModel).filter(MLModel.id == mv.model_id).first() if mv else None

    shap_data = None
    if mv:
        try:
            bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
            tx_dict = {"Time": tx.time_seconds, "Amount": tx.amount}
            tx_dict.update(tx.pca_features or {})
            tx_dict.update(tx.temporal_features or {})

            if not pred:
                scored = score_single_transaction(
                    bundle, tx_dict, ml_model.name if ml_model else "Model", mv.version_tag, tx.tx_external_id
                )
                pred = Prediction(
                    transaction_id=tx.id,
                    model_version_id=mv.id,
                    fraud_probability=scored["fraud_probability"],
                    predicted_class=scored["predicted_class"],
                    classification_threshold=scored["classification_threshold"],
                    risk_level=scored["risk_level"],
                    prediction_latency_ms=scored["prediction_latency_ms"],
                )
                db.add(pred)
                db.commit()
                db.refresh(pred)

            if pred.shap_values:
                shap_data = {
                    "base_value": pred.shap_base_value,
                    "top_contributions": pred.shap_values,
                    "explanation_summary": pred.explanation_summary,
                }
            else:
                shap_data = compute_local_shap_explanation(
                    bundle, tx_dict, pred.fraud_probability, pred.predicted_class
                )
                pred.shap_values = shap_data["top_contributions"]
                pred.shap_base_value = shap_data["base_value"]
                pred.explanation_summary = shap_data["explanation_summary"]
                db.commit()
        except Exception:
            shap_data = None

    investigations = (
        db.query(InvestigationRecord)
        .filter(InvestigationRecord.transaction_id == tx.id)
        .order_by(InvestigationRecord.updated_at.desc())
        .all()
    )
    related_drift = (
        db.query(DriftEvent)
        .filter(DriftEvent.dataset_id == tx.dataset_id)
        .order_by(DriftEvent.detected_at.desc())
        .limit(5)
        .all()
    )

    return {
        "transaction": {
            "id": tx.id,
            "tx_external_id": tx.tx_external_id,
            "dataset_id": tx.dataset_id,
            "time_seconds": tx.time_seconds,
            "amount": tx.amount,
            "actual_class": tx.actual_class,
            "label_confirmed": tx.label_confirmed,
            "split_partition": tx.split_partition,
            "pca_features": tx.pca_features,
            "temporal_features": tx.temporal_features,
        },
        "prediction": {
            "fraud_probability": pred.fraud_probability,
            "predicted_class": pred.predicted_class,
            "classification_threshold": pred.classification_threshold,
            "risk_level": pred.risk_level,
            "prediction_latency_ms": pred.prediction_latency_ms,
            "created_at": pred.created_at,
        }
        if pred
        else None,
        "model_version": {
            "id": mv.id,
            "version_tag": mv.version_tag,
            "algorithm": ml_model.algorithm if ml_model else "unknown",
            "feature_mode": mv.feature_mode,
        }
        if mv
        else None,
        "shap": shap_data,
        "investigations": investigations,
        "related_drift_events": related_drift,
    }


@router.post("/predict")
def predict_transaction_endpoint(req: TransactionPredictRequest, db: Session = Depends(get_db)):
    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == req.model_version_id).first()
        if req.model_version_id
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )
    if not mv:
        raise HTTPException(status_code=404, detail="No active trained model available.")
    ml_model = db.query(MLModel).filter(MLModel.id == mv.model_id).first()
    bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)

    tx_data = {"Time": req.time_seconds, "Amount": req.amount}
    tx_data.update(req.features)

    if req.transaction_id:
        tx = db.query(Transaction).filter(Transaction.id == req.transaction_id).first()
        if tx:
            tx_data = {"Time": tx.time_seconds, "Amount": tx.amount}
            tx_data.update(tx.pca_features or {})
            tx_data.update(tx.temporal_features or {})

    res = score_single_transaction(
        bundle=bundle,
        transaction_dict=tx_data,
        model_name=ml_model.name if ml_model else "Model",
        model_version_tag=mv.version_tag,
        transaction_identifier=f"TX-{req.transaction_id}" if req.transaction_id else "TX-ADHOC",
    )
    res.pop("scaled_vector", None)
    return res


@router.patch("/{transaction_id}/investigation")
def update_investigation(
    transaction_id: int,
    req: InvestigationUpdateRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    tx = db.query(Transaction).filter(Transaction.id == transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found.")

    rec = InvestigationRecord(
        transaction_id=tx.id,
        analyst_name=req.analyst_name or auth.actor,
        status=req.status,
        notes=req.notes,
        is_ground_truth_confirmed=req.confirm_ground_truth,
    )
    db.add(rec)

    # Do NOT overwrite verified ground truth unless user explicitly confirms label
    if req.confirm_ground_truth:
        if req.status == "Confirmed Fraud":
            tx.actual_class = 1
            tx.label_confirmed = True
        elif req.status == "False Positive":
            tx.actual_class = 0
            tx.label_confirmed = True

    db.commit()
    db.refresh(rec)
    record_audit_log(
        db, auth.actor, auth.role.value, "update_investigation", "transaction", str(tx.id), {"status": req.status}
    )
    return rec
