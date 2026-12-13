from datetime import datetime, timezone
from typing import Optional
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, defer

from app.core.logging import record_audit_log
from app.core.security import AuthContext, UserRole, get_current_auth, require_role
from app.db.database import get_db
from app.db.models import Dataset, MLModel, ModelVersion, Prediction, Transaction
from app.db.schemas import ModelVersionOut, TrainModelRequest, TransactionPredictRequest
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle, score_dataframe_batch, score_single_transaction
from app.ml.preprocessing import chronological_split_and_preprocess
from app.ml.train import train_fraud_model
from app.services.dataset_service import load_dataset_dataframe

router = APIRouter(prefix="/api/models", tags=["Models"])


@router.post("/train")
def train_model_endpoint(
    req: TrainModelRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = load_dataset_dataframe(ds, prefer_processed=True)
    if "split_partition" not in df.columns:
        tr, va, te, _, _ = chronological_split_and_preprocess(df)
        df = pd.concat([tr, va, te], ignore_index=True)

    if req.feature_mode == "temporal_contextual" and not any(c.startswith("tc_") for c in df.columns):
        df, _ = generate_temporal_contextual_features(df)

    train_df = df[df["split_partition"] == "train"]
    val_df = df[df["split_partition"] == "val"]
    test_df = df[df["split_partition"] == "test"]

    ml_model = db.query(MLModel).filter(MLModel.algorithm == req.algorithm).first()
    if not ml_model:
        ml_model = MLModel(
            name=req.model_name,
            algorithm=req.algorithm,
            description=f"{req.algorithm.replace('_', ' ').title()} fraud detection classifier",
            is_active=req.activate,
        )
        db.add(ml_model)
        db.commit()
        db.refresh(ml_model)

    existing_count = db.query(ModelVersion).count()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    version_tag = f"v1.{existing_count + 1}.{req.algorithm[:4]}_{ts_tag}"

    result = train_fraud_model(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        algorithm=req.algorithm,
        feature_mode=req.feature_mode,
        imbalance_strategy=req.imbalance_strategy,
        hyperparameters=req.hyperparameters,
        classification_threshold=req.classification_threshold,
        version_tag=version_tag,
    )

    if req.activate:
        db.query(MLModel).update({"is_active": False})
        db.query(ModelVersion).update({"is_active": False})
        ml_model.is_active = True

    mv = ModelVersion(
        model_id=ml_model.id,
        dataset_id=ds.id,
        version_tag=version_tag,
        artifact_path=result["artifact_path"],
        artifact_blob=result["artifact_blob"],
        feature_mode=req.feature_mode,
        imbalance_strategy=req.imbalance_strategy,
        hyperparameters=req.hyperparameters,
        feature_columns=result["feature_columns"],
        metrics=result["test_metrics"],
        training_time_sec=result["training_time_sec"],
        avg_inference_latency_ms=result["avg_inference_latency_ms"],
        training_window=f"rows 0..{len(train_df)}",
        is_active=req.activate,
        acceptance_status="accepted",
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)

    # Score indexed DB transactions using newly trained model if activated
    if req.activate:
        bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
        db_txs = db.query(Transaction).filter(Transaction.dataset_id == ds.id).order_by(Transaction.time_seconds.asc()).limit(2500).all()
        if db_txs:
            records = []
            for tx in db_txs:
                rec = {"Time": tx.time_seconds, "Amount": tx.amount}
                rec.update(tx.pca_features or {})
                rec.update(tx.temporal_features or {})
                records.append(rec)
            scored = score_dataframe_batch(bundle, pd.DataFrame(records))
            db.query(Prediction).filter(Prediction.model_version_id == mv.id).delete()
            pred_mappings = [
                {
                    "transaction_id": tx.id,
                    "model_version_id": mv.id,
                    "fraud_probability": round(float(scored["probabilities"][i]), 6),
                    "predicted_class": int(scored["predicted_classes"][i]),
                    "classification_threshold": scored["threshold"],
                    "risk_level": scored["risk_levels"][i],
                    "prediction_latency_ms": scored["avg_latency_ms"],
                }
                for i, tx in enumerate(db_txs)
            ]
            db.bulk_insert_mappings(Prediction, pred_mappings)
            db.commit()

    record_audit_log(db, auth.actor, auth.role.value, "train_model", "model_version", str(mv.id), {"version_tag": version_tag})
    return {
        "model_id": ml_model.id,
        "model_version_id": mv.id,
        "version_tag": mv.version_tag,
        "algorithm": req.algorithm,
        "training_time_sec": mv.training_time_sec,
        "avg_inference_latency_ms": mv.avg_inference_latency_ms,
        "validation_metrics": result["validation_metrics"],
        "test_metrics": result["test_metrics"],
        "imbalance_meta": result["imbalance_meta"],
    }


@router.get("")
def list_models(db: Session = Depends(get_db)):
    versions = (
        db.query(ModelVersion)
        .options(defer(ModelVersion.artifact_blob))
        .order_by(ModelVersion.id.desc())
        .all()
    )
    models_map = {m.id: m for m in db.query(MLModel).all()}
    out = []
    for v in versions:
        m = models_map.get(v.model_id)
        out.append(
            {
                "id": v.id,
                "model_id": v.model_id,
                "model_name": m.name if m else "Classifier",
                "algorithm": m.algorithm if m else "unknown",
                "dataset_id": v.dataset_id,
                "version_tag": v.version_tag,
                "feature_mode": v.feature_mode,
                "imbalance_strategy": v.imbalance_strategy,
                "hyperparameters": v.hyperparameters,
                "metrics": v.metrics,
                "training_time_sec": v.training_time_sec,
                "avg_inference_latency_ms": v.avg_inference_latency_ms,
                "training_window": v.training_window,
                "is_active": v.is_active,
                "acceptance_status": v.acceptance_status,
                "parent_version_id": v.parent_version_id,
                "created_at": v.created_at,
            }
        )
    return out


@router.get("/{version_id}")
def get_model_version(version_id: int, db: Session = Depends(get_db)):
    mv = (
        db.query(ModelVersion)
        .options(defer(ModelVersion.artifact_blob))
        .filter(ModelVersion.id == version_id)
        .first()
    )
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found.")
    m = db.query(MLModel).filter(MLModel.id == mv.model_id).first()
    return {"version": ModelVersionOut.model_validate(mv), "model": m}


@router.post("/{version_id}/activate")
def activate_model_version(
    version_id: int,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
):
    mv = db.query(ModelVersion).filter(ModelVersion.id == version_id).first()
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found.")
    db.query(ModelVersion).update({"is_active": False})
    db.query(MLModel).update({"is_active": False})
    mv.is_active = True
    parent_model = db.query(MLModel).filter(MLModel.id == mv.model_id).first()
    if parent_model:
        parent_model.is_active = True
    db.commit()
    record_audit_log(db, auth.actor, auth.role.value, "activate_model", "model_version", str(mv.id))
    return {"status": "activated", "model_version_id": mv.id, "version_tag": mv.version_tag}


@router.post("/{version_id}/predict")
def predict_with_model(version_id: int, req: TransactionPredictRequest, db: Session = Depends(get_db)):
    mv = db.query(ModelVersion).filter(ModelVersion.id == version_id).first()
    if not mv:
        raise HTTPException(status_code=404, detail="Model version not found.")
    m = db.query(MLModel).filter(MLModel.id == mv.model_id).first()
    bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)

    tx_data = {"Time": req.time_seconds, "Amount": req.amount}
    tx_data.update(req.features)

    res = score_single_transaction(
        bundle=bundle,
        transaction_dict=tx_data,
        model_name=m.name if m else mv.version_tag,
        model_version_tag=mv.version_tag,
        transaction_identifier=f"TX-LIVE-{req.transaction_id or int(req.time_seconds)}",
    )
    res.pop("scaled_vector", None)
    return res
