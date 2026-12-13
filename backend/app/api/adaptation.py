from datetime import datetime, timezone
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.adaptation.retraining import execute_adaptive_update
from app.core.logging import record_audit_log
from app.core.security import AuthContext, UserRole, require_role
from app.db.database import get_db
from app.db.models import AdaptationEvent, Dataset, DriftEvent, MLModel, ModelVersion
from app.db.schemas import AdaptationTriggerRequest, RollbackRequest
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle
from app.ml.preprocessing import chronological_split_and_preprocess
from app.services.dataset_service import load_dataset_dataframe

router = APIRouter(prefix="/api/adaptation", tags=["Adaptive Learning"])


@router.post("/trigger")
def trigger_adaptation(
    req: AdaptationTriggerRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    if not active_mv:
        raise HTTPException(status_code=400, detail="No active baseline model version found.")

    drift_event = (
        db.query(DriftEvent).filter(DriftEvent.id == req.drift_event_id).first()
        if req.drift_event_id
        else db.query(DriftEvent).filter(DriftEvent.dataset_id == ds.id).order_by(DriftEvent.id.desc()).first()
    )
    if drift_event:
        drift_event.drift_status = "Adaptation in Progress"
        db.commit()

    df = load_dataset_dataframe(ds, prefer_processed=True)
    if "split_partition" not in df.columns:
        tr, va, te, _, _ = chronological_split_and_preprocess(df)
        df = pd.concat([tr, va, te], ignore_index=True)

    if active_mv.feature_mode == "temporal_contextual" and not any(c.startswith("tc_") for c in df.columns):
        df, _ = generate_temporal_contextual_features(df)

    # Strictly use eligible historical observations (train + val, never future test set)
    eligible_df = df[df["split_partition"].isin(["train", "val"])].copy()
    eval_df = df[df["split_partition"] == "test"].copy()
    if len(eligible_df) < 50 or len(eval_df) < 20:
        split_idx = int(len(df) * 0.8)
        eligible_df = df.iloc[:split_idx].copy()
        eval_df = df.iloc[split_idx:].copy()

    if req.strategy == "sliding_window":
        recent_df = eligible_df.tail(min(req.sliding_window_rows, len(eligible_df)))
        win_desc = f"Sliding window last {len(recent_df)} eligible observations"
    elif req.strategy == "incremental_learning":
        recent_df = eligible_df.tail(min(4000, len(eligible_df)))
        win_desc = f"Incremental stream update ({len(recent_df)} observations)"
    else:
        recent_df = eligible_df
        win_desc = f"Periodic full eligible window ({len(recent_df)} observations)"

    bundle = load_model_bundle(active_mv.artifact_path, active_mv.artifact_blob)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    new_tag = f"v{active_mv.id + 1}.adapt_{req.strategy[:4]}_{ts_tag}"

    res = execute_adaptive_update(
        active_bundle=bundle,
        recent_labelled_df=recent_df,
        eval_df=eval_df,
        strategy=req.strategy,
        new_version_tag=new_tag,
        min_labelled_samples=req.min_labelled_samples,
        min_pr_auc_improvement=req.min_pr_auc_improvement,
        labels_available=req.labels_available,
    )

    new_mv = None
    if res["deployed"]:
        db.query(ModelVersion).update({"is_active": False})
        new_mv = ModelVersion(
            model_id=active_mv.model_id,
            dataset_id=ds.id,
            version_tag=new_tag,
            artifact_path=res["artifact_path"],
            artifact_blob=res.get("artifact_blob"),
            feature_mode=active_mv.feature_mode,
            imbalance_strategy=active_mv.imbalance_strategy,
            hyperparameters=active_mv.hyperparameters,
            feature_columns=active_mv.feature_columns,
            metrics=res["updated_performance"],
            training_time_sec=res["training_time_sec"],
            avg_inference_latency_ms=res["avg_inference_latency_ms"],
            training_window=win_desc,
            is_active=True,
            acceptance_status="accepted",
            parent_version_id=active_mv.id,
        )
        db.add(new_mv)
        db.commit()
        db.refresh(new_mv)

        if drift_event:
            drift_event.drift_status = "Adaptation Completed"
    elif drift_event:
        drift_event.drift_status = "Drift Detected" if res["acceptance_status"] == "pending_labels" else "Warning"

    adapt_event = AdaptationEvent(
        drift_event_id=drift_event.id if drift_event else None,
        previous_version_id=active_mv.id,
        new_version_id=new_mv.id if new_mv else None,
        strategy=req.strategy,
        training_window_description=win_desc,
        labelled_samples_used=res["labelled_samples_used"],
        previous_performance=res["previous_performance"],
        updated_performance=res["updated_performance"],
        acceptance_status=res["acceptance_status"],
        notes=res["notes"],
    )
    db.add(adapt_event)
    db.commit()
    db.refresh(adapt_event)

    record_audit_log(
        db,
        auth.actor,
        auth.role.value,
        "trigger_adaptation",
        "adaptation_event",
        str(adapt_event.id),
        {"status": res["acceptance_status"], "strategy": req.strategy},
    )

    return {
        "adaptation_event": adapt_event,
        "deployed": res["deployed"],
        "new_version_tag": new_mv.version_tag if new_mv else None,
        "previous_version_tag": active_mv.version_tag,
    }


@router.get("/history")
def list_adaptation_history(db: Session = Depends(get_db)):
    events = db.query(AdaptationEvent).order_by(AdaptationEvent.id.desc()).all()
    versions = {row.id: row.version_tag for row in db.query(ModelVersion.id, ModelVersion.version_tag).all()}
    return [
        {
            "id": e.id,
            "drift_event_id": e.drift_event_id,
            "previous_version_id": e.previous_version_id,
            "previous_version_tag": versions.get(e.previous_version_id),
            "new_version_id": e.new_version_id,
            "new_version_tag": versions.get(e.new_version_id),
            "strategy": e.strategy,
            "training_window_description": e.training_window_description,
            "labelled_samples_used": e.labelled_samples_used,
            "previous_performance": e.previous_performance,
            "updated_performance": e.updated_performance,
            "acceptance_status": e.acceptance_status,
            "notes": e.notes,
            "created_at": e.created_at,
        }
        for e in events
    ]


@router.post("/rollback")
def rollback_model_version(
    req: RollbackRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN)),
):
    target = db.query(ModelVersion).filter(ModelVersion.id == req.target_version_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="Target model version not found.")

    current_active = db.query(ModelVersion).filter(ModelVersion.is_active == True).first()  # noqa: E712
    db.query(ModelVersion).update({"is_active": False})
    db.query(MLModel).update({"is_active": False})

    target.is_active = True
    parent_model = db.query(MLModel).filter(MLModel.id == target.model_id).first()
    if parent_model:
        parent_model.is_active = True

    evt = AdaptationEvent(
        previous_version_id=current_active.id if current_active else None,
        new_version_id=target.id,
        strategy="rollback",
        training_window_description=target.training_window,
        labelled_samples_used=0,
        previous_performance=current_active.metrics if current_active else {},
        updated_performance=target.metrics or {},
        acceptance_status="rolled_back",
        notes=req.reason,
    )
    db.add(evt)
    db.commit()
    record_audit_log(db, auth.actor, auth.role.value, "rollback_model", "model_version", str(target.id))
    return {"status": "rolled_back", "active_version": target.version_tag, "event_id": evt.id}
