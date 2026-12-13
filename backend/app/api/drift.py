import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.logging import record_audit_log
from app.core.security import AuthContext, get_current_auth
from app.db.database import get_db
from app.db.models import Dataset, DriftEvent, ModelVersion
from app.db.schemas import DriftMonitorRequest
from app.drift.detectors import evaluate_stream_drift
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle, score_dataframe_batch
from app.ml.preprocessing import chronological_split_and_preprocess
from app.services.dataset_service import get_active_dataset, load_dataset_dataframe

router = APIRouter(prefix="/api/drift", tags=["Concept Drift"])


@router.post("/start")
def run_drift_monitoring(
    req: DriftMonitorRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == req.model_version_id).first()
        if req.model_version_id
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )
    if not mv:
        raise HTTPException(status_code=400, detail="Train or activate a model version before running drift monitoring.")

    df = load_dataset_dataframe(ds, prefer_processed=True)
    if "split_partition" not in df.columns:
        tr, va, te, _, _ = chronological_split_and_preprocess(df)
        df = pd.concat([tr, va, te], ignore_index=True)

    bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
    if mv.feature_mode == "temporal_contextual" and not any(c.startswith("tc_") for c in df.columns):
        df, _ = generate_temporal_contextual_features(df)

    ref_df = df[df["split_partition"] == "train"].tail(min(3000, len(df)))
    stream_df = df[df["split_partition"].isin(["val", "test"])].copy()
    if len(stream_df) < 50:
        stream_df = df.iloc[len(df) // 2 :].copy()

    # Optional explicitly labeled simulation experiment to validate drift detector sensitivity
    if req.simulate_concept_drift:
        half = len(stream_df) // 2
        rng = np.random.default_rng(77)
        stream_df.iloc[half:, stream_df.columns.get_loc("Amount")] *= req.drift_magnitude
        for v_col in [c for c in ["V1", "V4", "V11", "V14"] if c in stream_df.columns]:
            stream_df.iloc[half:, stream_df.columns.get_loc(v_col)] += rng.normal(
                req.drift_magnitude * 0.9, 0.5, size=len(stream_df) - half
            )

    ref_probs = score_dataframe_batch(bundle, ref_df)["probabilities"]
    stream_probs = score_dataframe_batch(bundle, stream_df)["probabilities"]

    result = evaluate_stream_drift(
        reference_df=ref_df,
        stream_df=stream_df,
        ref_probs=ref_probs,
        stream_probs=stream_probs,
        detector_name=req.detector_name,
        window_size=req.window_size,
        labels_available=req.labels_available,
        threshold=float(bundle.get("classification_threshold", 0.50)),
    )

    stored_events = []
    for ev in result["events"]:
        db_ev = DriftEvent(
            dataset_id=ds.id,
            model_version_id=mv.id,
            detector_name=ev["detector_name"],
            drift_category=ev["drift_category"],
            drift_status=ev["drift_status"],
            severity=ev["severity"],
            detection_reason=ev["detection_reason"] + (" [Simulated Drift Experiment]" if req.simulate_concept_drift else ""),
            affected_metric_or_feature=ev["affected_metric_or_feature"],
            window_index=ev["window_index"],
            metric_before=ev["metric_before"],
            metric_after=ev["metric_after"],
            requires_adaptation=ev["requires_adaptation"],
            labels_available=ev["labels_available"],
        )
        db.add(db_ev)
        stored_events.append(db_ev)

    db.commit()
    for ev in stored_events:
        db.refresh(ev)

    record_audit_log(
        db,
        auth.actor,
        auth.role.value,
        "run_drift_monitoring",
        "dataset",
        str(ds.id),
        {"detector": req.detector_name, "events": len(stored_events), "simulated": req.simulate_concept_drift},
    )

    return {
        "dataset_id": ds.id,
        "model_version": mv.version_tag,
        "is_simulated_experiment": req.simulate_concept_drift,
        **result,
    }


@router.get("/status")
def get_drift_status(dataset_id: int | None = None, db: Session = Depends(get_db)):
    ds = get_active_dataset(db, dataset_id)
    q = db.query(DriftEvent)
    if ds:
        q = q.filter(DriftEvent.dataset_id == ds.id)
    events = q.order_by(DriftEvent.detected_at.desc()).all()
    latest = events[0] if events else None
    return {
        "current_status": latest.drift_status if latest else "Stable",
        "detector_name": latest.detector_name if latest else "ADWIN",
        "total_events": len(events),
        "concept_drift_count": sum(1 for e in events if e.drift_category == "concept_drift"),
        "data_drift_count": sum(1 for e in events if e.drift_category == "data_drift"),
        "latest_event": latest,
    }


@router.get("/events")
def list_drift_events(dataset_id: int | None = None, db: Session = Depends(get_db)):
    q = db.query(DriftEvent)
    if dataset_id is not None:
        q = q.filter(DriftEvent.dataset_id == dataset_id)
    return q.order_by(DriftEvent.detected_at.desc()).all()


@router.get("/events/{event_id}")
def get_drift_event(event_id: int, db: Session = Depends(get_db)):
    ev = db.query(DriftEvent).filter(DriftEvent.id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail="Drift event not found.")
    return ev
