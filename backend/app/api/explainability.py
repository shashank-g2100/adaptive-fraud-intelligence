from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import ModelVersion, Prediction, Transaction
from app.db.schemas import ShapExplainRequest
from app.explainability.shap_explainer import compute_global_shap_summary, compute_local_shap_explanation
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle, score_single_transaction
from app.services.dataset_service import get_active_dataset, load_dataset_dataframe

router = APIRouter(prefix="/api/explainability", tags=["Explainability"])


@router.post("/shap")
def explain_transaction_shap(req: ShapExplainRequest, db: Session = Depends(get_db)):
    tx = db.query(Transaction).filter(Transaction.id == req.transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found.")

    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == req.model_version_id).first()
        if req.model_version_id
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )
    if not mv:
        raise HTTPException(status_code=400, detail="No active trained model available for SHAP explanation.")

    bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
    tx_dict = {"Time": tx.time_seconds, "Amount": tx.amount}
    tx_dict.update(tx.pca_features or {})
    tx_dict.update(tx.temporal_features or {})

    scored = score_single_transaction(bundle, tx_dict, mv.version_tag, mv.version_tag, tx.tx_external_id)
    explanation = compute_local_shap_explanation(
        bundle=bundle,
        transaction_dict=tx_dict,
        fraud_probability=scored["fraud_probability"],
        predicted_class=scored["predicted_class"],
    )

    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == tx.id, Prediction.model_version_id == mv.id)
        .first()
    )
    if pred:
        pred.shap_values = explanation["top_contributions"]
        pred.shap_base_value = explanation["base_value"]
        pred.explanation_summary = explanation["explanation_summary"]
        db.commit()

    return {
        "transaction_id": tx.id,
        "tx_external_id": tx.tx_external_id,
        "model_version": mv.version_tag,
        **explanation,
    }


@router.get("/global")
def get_global_shap(
    dataset_id: int | None = None,
    model_version_id: int | None = None,
    db: Session = Depends(get_db),
):
    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == model_version_id).first()
        if model_version_id
        else db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    )
    if not mv:
        return {"available": False, "message": "Train and activate a model to compute global SHAP values."}

    ds = get_active_dataset(db, dataset_id or mv.dataset_id)
    if not ds:
        return {"available": False, "message": "No dataset available."}

    df = load_dataset_dataframe(ds, prefer_processed=True)
    if mv.feature_mode == "temporal_contextual" and not any(c.startswith("tc_") for c in df.columns):
        df, _ = generate_temporal_contextual_features(df)

    bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
    summary = compute_global_shap_summary(bundle, df.tail(min(120, len(df))))
    return {"available": True, "model_version": mv.version_tag, **summary}


@router.get("/transaction/{transaction_id}")
def get_transaction_shap(transaction_id: int, db: Session = Depends(get_db)):
    return explain_transaction_shap(ShapExplainRequest(transaction_id=transaction_id), db=db)
