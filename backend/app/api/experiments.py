from datetime import datetime, timezone
from typing import List, Optional
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.adaptation.retraining import execute_adaptive_update
from app.core.logging import record_audit_log
from app.core.security import AuthContext, get_current_auth
from app.db.database import get_db
from app.db.models import Dataset, Experiment, ExperimentResult, MLModel, ModelVersion
from app.db.schemas import ExperimentRunRequest
from app.drift.detectors import evaluate_stream_drift
from app.explainability.shap_explainer import compute_global_shap_summary
from app.ml.feature_engineering import generate_temporal_contextual_features
from app.ml.predict import load_model_bundle, score_dataframe_batch
from app.ml.preprocessing import chronological_split_and_preprocess
from app.ml.train import train_fraud_model
from app.services.dataset_service import load_dataset_dataframe
from app.utils.metrics import compute_classification_metrics

router = APIRouter(prefix="/api/experiments", tags=["Experiments"])


def _execute_single_experiment(db: Session, req: ExperimentRunRequest, ds: Dataset) -> dict:
    exp = Experiment(
        dataset_id=ds.id,
        name=req.name,
        experiment_code=req.experiment_code,
        algorithm=req.algorithm,
        feature_mode=req.feature_mode,
        imbalance_strategy=req.imbalance_strategy,
        drift_detector=req.drift_detector,
        adaptation_strategy=req.adaptation_strategy,
        hyperparameters=req.hyperparameters,
        evaluation_period="Chronological 70/15/15 Split",
        status="running",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    try:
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
            ml_model = MLModel(name=req.algorithm.replace("_", " ").title(), algorithm=req.algorithm, is_active=False)
            db.add(ml_model)
            db.commit()
            db.refresh(ml_model)

        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        v_tag = f"exp{exp.id}_{req.algorithm[:4]}_{ts_tag}"

        train_out = train_fraud_model(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            algorithm=req.algorithm,
            feature_mode=req.feature_mode,
            imbalance_strategy=req.imbalance_strategy,
            hyperparameters=req.hyperparameters,
            version_tag=v_tag,
        )

        mv = ModelVersion(
            model_id=ml_model.id,
            dataset_id=ds.id,
            version_tag=v_tag,
            artifact_path=train_out["artifact_path"],
            artifact_blob=train_out["artifact_blob"],
            feature_mode=req.feature_mode,
            imbalance_strategy=req.imbalance_strategy,
            hyperparameters=req.hyperparameters,
            feature_columns=train_out["feature_columns"],
            metrics=train_out["test_metrics"],
            training_time_sec=train_out["training_time_sec"],
            avg_inference_latency_ms=train_out["avg_inference_latency_ms"],
            training_window=f"Experiment {exp.id}",
            is_active=False,
            acceptance_status="accepted",
        )
        db.add(mv)
        db.commit()
        db.refresh(mv)

        bundle = load_model_bundle(mv.artifact_path, mv.artifact_blob)
        half_test = max(10, len(test_df) // 2)
        early_test = test_df.iloc[:half_test]
        late_test = test_df.iloc[half_test:]

        early_probs = score_dataframe_batch(bundle, early_test)["probabilities"]
        late_probs = score_dataframe_batch(bundle, late_test)["probabilities"]
        before_drift_m = compute_classification_metrics(early_test["Class"].astype(int).to_numpy(), early_probs)
        after_drift_m = compute_classification_metrics(late_test["Class"].astype(int).to_numpy(), late_probs)

        drift_summary = {}
        if req.drift_detector:
            ref_probs = score_dataframe_batch(bundle, train_df.tail(min(2000, len(train_df))))["probabilities"]
            stream_probs = score_dataframe_batch(bundle, test_df)["probabilities"]
            drift_out = evaluate_stream_drift(
                reference_df=train_df.tail(min(2000, len(train_df))),
                stream_df=test_df,
                ref_probs=ref_probs,
                stream_probs=stream_probs,
                detector_name=req.drift_detector,
                window_size=max(50, len(test_df) // 5),
                labels_available=True,
            )
            drift_summary = {
                "overall_status": drift_out["overall_status"],
                "events_detected": drift_out["events_detected"],
            }

        final_metrics = train_out["test_metrics"]
        ablation_info = {"drift_monitoring": drift_summary}

        if req.adaptation_strategy and req.adaptation_strategy != "none":
            eligible = df[df["split_partition"].isin(["train", "val"])].tail(min(8000, len(df)))
            adapt_out = execute_adaptive_update(
                active_bundle=bundle,
                recent_labelled_df=eligible,
                eval_df=late_test,
                strategy=req.adaptation_strategy,
                new_version_tag=f"{v_tag}_adapt",
                min_labelled_samples=50,
                labels_available=True,
            )
            ablation_info["adaptation"] = {
                "acceptance_status": adapt_out["acceptance_status"],
                "previous_pr_auc": adapt_out["previous_performance"].get("pr_auc"),
                "updated_pr_auc": adapt_out["updated_performance"].get("pr_auc"),
            }
            if adapt_out.get("deployed") and adapt_out.get("updated_performance"):
                after_drift_m = adapt_out["updated_performance"]

        if req.experiment_code == "Exp-E":
            shap_out = compute_global_shap_summary(bundle, test_df.head(60), max_samples=60)
            ablation_info["shap_top_features"] = shap_out["global_importance"][:5]

        res = ExperimentResult(
            experiment_id=exp.id,
            model_version_id=mv.id,
            accuracy=final_metrics["accuracy"],
            precision=final_metrics["precision"],
            recall=final_metrics["recall"],
            f1_score=final_metrics["f1_score"],
            pr_auc=final_metrics["pr_auc"],
            roc_auc=final_metrics["roc_auc"],
            mcc=final_metrics["mcc"],
            fpr=final_metrics["fpr"],
            tpr=final_metrics["tpr"],
            confusion_matrix=final_metrics["confusion_matrix"],
            pr_curve=final_metrics["pr_curve"],
            roc_curve=final_metrics["roc_curve"],
            training_time_sec=train_out["training_time_sec"],
            inference_latency_ms=train_out["avg_inference_latency_ms"],
            before_drift_metrics={k: before_drift_m[k] for k in ["precision", "recall", "f1_score", "pr_auc"]},
            after_drift_metrics={k: after_drift_m[k] for k in ["precision", "recall", "f1_score", "pr_auc"]},
            ablation_summary=ablation_info,
        )
        db.add(res)
        exp.status = "completed"
        exp.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(exp)
        db.refresh(res)
        return {"experiment": exp, "result": res}
    except Exception as exc:
        exp.status = "failed"
        exp.error_message = str(exc)
        db.commit()
        raise


@router.post("/run")
def run_experiment(
    req: ExperimentRunRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    out = _execute_single_experiment(db, req, ds)
    record_audit_log(db, auth.actor, auth.role.value, "run_experiment", "experiment", str(out["experiment"].id))
    return out


@router.post("/run-ablation-suite")
def run_ablation_suite(
    dataset_id: int,
    algorithm: str = "xgboost",
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    """
    Executes Experiments A through E systematically on the active dataset:
    Exp-A: Original features + Static Model
    Exp-B: Temporal-Contextual Features + Static Model
    Exp-C: Temporal-Contextual Features + Drift Monitoring
    Exp-D: Temporal-Contextual Features + Drift Monitoring + Adaptive Model Updating
    Exp-E: Complete Framework + SHAP Explainability
    """
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    configs: List[ExperimentRunRequest] = [
        ExperimentRunRequest(
            dataset_id=dataset_id,
            name="Exp-A: Original Features + Static Model",
            experiment_code="Exp-A",
            algorithm=algorithm,
            feature_mode="original",
            imbalance_strategy="class_weighted",
            drift_detector=None,
            adaptation_strategy="none",
        ),
        ExperimentRunRequest(
            dataset_id=dataset_id,
            name="Exp-B: Temporal-Contextual + Static Model",
            experiment_code="Exp-B",
            algorithm=algorithm,
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            drift_detector=None,
            adaptation_strategy="none",
        ),
        ExperimentRunRequest(
            dataset_id=dataset_id,
            name="Exp-C: Temporal-Contextual + Drift Monitoring",
            experiment_code="Exp-C",
            algorithm=algorithm,
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            drift_detector="ADWIN",
            adaptation_strategy="none",
        ),
        ExperimentRunRequest(
            dataset_id=dataset_id,
            name="Exp-D: Temporal-Contextual + Drift + Adaptive Update",
            experiment_code="Exp-D",
            algorithm=algorithm,
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            drift_detector="ADWIN",
            adaptation_strategy="sliding_window",
        ),
        ExperimentRunRequest(
            dataset_id=dataset_id,
            name="Exp-E: Complete Adaptive + SHAP Framework",
            experiment_code="Exp-E",
            algorithm=algorithm,
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            drift_detector="ADWIN",
            adaptation_strategy="sliding_window",
        ),
    ]

    suite_results = [_execute_single_experiment(db, cfg, ds) for cfg in configs]
    record_audit_log(db, auth.actor, auth.role.value, "run_ablation_suite", "dataset", str(dataset_id))
    return {"dataset_id": dataset_id, "algorithm": algorithm, "experiments": suite_results}


@router.get("")
def list_experiments(dataset_id: Optional[int] = None, db: Session = Depends(get_db)):
    q = db.query(Experiment)
    if dataset_id is not None:
        q = q.filter(Experiment.dataset_id == dataset_id)
    exps = q.order_by(Experiment.id.desc()).all()
    out = []
    for e in exps:
        res = db.query(ExperimentResult).filter(ExperimentResult.experiment_id == e.id).order_by(ExperimentResult.id.desc()).first()
        out.append({"experiment": e, "result": res})
    return out


@router.get("/compare")
def compare_experiments(ids: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Experiment)
    if ids:
        id_list = [int(x) for x in ids.split(",") if x.strip().isdigit()]
        q = q.filter(Experiment.id.in_(id_list))
    exps = q.order_by(Experiment.id.asc()).limit(20).all()
    rows = []
    for e in exps:
        res = db.query(ExperimentResult).filter(ExperimentResult.experiment_id == e.id).order_by(ExperimentResult.id.desc()).first()
        if res:
            rows.append(
                {
                    "id": e.id,
                    "code": e.experiment_code,
                    "name": e.name,
                    "algorithm": e.algorithm,
                    "feature_mode": e.feature_mode,
                    "imbalance_strategy": e.imbalance_strategy,
                    "drift_detector": e.drift_detector,
                    "adaptation_strategy": e.adaptation_strategy,
                    "accuracy": res.accuracy,
                    "precision": res.precision,
                    "recall": res.recall,
                    "f1_score": res.f1_score,
                    "pr_auc": res.pr_auc,
                    "roc_auc": res.roc_auc,
                    "mcc": res.mcc,
                    "fpr": res.fpr,
                    "tpr": res.tpr,
                    "training_time_sec": res.training_time_sec,
                    "inference_latency_ms": res.inference_latency_ms,
                    "confusion_matrix": res.confusion_matrix,
                    "pr_curve": res.pr_curve,
                    "roc_curve": res.roc_curve,
                    "before_drift_metrics": res.before_drift_metrics,
                    "after_drift_metrics": res.after_drift_metrics,
                }
            )
    return rows


@router.get("/{experiment_id}")
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    res = db.query(ExperimentResult).filter(ExperimentResult.experiment_id == exp.id).order_by(ExperimentResult.id.desc()).first()
    return {"experiment": exp, "result": res}
