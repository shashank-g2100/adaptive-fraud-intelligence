import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.logging import record_audit_log
from app.core.security import AuthContext, get_current_auth
from app.db.database import get_db
from app.db.models import Dataset, FeatureConfiguration
from app.db.schemas import FeatureEngineeringRequest
from app.ml.feature_engineering import compute_feature_analytics, generate_temporal_contextual_features
from app.ml.preprocessing import chronological_split_and_preprocess
from app.ml.train import train_fraud_model
from app.services.dataset_service import (
    get_active_dataset,
    load_dataset_dataframe,
    populate_dataset_transactions,
    save_processed_dataframe,
)

router = APIRouter(prefix="/api/features", tags=["Feature Engineering"])


class ImbalanceBenchmarkRequest(BaseModel):
    dataset_id: int
    algorithm: str = "logistic_regression"
    feature_mode: str = "temporal_contextual"


@router.post("/generate")
def generate_features(
    req: FeatureEngineeringRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    base_df = load_dataset_dataframe(ds, prefer_processed=True)
    if "split_partition" not in base_df.columns:
        train_df, val_df, test_df, _, summary = chronological_split_and_preprocess(base_df)
        base_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        ds.preprocessing_status = "completed"
        ds.preprocessing_summary = summary

    featured_df, engineered_cols = generate_temporal_contextual_features(
        base_df,
        window_sizes=req.window_sizes,
        time_windows_seconds=req.time_windows_seconds,
        include_time_features=req.include_time_features,
        include_amount_features=req.include_amount_features,
        include_activity_features=req.include_activity_features,
        include_temporal_behaviour=req.include_temporal_behaviour,
        include_contextual_deviations=req.include_contextual_deviations,
    )

    save_processed_dataframe(ds, featured_df)

    train_sub = featured_df[featured_df["split_partition"] == "train"]
    val_sub = featured_df[featured_df["split_partition"] == "val"]
    test_sub = featured_df[featured_df["split_partition"] == "test"]

    analytics = compute_feature_analytics(train_sub, engineered_cols)
    comparison = {}

    if req.run_comparison_benchmark and train_sub["Class"].nunique() > 1 and test_sub["Class"].nunique() > 1:
        orig_res = train_fraud_model(
            train_sub, val_sub, test_sub,
            algorithm="random_forest",
            feature_mode="original",
            imbalance_strategy="class_weighted",
            version_tag=f"bench_orig_ds{ds.id}",
        )
        tc_res = train_fraud_model(
            train_sub, val_sub, test_sub,
            algorithm="random_forest",
            feature_mode="temporal_contextual",
            imbalance_strategy="class_weighted",
            version_tag=f"bench_tc_ds{ds.id}",
        )
        comparison = {
            "before_feature_engineering": {
                k: orig_res["test_metrics"][k]
                for k in ["precision", "recall", "f1_score", "pr_auc", "roc_auc", "mcc", "fpr"]
            },
            "after_feature_engineering": {
                k: tc_res["test_metrics"][k]
                for k in ["precision", "recall", "f1_score", "pr_auc", "roc_auc", "mcc", "fpr"]
            },
        }

    cfg = FeatureConfiguration(
        dataset_id=ds.id,
        name=req.name,
        window_sizes=req.window_sizes,
        time_windows_seconds=req.time_windows_seconds,
        include_time_features=req.include_time_features,
        include_amount_features=req.include_amount_features,
        include_activity_features=req.include_activity_features,
        include_temporal_behaviour=req.include_temporal_behaviour,
        include_contextual_deviations=req.include_contextual_deviations,
        engineered_feature_names=engineered_cols,
        feature_importance=analytics["importance"],
        feature_correlations=analytics["correlations"],
        comparison_metrics=comparison,
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)

    populate_dataset_transactions(db, ds, featured_df)
    record_audit_log(db, auth.actor, auth.role.value, "generate_features", "feature_config", str(cfg.id))

    return {
        "feature_config_id": cfg.id,
        "dataset_id": ds.id,
        "engineered_count": len(engineered_cols),
        "engineered_features": engineered_cols,
        "importance": analytics["importance"],
        "correlations": analytics["correlations"],
        "comparison": comparison,
    }


@router.get("")
def list_feature_configs(dataset_id: int | None = None, db: Session = Depends(get_db)):
    ds = get_active_dataset(db, dataset_id)
    if not ds:
        return []
    return (
        db.query(FeatureConfiguration)
        .filter(FeatureConfiguration.dataset_id == ds.id)
        .order_by(FeatureConfiguration.id.desc())
        .all()
    )


@router.get("/importance")
def get_feature_importance(dataset_id: int | None = None, db: Session = Depends(get_db)):
    ds = get_active_dataset(db, dataset_id)
    if not ds:
        return {"engineered_features": [], "importance": [], "correlations": [], "comparison": {}}
    cfg = (
        db.query(FeatureConfiguration)
        .filter(FeatureConfiguration.dataset_id == ds.id)
        .order_by(FeatureConfiguration.id.desc())
        .first()
    )
    if not cfg:
        return {"engineered_features": [], "importance": [], "correlations": [], "comparison": {}}
    return {
        "config_name": cfg.name,
        "engineered_features": cfg.engineered_feature_names,
        "importance": cfg.feature_importance,
        "correlations": cfg.feature_correlations,
        "comparison": cfg.comparison_metrics,
    }


@router.post("/imbalance-benchmark")
def run_imbalance_benchmark(req: ImbalanceBenchmarkRequest, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = load_dataset_dataframe(ds, prefer_processed=True)
    if "split_partition" not in df.columns:
        tr, va, te, _, _ = chronological_split_and_preprocess(df)
    else:
        tr = df[df["split_partition"] == "train"]
        va = df[df["split_partition"] == "val"]
        te = df[df["split_partition"] == "test"]

    strategies = ["original", "class_weighted", "random_undersampling", "smote", "smote_enn"]
    results = []
    for strat in strategies:
        try:
            out = train_fraud_model(
                tr, va, te,
                algorithm=req.algorithm,
                feature_mode=req.feature_mode,
                imbalance_strategy=strat,
                version_tag=f"imb_{strat}_{ds.id}",
            )
            m = out["test_metrics"]
            results.append(
                {
                    "strategy": strat,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1_score": m["f1_score"],
                    "pr_auc": m["pr_auc"],
                    "mcc": m["mcc"],
                    "fpr": m["fpr"],
                    "training_time_sec": out["training_time_sec"],
                }
            )
        except Exception as exc:
            results.append({"strategy": strat, "error": str(exc)})

    return {"dataset_id": ds.id, "algorithm": req.algorithm, "results": results}
