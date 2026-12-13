from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    filename: str
    row_count: int
    column_count: int
    fraud_count: int
    legit_count: int
    fraud_percentage: float
    missing_values_count: int
    duplicate_rows_count: int
    has_customer_id: bool
    is_active: bool
    preprocessing_status: str
    statistics: Dict[str, Any]
    preprocessing_summary: Dict[str, Any]
    created_at: datetime


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    dataset_id: Optional[int] = None
    version_tag: str
    feature_mode: str
    imbalance_strategy: str
    hyperparameters: Dict[str, Any]
    feature_columns: List[str]
    metrics: Dict[str, Any]
    training_time_sec: float
    avg_inference_latency_ms: float
    training_window: Optional[str] = None
    is_active: bool
    acceptance_status: str
    parent_version_id: Optional[int] = None
    created_at: datetime


class ReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    report_type: str
    file_path: str
    experiment_id: Optional[int] = None
    transaction_id: Optional[int] = None
    created_at: datetime


class PreprocessingRequest(BaseModel):
    dataset_id: int
    train_ratio: float = Field(default=0.70, ge=0.50, le=0.85)
    val_ratio: float = Field(default=0.15, ge=0.05, le=0.30)
    test_ratio: float = Field(default=0.15, ge=0.05, le=0.30)
    scaler_type: str = Field(default="robust", pattern="^(standard|robust|minmax)$")
    remove_duplicates: bool = True
    impute_strategy: str = Field(default="median", pattern="^(median|mean|drop)$")


class FeatureEngineeringRequest(BaseModel):
    dataset_id: int
    name: str = Field(default="Temporal-Contextual v1", max_length=150)
    window_sizes: List[int] = Field(default=[10, 50, 200])
    time_windows_seconds: List[int] = Field(default=[300, 3600])
    include_time_features: bool = True
    include_amount_features: bool = True
    include_activity_features: bool = True
    include_temporal_behaviour: bool = True
    include_contextual_deviations: bool = True
    run_comparison_benchmark: bool = True


class TrainModelRequest(BaseModel):
    dataset_id: int
    model_name: str = Field(default="Fraud Classifier", max_length=120)
    algorithm: str = Field(
        default="xgboost",
        pattern="^(logistic_regression|random_forest|xgboost|lightgbm|isolation_forest)$",
    )
    feature_mode: str = Field(
        default="temporal_contextual",
        pattern="^(original|temporal_contextual)$",
    )
    imbalance_strategy: str = Field(
        default="class_weighted",
        pattern="^(original|class_weighted|random_undersampling|smote|smote_enn)$",
    )
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    classification_threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    activate: bool = True


class TransactionPredictRequest(BaseModel):
    model_version_id: Optional[int] = None
    time_seconds: float = Field(..., ge=0.0)
    amount: float = Field(..., ge=0.0)
    features: Dict[str, float] = Field(default_factory=dict)
    transaction_id: Optional[int] = None


class InvestigationUpdateRequest(BaseModel):
    status: str = Field(
        ...,
        pattern="^(Under Investigation|Confirmed Fraud|False Positive|Resolved)$",
    )
    notes: Optional[str] = Field(default=None, max_length=2000)
    analyst_name: str = Field(default="research_analyst", max_length=100)
    confirm_ground_truth: bool = False


class DriftMonitorRequest(BaseModel):
    dataset_id: int
    model_version_id: Optional[int] = None
    detector_name: str = Field(default="ADWIN", pattern="^(ADWIN|DDM|EDDM)$")
    window_size: int = Field(default=500, ge=50, le=10000)
    labels_available: bool = True
    simulate_concept_drift: bool = False
    drift_magnitude: float = Field(default=1.5, ge=0.2, le=5.0)


class AdaptationTriggerRequest(BaseModel):
    dataset_id: int
    drift_event_id: Optional[int] = None
    strategy: str = Field(
        default="sliding_window",
        pattern="^(periodic_retraining|sliding_window|incremental_learning)$",
    )
    sliding_window_rows: int = Field(default=10000, ge=200, le=150000)
    min_labelled_samples: int = Field(default=100, ge=20, le=10000)
    min_pr_auc_improvement: float = Field(default=-0.02, ge=-0.20, le=0.50)
    labels_available: bool = True


class RollbackRequest(BaseModel):
    target_version_id: int
    reason: str = Field(default="Manual rollback via Adaptive Model Management", max_length=500)


class ShapExplainRequest(BaseModel):
    transaction_id: int
    model_version_id: Optional[int] = None


class ExperimentRunRequest(BaseModel):
    dataset_id: int
    name: str = Field(..., min_length=2, max_length=200)
    experiment_code: str = Field(default="Custom", max_length=40)
    algorithm: str = Field(
        default="xgboost",
        pattern="^(logistic_regression|random_forest|xgboost|lightgbm|isolation_forest)$",
    )
    feature_mode: str = Field(default="temporal_contextual", pattern="^(original|temporal_contextual)$")
    imbalance_strategy: str = Field(
        default="class_weighted",
        pattern="^(original|class_weighted|random_undersampling|smote|smote_enn)$",
    )
    drift_detector: Optional[str] = Field(default="ADWIN", pattern="^(ADWIN|DDM|EDDM)$")
    adaptation_strategy: Optional[str] = Field(
        default="sliding_window",
        pattern="^(none|periodic_retraining|sliding_window|incremental_learning)$",
    )
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)


class ReportGenerateRequest(BaseModel):
    report_type: str = Field(
        default="research_pdf",
        pattern="^(research_pdf|experiment_csv|transaction_pdf)$",
    )
    title: Optional[str] = Field(default=None, max_length=200)
    experiment_id: Optional[int] = None
    transaction_id: Optional[int] = None


class SystemSettingUpdate(BaseModel):
    settings: Dict[str, Any]
