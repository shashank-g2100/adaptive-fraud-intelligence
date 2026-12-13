from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    Index,
)
from sqlalchemy.orm import relationship

from app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    processed_path = Column(String(500), nullable=True)
    raw_csv_gz = Column(LargeBinary, nullable=True)
    processed_csv_gz = Column(LargeBinary, nullable=True)
    file_sha256 = Column(String(64), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    column_count = Column(Integer, nullable=False, default=0)
    fraud_count = Column(Integer, nullable=False, default=0)
    legit_count = Column(Integer, nullable=False, default=0)
    fraud_percentage = Column(Float, nullable=False, default=0.0)
    missing_values_count = Column(Integer, nullable=False, default=0)
    duplicate_rows_count = Column(Integer, nullable=False, default=0)
    has_customer_id = Column(Boolean, nullable=False, default=False)
    is_active = Column(Boolean, nullable=False, default=False)
    preprocessing_status = Column(String(50), nullable=False, default="pending")
    statistics = Column(JSON, nullable=False, default=dict)
    preprocessing_summary = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    transactions = relationship("Transaction", back_populates="dataset", cascade="all, delete-orphan")
    feature_configurations = relationship("FeatureConfiguration", back_populates="dataset", cascade="all, delete-orphan")
    experiments = relationship("Experiment", back_populates="dataset", cascade="all, delete-orphan")


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    tx_external_id = Column(String(80), nullable=False, index=True)
    row_index = Column(Integer, nullable=False)
    time_seconds = Column(Float, nullable=False, index=True)
    amount = Column(Float, nullable=False)
    actual_class = Column(Integer, nullable=True)
    label_confirmed = Column(Boolean, nullable=False, default=False)
    split_partition = Column(String(20), nullable=True, index=True)  # train | val | test
    pca_features = Column(JSON, nullable=False, default=dict)
    temporal_features = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="transactions")
    predictions = relationship("Prediction", back_populates="transaction", cascade="all, delete-orphan")
    investigations = relationship("InvestigationRecord", back_populates="transaction", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_transactions_dataset_time", "dataset_id", "time_seconds"),
    )


class FeatureConfiguration(Base):
    __tablename__ = "feature_configurations"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(150), nullable=False)
    window_sizes = Column(JSON, nullable=False, default=list)  # e.g. [10, 50, 200]
    time_windows_seconds = Column(JSON, nullable=False, default=list)  # e.g. [300, 3600]
    include_time_features = Column(Boolean, nullable=False, default=True)
    include_amount_features = Column(Boolean, nullable=False, default=True)
    include_activity_features = Column(Boolean, nullable=False, default=True)
    include_temporal_behaviour = Column(Boolean, nullable=False, default=True)
    include_contextual_deviations = Column(Boolean, nullable=False, default=True)
    engineered_feature_names = Column(JSON, nullable=False, default=list)
    feature_importance = Column(JSON, nullable=False, default=dict)
    feature_correlations = Column(JSON, nullable=False, default=dict)
    comparison_metrics = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="feature_configurations")


class MLModel(Base):
    __tablename__ = "models"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    algorithm = Column(String(80), nullable=False)  # logistic_regression | random_forest | xgboost | lightgbm | isolation_forest
    description = Column(Text, nullable=True)
    is_active = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    versions = relationship("ModelVersion", back_populates="model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    version_tag = Column(String(64), nullable=False, unique=True)
    artifact_path = Column(String(500), nullable=False)
    artifact_blob = Column(LargeBinary, nullable=True)
    preprocessor_path = Column(String(500), nullable=True)
    feature_mode = Column(String(50), nullable=False, default="temporal_contextual")  # original | temporal_contextual
    imbalance_strategy = Column(String(50), nullable=False, default="class_weighted")
    hyperparameters = Column(JSON, nullable=False, default=dict)
    feature_columns = Column(JSON, nullable=False, default=list)
    metrics = Column(JSON, nullable=False, default=dict)
    training_time_sec = Column(Float, nullable=False, default=0.0)
    avg_inference_latency_ms = Column(Float, nullable=False, default=0.0)
    training_window = Column(String(120), nullable=True)
    is_active = Column(Boolean, nullable=False, default=False)
    acceptance_status = Column(String(50), nullable=False, default="accepted")
    parent_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    model = relationship("MLModel", back_populates="versions")
    predictions = relationship("Prediction", back_populates="model_version", cascade="all, delete-orphan")
    drift_events = relationship("DriftEvent", back_populates="model_version")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True)
    fraud_probability = Column(Float, nullable=False)
    predicted_class = Column(Integer, nullable=False)
    classification_threshold = Column(Float, nullable=False, default=0.50)
    risk_level = Column(String(20), nullable=False, index=True)  # Low | Medium | High | Critical
    prediction_latency_ms = Column(Float, nullable=False)
    shap_values = Column(JSON, nullable=True)
    shap_base_value = Column(Float, nullable=True)
    explanation_summary = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="predictions")
    model_version = relationship("ModelVersion", back_populates="predictions")


class DriftEvent(Base):
    __tablename__ = "drift_events"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    detector_name = Column(String(40), nullable=False)  # ADWIN | DDM | EDDM | KS_PSI
    drift_category = Column(String(40), nullable=False)  # data_drift | concept_drift | performance_degradation
    drift_status = Column(String(40), nullable=False)  # Stable | Warning | Drift Detected | Adaptation in Progress | Adaptation Completed
    severity = Column(String(20), nullable=False, default="medium")  # low | medium | high | critical
    detection_reason = Column(Text, nullable=False)
    affected_metric_or_feature = Column(String(120), nullable=False)
    window_index = Column(Integer, nullable=True)
    metric_before = Column(JSON, nullable=False, default=dict)
    metric_after = Column(JSON, nullable=False, default=dict)
    requires_adaptation = Column(Boolean, nullable=False, default=False)
    labels_available = Column(Boolean, nullable=False, default=False)
    detected_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    model_version = relationship("ModelVersion", back_populates="drift_events")
    adaptation_events = relationship("AdaptationEvent", back_populates="drift_event")


class AdaptationEvent(Base):
    __tablename__ = "adaptation_events"

    id = Column(Integer, primary_key=True, index=True)
    drift_event_id = Column(Integer, ForeignKey("drift_events.id", ondelete="SET NULL"), nullable=True)
    previous_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    new_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    strategy = Column(String(60), nullable=False)  # periodic_retraining | sliding_window | incremental_learning | rollback
    training_window_description = Column(String(200), nullable=True)
    labelled_samples_used = Column(Integer, nullable=False, default=0)
    previous_performance = Column(JSON, nullable=False, default=dict)
    updated_performance = Column(JSON, nullable=False, default=dict)
    acceptance_status = Column(String(40), nullable=False)  # accepted | rejected | pending_labels | rolled_back
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    drift_event = relationship("DriftEvent", back_populates="adaptation_events")


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(200), nullable=False)
    experiment_code = Column(String(40), nullable=True)  # Exp-A | Exp-B | Exp-C | Exp-D | Exp-E | Custom
    algorithm = Column(String(80), nullable=False)
    feature_mode = Column(String(50), nullable=False)
    imbalance_strategy = Column(String(50), nullable=False)
    drift_detector = Column(String(40), nullable=True)
    adaptation_strategy = Column(String(60), nullable=True)
    hyperparameters = Column(JSON, nullable=False, default=dict)
    evaluation_period = Column(String(120), nullable=True)
    status = Column(String(40), nullable=False, default="queued")  # queued | running | completed | failed
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    dataset = relationship("Dataset", back_populates="experiments")
    results = relationship("ExperimentResult", back_populates="experiment", cascade="all, delete-orphan")


class ExperimentResult(Base):
    __tablename__ = "experiment_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    pr_auc = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    mcc = Column(Float, nullable=False)
    fpr = Column(Float, nullable=False)
    tpr = Column(Float, nullable=False)
    confusion_matrix = Column(JSON, nullable=False, default=dict)
    pr_curve = Column(JSON, nullable=False, default=list)
    roc_curve = Column(JSON, nullable=False, default=list)
    training_time_sec = Column(Float, nullable=False)
    inference_latency_ms = Column(Float, nullable=False)
    before_drift_metrics = Column(JSON, nullable=False, default=dict)
    after_drift_metrics = Column(JSON, nullable=False, default=dict)
    ablation_summary = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    experiment = relationship("Experiment", back_populates="results")


class InvestigationRecord(Base):
    __tablename__ = "investigation_records"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id", ondelete="CASCADE"), nullable=False, index=True)
    analyst_name = Column(String(100), nullable=False, default="research_analyst")
    status = Column(String(40), nullable=False)  # Under Investigation | Confirmed Fraud | False Positive | Resolved
    notes = Column(Text, nullable=True)
    is_ground_truth_confirmed = Column(Boolean, nullable=False, default=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="investigations")


class SystemSetting(Base):
    __tablename__ = "system_settings"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(120), unique=True, nullable=False, index=True)
    value = Column(JSON, nullable=False, default=dict)
    description = Column(String(255), nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class ReportRecord(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    report_type = Column(String(40), nullable=False)  # research_pdf | experiment_csv | transaction_pdf
    file_path = Column(String(500), nullable=False)
    file_blob = Column(LargeBinary, nullable=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    actor = Column(String(100), nullable=False)
    role = Column(String(40), nullable=False)
    action = Column(String(120), nullable=False)
    resource_type = Column(String(80), nullable=False)
    resource_id = Column(String(80), nullable=True)
    details = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
