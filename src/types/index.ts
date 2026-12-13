export interface Dataset {
  id: number;
  name: string;
  filename: string;
  row_count: number;
  column_count: number;
  fraud_count: number;
  legit_count: number;
  fraud_percentage: number;
  missing_values_count: number;
  duplicate_rows_count: number;
  has_customer_id: boolean;
  is_active: boolean;
  preprocessing_status: string;
  statistics: DatasetStatistics;
  preprocessing_summary: Record<string, any>;
  created_at: string;
}

export interface DatasetStatistics {
  row_count: number;
  column_count: number;
  fraud_count: number;
  legit_count: number;
  fraud_percentage: number;
  imbalance_ratio: number;
  missing_values_count: number;
  duplicate_rows_count: number;
  has_customer_id: boolean;
  identity_notice: string;
  amount_stats: {
    min: number;
    max: number;
    mean: number;
    median: number;
    std: number;
    q1: number;
    q3: number;
    iqr_outlier_count: number;
  };
  time_stats: {
    min: number;
    max: number;
    duration_hours: number;
  };
  amount_histogram: Array<{ bin_label: string; count: number }>;
  time_distribution: Array<{
    bucket: number;
    time_start: number;
    time_end: number;
    total: number;
    fraud: number;
    legit: number;
  }>;
  top_class_correlations: Array<{ feature: string; correlation: number }>;
}

export interface DashboardOverview {
  has_dataset: boolean;
  dataset_id?: number;
  dataset_name?: string;
  total_transactions: number;
  fraud_detected: number;
  legitimate_transactions: number;
  fraud_detection_rate: number;
  precision: number;
  recall: number;
  pr_auc: number;
  false_positive_rate: number;
  drift_events_count: number;
  current_model_version: string;
  current_model_algorithm: string;
  risk_distribution: Array<{ level: string; count: number }>;
  amount_histogram: Array<{ bin_label: string; count: number }>;
  recent_alerts: Array<{
    transaction_id: number;
    tx_external_id: string;
    time_seconds: number;
    amount: number;
    fraud_probability: number | null;
    predicted_class: number | null;
    actual_class: number | null;
    risk_level: string;
    model_version: string;
  }>;
}

export interface TransactionRow {
  id: number;
  tx_external_id: string;
  time_seconds: number;
  amount: number;
  actual_class: number | null;
  predicted_class: number | null;
  fraud_probability: number | null;
  risk_level: string | null;
  model_version: string | null;
  prediction_latency_ms: number | null;
  investigation_status: string;
  split_partition: string | null;
}

export interface ModelVersionItem {
  id: number;
  model_id: number;
  model_name: string;
  algorithm: string;
  dataset_id: number | null;
  version_tag: string;
  feature_mode: string;
  imbalance_strategy: string;
  hyperparameters: Record<string, any>;
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1_score?: number;
    pr_auc?: number;
    roc_auc?: number;
    mcc?: number;
    fpr?: number;
    tpr?: number;
    confusion_matrix?: { tn: number; fp: number; fn: number; tp: number };
    pr_curve?: Array<{ recall: number; precision: number }>;
    roc_curve?: Array<{ fpr: number; tpr: number }>;
  };
  training_time_sec: number;
  avg_inference_latency_ms: number;
  training_window: string | null;
  is_active: boolean;
  acceptance_status: string;
  parent_version_id: number | null;
  created_at: string;
}

export interface DriftEventItem {
  id: number;
  dataset_id: number | null;
  model_version_id: number | null;
  detector_name: string;
  drift_category: string;
  drift_status: string;
  severity: string;
  detection_reason: string;
  affected_metric_or_feature: string;
  window_index: number | null;
  metric_before: Record<string, any>;
  metric_after: Record<string, any>;
  requires_adaptation: boolean;
  labels_available: boolean;
  detected_at: string;
}

export interface AdaptationEventItem {
  id: number;
  drift_event_id: number | null;
  previous_version_id: number | null;
  previous_version_tag: string | null;
  new_version_id: number | null;
  new_version_tag: string | null;
  strategy: string;
  training_window_description: string | null;
  labelled_samples_used: number;
  previous_performance: Record<string, any>;
  updated_performance: Record<string, any>;
  acceptance_status: string;
  notes: string | null;
  created_at: string;
}

export interface ShapContribution {
  feature: string;
  feature_value: number;
  shap_value: number;
  abs_shap: number;
  direction: string;
}

export interface ExperimentComparisonRow {
  id: number;
  code: string;
  name: string;
  algorithm: string;
  feature_mode: string;
  imbalance_strategy: string;
  drift_detector: string | null;
  adaptation_strategy: string | null;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  pr_auc: number;
  roc_auc: number;
  mcc: number;
  fpr: number;
  tpr: number;
  training_time_sec: number;
  inference_latency_ms: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  pr_curve: Array<{ recall: number; precision: number }>;
  roc_curve: Array<{ fpr: number; tpr: number }>;
  before_drift_metrics: Record<string, number>;
  after_drift_metrics: Record<string, number>;
}

export interface ReportItem {
  id: number;
  title: string;
  report_type: string;
  file_path: string;
  experiment_id: number | null;
  transaction_id: number | null;
  created_at: string;
}
