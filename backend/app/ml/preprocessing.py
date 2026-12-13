from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


REQUIRED_CORE_COLUMNS = {"Time", "Amount", "Class"}


@dataclass
class PreprocessingArtifacts:
    scaler: Any
    scaler_type: str
    feature_columns: List[str]
    train_end_idx: int
    val_end_idx: int


def validate_dataset_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    missing_req = REQUIRED_CORE_COLUMNS - set(df.columns)
    if missing_req:
        raise ValueError(
            f"Dataset missing required columns: {sorted(missing_req)}. "
            "Expected European Credit Card schema (Time, V1..V28, Amount, Class)."
        )

    if len(df) < 50:
        raise ValueError("Dataset must contain at least 50 rows for chronological splitting.")

    for col in ["Time", "Amount", "Class"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric.")

    unique_classes = set(df["Class"].dropna().unique().tolist())
    if not unique_classes.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"Column 'Class' must contain only binary values 0 and 1. Found: {sorted(unique_classes)}")

    has_customer_id = any(c.lower() in {"customer_id", "card_id", "account_id"} for c in df.columns)
    pca_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]

    return {
        "has_customer_id": has_customer_id,
        "pca_columns": sorted(pca_cols, key=lambda x: int(x[1:])),
        "numeric_columns": [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])],
    }


def compute_dataset_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    meta = validate_dataset_dataframe(df)
    total = int(len(df))
    fraud_count = int((df["Class"] == 1).sum())
    legit_count = int((df["Class"] == 0).sum())
    missing_total = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    amount_series = df["Amount"].dropna()
    time_series = df["Time"].dropna()

    # Amount histogram bins
    hist_counts, hist_edges = np.histogram(np.log1p(np.clip(amount_series, 0, None)), bins=12)
    amount_histogram = [
        {
            "bin_label": f"{np.expm1(hist_edges[i]):.0f}-{np.expm1(hist_edges[i+1]):.0f}",
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # Time distribution buckets (e.g. 24 chronological buckets)
    n_buckets = min(24, max(4, total // 20))
    df_sorted = df.sort_values("Time", kind="mergesort")
    bucket_indices = np.array_split(np.arange(len(df_sorted)), n_buckets)
    time_distribution = []
    for idx, b_idx in enumerate(bucket_indices):
        sub = df_sorted.iloc[b_idx]
        time_distribution.append(
            {
                "bucket": idx + 1,
                "time_start": round(float(sub["Time"].min()), 2),
                "time_end": round(float(sub["Time"].max()), 2),
                "total": int(len(sub)),
                "fraud": int((sub["Class"] == 1).sum()),
                "legit": int((sub["Class"] == 0).sum()),
            }
        )

    # Top feature correlations with Class (absolute Pearson)
    numeric_cols = [c for c in meta["numeric_columns"] if c != "Class"]
    corr_series = df[numeric_cols].corrwith(df["Class"]).dropna()
    top_corr = [
        {"feature": feat, "correlation": round(float(val), 4)}
        for feat, val in corr_series.reindex(corr_series.abs().sort_values(ascending=False).index).head(15).items()
    ]

    q1, q3 = float(amount_series.quantile(0.25)), float(amount_series.quantile(0.75))
    iqr = q3 - q1
    outlier_count = int(((amount_series < (q1 - 1.5 * iqr)) | (amount_series > (q3 + 1.5 * iqr))).sum())

    return {
        "row_count": total,
        "column_count": int(df.shape[1]),
        "fraud_count": fraud_count,
        "legit_count": legit_count,
        "fraud_percentage": round((fraud_count / total) * 100.0, 4) if total else 0.0,
        "imbalance_ratio": round(legit_count / max(1, fraud_count), 2),
        "missing_values_count": missing_total,
        "duplicate_rows_count": duplicate_count,
        "has_customer_id": meta["has_customer_id"],
        "identity_notice": (
            "Explicit customer identifiers detected."
            if meta["has_customer_id"]
            else "Anonymized PCA dataset (no customer identifiers present). Temporal-contextual features operate on global transaction stream."
        ),
        "amount_stats": {
            "min": round(float(amount_series.min()), 2),
            "max": round(float(amount_series.max()), 2),
            "mean": round(float(amount_series.mean()), 2),
            "median": round(float(amount_series.median()), 2),
            "std": round(float(amount_series.std(ddof=0)), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr_outlier_count": outlier_count,
        },
        "time_stats": {
            "min": round(float(time_series.min()), 2),
            "max": round(float(time_series.max()), 2),
            "duration_hours": round(float(time_series.max() - time_series.min()) / 3600.0, 2),
        },
        "amount_histogram": amount_histogram,
        "time_distribution": time_distribution,
        "top_class_correlations": top_corr,
    }


def chronological_split_and_preprocess(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    scaler_type: str = "robust",
    remove_duplicates: bool = True,
    impute_strategy: str = "median",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, PreprocessingArtifacts, Dict[str, Any]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-4:
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")

    validate_dataset_dataframe(df)
    raw_rows = int(len(df))

    work_df = df.copy()
    duplicates_removed = 0
    if remove_duplicates:
        before = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(work_df)

    # Sort strictly chronologically by Time before any splitting or scaling
    work_df = work_df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    n = len(work_df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = work_df.iloc[:train_end].copy()
    val_df = work_df.iloc[train_end:val_end].copy()
    test_df = work_df.iloc[val_end:].copy()

    # Leakage-free imputation fit ONLY on train_df
    numeric_cols = [c for c in work_df.columns if pd.api.types.is_numeric_dtype(work_df[c]) and c != "Class"]
    missing_imputed = int(work_df[numeric_cols].isna().sum().sum())
    if impute_strategy == "drop":
        train_df = train_df.dropna(subset=numeric_cols + ["Class"]).reset_index(drop=True)
        val_df = val_df.dropna(subset=numeric_cols + ["Class"]).reset_index(drop=True)
        test_df = test_df.dropna(subset=numeric_cols + ["Class"]).reset_index(drop=True)
    else:
        fill_values = (
            train_df[numeric_cols].median()
            if impute_strategy == "median"
            else train_df[numeric_cols].mean()
        )
        train_df[numeric_cols] = train_df[numeric_cols].fillna(fill_values)
        val_df[numeric_cols] = val_df[numeric_cols].fillna(fill_values)
        test_df[numeric_cols] = test_df[numeric_cols].fillna(fill_values)

    # Fit scaler ONLY on training data to prevent data leakage
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = RobustScaler()

    scale_cols = [c for c in ["Time", "Amount"] if c in numeric_cols]
    if scale_cols:
        scaler.fit(train_df[scale_cols])
        train_df[[f"{c}_scaled" for c in scale_cols]] = scaler.transform(train_df[scale_cols])
        val_df[[f"{c}_scaled" for c in scale_cols]] = scaler.transform(val_df[scale_cols])
        test_df[[f"{c}_scaled" for c in scale_cols]] = scaler.transform(test_df[scale_cols])

    train_df["split_partition"] = "train"
    val_df["split_partition"] = "val"
    test_df["split_partition"] = "test"

    artifacts = PreprocessingArtifacts(
        scaler=scaler,
        scaler_type=scaler_type,
        feature_columns=numeric_cols,
        train_end_idx=len(train_df),
        val_end_idx=len(train_df) + len(val_df),
    )

    summary = {
        "raw_rows": raw_rows,
        "processed_rows": int(len(train_df) + len(val_df) + len(test_df)),
        "duplicates_removed": int(duplicates_removed),
        "missing_values_handled": int(missing_imputed),
        "chronological_sorted": True,
        "leakage_checks": {
            "scaler_fit_only_on_train": True,
            "imputer_fit_only_on_train": True,
            "shuffled": False,
        },
        "scaler_type": scaler_type,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "fraud": int((train_df["Class"] == 1).sum()),
                "time_range": [float(train_df["Time"].min()), float(train_df["Time"].max())],
            },
            "val": {
                "rows": int(len(val_df)),
                "fraud": int((val_df["Class"] == 1).sum()),
                "time_range": [float(val_df["Time"].min()), float(val_df["Time"].max())],
            },
            "test": {
                "rows": int(len(test_df)),
                "fraud": int((test_df["Class"] == 1).sum()),
                "time_range": [float(test_df["Time"].min()), float(test_df["Time"].max())],
            },
        },
    }
    return train_df, val_df, test_df, artifacts, summary
