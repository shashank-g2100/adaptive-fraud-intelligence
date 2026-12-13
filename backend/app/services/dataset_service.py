import gzip
import io
from pathlib import Path
from typing import Optional
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import assert_path_within
from app.db.models import Dataset, Transaction
from app.ml.preprocessing import compute_dataset_statistics, validate_dataset_dataframe


def dataframe_to_gzip_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    return buf.getvalue()


def save_processed_dataframe(dataset: Dataset, df: pd.DataFrame) -> str:
    out_path = assert_path_within(
        settings.DATA_PROCESSED_DIR / f"dataset_{dataset.id}_processed.csv",
        settings.DATA_PROCESSED_DIR,
    )
    df.to_csv(out_path, index=False)
    dataset.processed_path = str(out_path)
    dataset.processed_csv_gz = dataframe_to_gzip_bytes(df)
    return str(out_path)


def load_dataset_dataframe(dataset: Dataset, prefer_processed: bool = True) -> pd.DataFrame:
    if prefer_processed:
        if dataset.processed_path and Path(dataset.processed_path).exists():
            safe_path = assert_path_within(Path(dataset.processed_path), settings.DATA_PROCESSED_DIR)
            return pd.read_csv(safe_path)
        if dataset.processed_csv_gz:
            raw_bytes = gzip.decompress(dataset.processed_csv_gz)
            df = pd.read_csv(io.BytesIO(raw_bytes))
            out_path = assert_path_within(
                settings.DATA_PROCESSED_DIR / f"dataset_{dataset.id}_processed.csv",
                settings.DATA_PROCESSED_DIR,
            )
            df.to_csv(out_path, index=False)
            return df

    if dataset.file_path and Path(dataset.file_path).exists():
        safe_path = assert_path_within(Path(dataset.file_path), settings.DATA_RAW_DIR)
        return pd.read_csv(safe_path)

    if dataset.raw_csv_gz:
        raw_bytes = gzip.decompress(dataset.raw_csv_gz)
        df = pd.read_csv(io.BytesIO(raw_bytes))
        cache_path = assert_path_within(
            settings.DATA_RAW_DIR / f"dataset_{dataset.id}_{Path(dataset.filename).name}",
            settings.DATA_RAW_DIR,
        )
        df.to_csv(cache_path, index=False)
        return df

    raise FileNotFoundError(f"Dataset {dataset.id} data is unavailable on disk and in database storage.")


def populate_dataset_transactions(
    db: Session,
    dataset: Dataset,
    df: pd.DataFrame,
    max_db_rows: int = 15000,
) -> int:
    """
    Populates Transaction records for interactive investigation and scoring.
    For large datasets (e.g., 284,807 European Credit Card transactions), retains ALL fraud
    records plus an evenly spaced chronological sample of legitimate transactions in PostgreSQL
    while persisting 100% of rows in compressed PostgreSQL storage for full ML training & evaluation.
    """
    db.query(Transaction).filter(Transaction.dataset_id == dataset.id).delete()
    work = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    if len(work) > max_db_rows:
        fraud_df = work[work["Class"] == 1]
        legit_df = work[work["Class"] == 0]
        target_legit = max(100, max_db_rows - len(fraud_df))
        step = max(1, len(legit_df) // target_legit)
        sampled_legit = legit_df.iloc[::step].head(target_legit)
        indexed = pd.concat([fraud_df, sampled_legit]).sort_values("Time", kind="mergesort")
    else:
        indexed = work

    pca_cols = [c for c in indexed.columns if c.startswith("V") and c[1:].isdigit()]
    tc_cols = [c for c in indexed.columns if c.startswith("tc_")]

    mappings = []
    for idx, row in indexed.iterrows():
        pca_dict = {c: round(float(row[c]), 6) for c in pca_cols}
        tc_dict = {c: round(float(row[c]), 6) for c in tc_cols}
        mappings.append(
            {
                "dataset_id": dataset.id,
                "tx_external_id": f"TX-{dataset.id}-{int(idx):06d}",
                "row_index": int(idx),
                "time_seconds": float(row["Time"]),
                "amount": float(row["Amount"]),
                "actual_class": int(row["Class"]) if pd.notna(row["Class"]) else None,
                "label_confirmed": True,
                "split_partition": str(row["split_partition"]) if "split_partition" in indexed.columns and pd.notna(row["split_partition"]) else None,
                "pca_features": pca_dict,
                "temporal_features": tc_dict,
            }
        )

    if mappings:
        db.bulk_insert_mappings(Transaction, mappings)
    db.commit()
    return len(mappings)


def get_active_dataset(db: Session, dataset_id: Optional[int] = None) -> Optional[Dataset]:
    if dataset_id is not None:
        return db.query(Dataset).filter(Dataset.id == dataset_id).first()
    active = db.query(Dataset).filter(Dataset.is_active == True).order_by(Dataset.id.desc()).first()  # noqa: E712
    if active:
        return active
    return db.query(Dataset).order_by(Dataset.id.desc()).first()


def register_dataset_from_path(
    db: Session,
    name: str,
    filename: str,
    file_path: Path,
    file_sha256: str,
    activate: bool = True,
) -> Dataset:
    df = pd.read_csv(file_path)
    meta = validate_dataset_dataframe(df)
    stats = compute_dataset_statistics(df)
    compressed_raw = gzip.compress(file_path.read_bytes())

    if activate:
        db.query(Dataset).update({"is_active": False})

    dataset = Dataset(
        name=name,
        filename=filename,
        file_path=str(file_path),
        raw_csv_gz=compressed_raw,
        file_sha256=file_sha256,
        row_count=stats["row_count"],
        column_count=stats["column_count"],
        fraud_count=stats["fraud_count"],
        legit_count=stats["legit_count"],
        fraud_percentage=stats["fraud_percentage"],
        missing_values_count=stats["missing_values_count"],
        duplicate_rows_count=stats["duplicate_rows_count"],
        has_customer_id=meta["has_customer_id"],
        is_active=activate,
        preprocessing_status="raw_uploaded",
        statistics=stats,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    populate_dataset_transactions(db, dataset, df)
    return dataset
