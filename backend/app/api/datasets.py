import io
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from sqlalchemy.orm import Session, defer

from app.core.config import settings
from app.core.logging import record_audit_log
from app.core.security import (
    AuthContext,
    UserRole,
    assert_path_within,
    compute_file_sha256,
    get_current_auth,
    require_role,
    sanitize_filename,
    validate_no_sensitive_pci_columns,
)
from app.db.database import get_db
from app.db.models import Dataset
from app.db.schemas import DatasetOut
from app.services.dataset_service import load_dataset_dataframe, register_dataset_from_path

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


@router.get("/template")
def download_sample_template():
    """Generates a downloadable European-schema CSV template (no customer PII)."""
    rng = np.random.default_rng(42)
    n = 300
    times = np.sort(rng.uniform(0, 172800, size=n)).round(1)
    amounts = np.round(np.exp(rng.normal(3.2, 1.3, size=n)), 2)
    labels = (rng.random(n) < 0.04).astype(int)

    data = {"Time": times}
    for i in range(1, 29):
        col_vals = rng.normal(0, 1.0, size=n)
        if i in {4, 11, 14, 17}:
            col_vals = col_vals + labels * rng.choice([-2.8, 2.8])
        data[f"V{i}"] = np.round(col_vals, 6)
    data["Amount"] = amounts
    data["Class"] = labels

    buf = io.StringIO()
    pd.DataFrame(data).to_csv(buf, index=False)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=creditcard_template.csv"},
    )


@router.post("/upload", status_code=status.HTTP_201_CREATED, response_model=DatasetOut)
async def upload_dataset(
    file: UploadFile = File(...),
    name: Optional[str] = Form(default=None),
    activate: bool = Form(default=True),
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = sanitize_filename(file.filename)
    dest_path = assert_path_within(settings.DATA_RAW_DIR / safe_name, settings.DATA_RAW_DIR)

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(dest_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
                    )
                out_f.write(chunk)

        header_df = pd.read_csv(dest_path, nrows=5)
        validate_no_sensitive_pci_columns(list(header_df.columns))

        sha = compute_file_sha256(dest_path)
        dataset = register_dataset_from_path(
            db=db,
            name=(name or Path(safe_name).stem)[:200],
            filename=safe_name,
            file_path=dest_path,
            file_sha256=sha,
            activate=activate,
        )
        record_audit_log(db, auth.actor, auth.role.value, "upload_dataset", "dataset", str(dataset.id), {"filename": safe_name})
        return dataset
    except HTTPException:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Dataset processing failed: {exc}")


@router.get("", response_model=List[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    return (
        db.query(Dataset)
        .options(defer(Dataset.raw_csv_gz), defer(Dataset.processed_csv_gz))
        .order_by(Dataset.id.desc())
        .all()
    )


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = (
        db.query(Dataset)
        .options(defer(Dataset.raw_csv_gz), defer(Dataset.processed_csv_gz))
        .filter(Dataset.id == dataset_id)
        .first()
    )
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return ds


@router.get("/{dataset_id}/statistics")
def get_dataset_statistics(dataset_id: int, db: Session = Depends(get_db)):
    ds = (
        db.query(Dataset)
        .options(defer(Dataset.raw_csv_gz), defer(Dataset.processed_csv_gz))
        .filter(Dataset.id == dataset_id)
        .first()
    )
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"dataset_id": ds.id, "name": ds.name, "statistics": ds.statistics}


@router.get("/{dataset_id}/preview")
def preview_dataset(dataset_id: int, limit: int = 25, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    df = load_dataset_dataframe(ds, prefer_processed=False)
    rows = df.head(min(limit, 100)).fillna(0).to_dict(orient="records")
    return {"columns": list(df.columns), "rows": rows}


@router.post("/{dataset_id}/activate")
def activate_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    db.query(Dataset).update({"is_active": False})
    ds.is_active = True
    db.commit()
    record_audit_log(db, auth.actor, auth.role.value, "activate_dataset", "dataset", str(ds.id))
    return {"status": "activated", "dataset_id": ds.id}


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN)),
):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    for p_str in [ds.file_path, ds.processed_path]:
        if p_str:
            p = Path(p_str)
            if p.exists():
                p.unlink(missing_ok=True)
    db.delete(ds)
    db.commit()
    record_audit_log(db, auth.actor, auth.role.value, "delete_dataset", "dataset", str(dataset_id))
    return {"status": "deleted", "dataset_id": dataset_id}
