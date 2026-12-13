import gzip
from pathlib import Path
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import record_audit_log
from app.core.security import AuthContext, assert_path_within, get_current_auth
from app.db.database import get_db
from app.db.models import Dataset
from app.db.schemas import PreprocessingRequest
from app.ml.preprocessing import chronological_split_and_preprocess
from app.services.dataset_service import (
    load_dataset_dataframe,
    populate_dataset_transactions,
    save_processed_dataframe,
)

router = APIRouter(prefix="/api/preprocessing", tags=["Preprocessing"])


@router.post("/run")
def run_preprocessing(
    req: PreprocessingRequest,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(get_current_auth),
):
    ds = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    raw_df = load_dataset_dataframe(ds, prefer_processed=False)
    try:
        train_df, val_df, test_df, _, summary = chronological_split_and_preprocess(
            raw_df,
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
            scaler_type=req.scaler_type,
            remove_duplicates=req.remove_duplicates,
            impute_strategy=req.impute_strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    save_processed_dataframe(ds, combined)
    ds.preprocessing_status = "completed"
    ds.preprocessing_summary = summary
    db.commit()
    db.refresh(ds)

    populate_dataset_transactions(db, ds, combined)
    record_audit_log(db, auth.actor, auth.role.value, "run_preprocessing", "dataset", str(ds.id), summary)

    return {"dataset_id": ds.id, "status": "completed", "summary": summary}


@router.get("/status/{dataset_id}")
def get_preprocessing_status(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {
        "dataset_id": ds.id,
        "status": ds.preprocessing_status,
        "summary": ds.preprocessing_summary,
        "processed_available": bool(ds.processed_path or ds.processed_csv_gz),
    }


@router.get("/download/{dataset_id}")
def download_processed_dataset(dataset_id: int, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds or (not ds.processed_path and not ds.processed_csv_gz):
        raise HTTPException(status_code=404, detail="Processed dataset not available.")

    safe_path = assert_path_within(
        settings.DATA_PROCESSED_DIR / f"dataset_{ds.id}_processed.csv",
        settings.DATA_PROCESSED_DIR,
    )
    if safe_path.exists():
        return FileResponse(path=str(safe_path), filename=f"processed_{ds.filename}", media_type="text/csv")

    if ds.processed_csv_gz:
        csv_bytes = gzip.decompress(ds.processed_csv_gz)
        safe_path.write_bytes(csv_bytes)
        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="processed_{Path(ds.filename).name}"'},
        )

    raise HTTPException(status_code=404, detail="Processed dataset not available.")
