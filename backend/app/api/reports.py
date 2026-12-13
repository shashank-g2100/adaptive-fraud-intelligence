from pathlib import Path
from typing import List
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session, defer

from app.core.config import settings
from app.core.security import assert_path_within
from app.db.database import get_db
from app.db.models import ReportRecord
from app.db.schemas import ReportGenerateRequest, ReportOut
from app.services.report_service import (
    generate_experiments_csv_report,
    generate_research_pdf_report,
    generate_transaction_pdf_report,
)

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.post("/generate", response_model=ReportOut)
def generate_report(req: ReportGenerateRequest, db: Session = Depends(get_db)):
    if req.report_type == "experiment_csv":
        rec = generate_experiments_csv_report(db, title=req.title)
    elif req.report_type == "transaction_pdf":
        if not req.transaction_id:
            raise HTTPException(status_code=400, detail="transaction_id is required for transaction_pdf report.")
        try:
            rec = generate_transaction_pdf_report(db, req.transaction_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
    else:
        rec = generate_research_pdf_report(db, title=req.title, experiment_id=req.experiment_id)
    return rec


@router.get("", response_model=List[ReportOut])
def list_reports(db: Session = Depends(get_db)):
    return (
        db.query(ReportRecord)
        .options(defer(ReportRecord.file_blob))
        .order_by(ReportRecord.id.desc())
        .all()
    )


@router.get("/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db)):
    rec = db.query(ReportRecord).filter(ReportRecord.id == report_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Report not found.")

    filename = Path(rec.file_path).name
    media_type = "text/csv" if filename.lower().endswith(".csv") else "application/pdf"
    safe_path = assert_path_within(settings.REPORTS_DIR / filename, settings.REPORTS_DIR)

    if safe_path.exists():
        return FileResponse(path=str(safe_path), filename=filename, media_type=media_type)

    if rec.file_blob:
        safe_path.write_bytes(rec.file_blob)
        return Response(
            content=rec.file_blob,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    raise HTTPException(status_code=404, detail="Report file unavailable.")
