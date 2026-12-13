from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.logging import record_audit_log
from app.core.security import AuthContext, UserRole, require_role
from app.db.database import get_db
from app.db.models import AuditLog, SystemSetting
from app.db.schemas import SystemSettingUpdate

router = APIRouter(prefix="/api/settings", tags=["Settings"])

DEFAULT_SETTINGS = {
    "risk_thresholds": {"low_max": 0.25, "medium_max": 0.50, "high_max": 0.75},
    "classification_threshold": 0.50,
    "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
    "rolling_windows": [10, 50, 200],
    "time_windows_seconds": [300, 3600],
    "default_drift_detector": "ADWIN",
    "adaptation_criteria": {"min_labelled_samples": 100, "min_pr_auc_improvement": -0.02},
}


@router.get("")
def get_settings(db: Session = Depends(get_db)):
    rows = db.query(SystemSetting).all()
    merged = dict(DEFAULT_SETTINGS)
    for r in rows:
        merged[r.key] = r.value
    return merged


@router.put("")
def update_settings(
    payload: SystemSettingUpdate,
    db: Session = Depends(get_db),
    auth: AuthContext = Depends(require_role(UserRole.ADMIN, UserRole.ANALYST)),
):
    for key, val in payload.settings.items():
        existing = db.query(SystemSetting).filter(SystemSetting.key == key).first()
        if existing:
            existing.value = val
        else:
            db.add(SystemSetting(key=key, value=val))
    db.commit()
    record_audit_log(db, auth.actor, auth.role.value, "update_settings", "system_settings", "global", payload.settings)
    return get_settings(db)


@router.get("/audit-logs")
def get_audit_logs(limit: int = 50, db: Session = Depends(get_db)):
    return db.query(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 200)).all()
