import logging
import sys
from typing import Optional
from sqlalchemy.orm import Session


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("adaptive_fraud_intelligence")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


logger = setup_logging()


def record_audit_log(
    db: Optional[Session],
    actor: str,
    role: str,
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    details: Optional[dict] = None,
) -> None:
    logger.info(
        "AUDIT actor=%s role=%s action=%s resource=%s:%s",
        actor,
        role,
        action,
        resource_type,
        resource_id or "-",
    )
    if db is not None:
        from app.db.models import AuditLog

        entry = AuditLog(
            actor=actor,
            role=role,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            details=details or {},
        )
        db.add(entry)
        db.commit()
