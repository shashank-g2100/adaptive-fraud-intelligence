import hashlib
import hmac
import re
from enum import Enum
from pathlib import Path
from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from pydantic import BaseModel

from app.core.config import settings


class UserRole(str, Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


class AuthContext(BaseModel):
    actor: str
    role: UserRole


FORBIDDEN_PCI_COLUMNS = {
    "card_number",
    "pan",
    "cc_num",
    "cvv",
    "cvc",
    "card_pin",
    "pin",
    "expiry",
    "exp_date",
    "ssn",
}


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv dataset files are permitted.",
        )
    return cleaned


def assert_path_within(target: Path, allowed_root: Path) -> Path:
    resolved_target = target.resolve()
    resolved_root = allowed_root.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid filesystem path outside permitted workspace.",
        )
    return resolved_target


def validate_no_sensitive_pci_columns(columns: list[str]) -> None:
    lowered = {c.strip().lower() for c in columns}
    flagged = lowered.intersection(FORBIDDEN_PCI_COLUMNS)
    if flagged:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Rejected upload: sensitive payment card / PII columns detected ({sorted(flagged)}). "
                "Do not upload raw PAN, CVV, PIN, or expiry fields."
            ),
        )


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_current_auth(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
    x_actor: Optional[str] = Header(default=None, alias="X-Actor"),
) -> AuthContext:
    """
    Authentication & RBAC context dependency.
    - When REQUIRE_AUTH=true, requires X-API-Key matching settings.API_ADMIN_KEY.
    - In research/local preview mode (REQUIRE_AUTH=false), defaults to an analyst/admin
      research context unless overridden, while still protecting sensitive mutations via RBAC checks.
    """
    if settings.REQUIRE_AUTH:
        if not settings.API_ADMIN_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server authentication is enabled but API_ADMIN_KEY is not configured.",
            )
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.API_ADMIN_KEY):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key credential.",
            )

    role = UserRole.ADMIN
    if x_user_role:
        try:
            role = UserRole(x_user_role.lower())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid role '{x_user_role}'. Allowed: admin, analyst, viewer.",
            )

    actor = (x_actor or "research_analyst").strip()[:80]
    return AuthContext(actor=actor, role=role)


def require_role(*allowed_roles: UserRole):
    def _checker(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if auth.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Action requires role in {[r.value for r in allowed_roles]}.",
            )
        return auth

    return _checker
