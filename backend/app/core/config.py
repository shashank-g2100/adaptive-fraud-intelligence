import os
import secrets
from pathlib import Path
from typing import List
from urllib.parse import quote_plus
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]


def _default_storage_root() -> Path:
    """
    Cache/working directory for transient file processing.
    Permanent dataset CSVs, trained model bundles, and generated reports are persisted
    in PostgreSQL (and/or a mounted persistent disk if STORAGE_ROOT is configured).
    """
    env_root = os.getenv("STORAGE_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    if os.getenv("RENDER") or os.getenv("K_SERVICE"):
        return Path("/tmp/afi_cache")
    return BACKEND_ROOT / "storage"


def normalize_database_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    elif url.startswith("postgresql+psycopg2://"):
        url = "postgresql+psycopg://" + url[len("postgresql+psycopg2://"):]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env") if (BACKEND_ROOT / ".env").exists() else str(WORKSPACE_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Adaptive Fraud Intelligence API"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "production" if os.getenv("RENDER") else "development")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # Database: Reads DATABASE_URL securely from environment variables.
    # Optional POSTGRES_* variables are supported if DATABASE_URL is omitted.
    DATABASE_URL: str = ""
    POSTGRES_USER: str = ""
    POSTGRES_PASSWORD: str = ""
    POSTGRES_HOST: str = ""
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = ""
    POSTGRES_SSLMODE: str = "require"

    # Security & RBAC
    SECRET_KEY: str = os.getenv("SECRET_KEY", secrets.token_hex(32))
    API_ADMIN_KEY: str = os.getenv("API_ADMIN_KEY", "")
    REQUIRE_AUTH: bool = os.getenv("REQUIRE_AUTH", "false").lower() == "true"

    # CORS configured via ALLOWED_ORIGINS (comma-separated) and optional regex
    ALLOWED_ORIGINS: str = (
        "https://ais-dev-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app,"
        "https://ais-pre-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app"
    )
    ALLOWED_ORIGIN_REGEX: str = r"https://.*\.run\.app"

    # Working storage cache & upload limits
    STORAGE_ROOT: Path = _default_storage_root()
    DATA_RAW_DIR: Path = _default_storage_root() / "data" / "raw"
    DATA_PROCESSED_DIR: Path = _default_storage_root() / "data" / "processed"
    MODELS_SAVED_DIR: Path = _default_storage_root() / "models" / "saved"
    MODELS_VERSIONS_DIR: Path = _default_storage_root() / "models" / "versions"
    REPORTS_DIR: Path = _default_storage_root() / "reports"
    EXPERIMENTS_DIR: Path = _default_storage_root() / "experiments"
    MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "100"))

    # Default ML & Risk Thresholds
    DEFAULT_TRAIN_RATIO: float = 0.70
    DEFAULT_VAL_RATIO: float = 0.15
    DEFAULT_TEST_RATIO: float = 0.15
    RISK_LOW_MAX: float = 0.25
    RISK_MEDIUM_MAX: float = 0.50
    RISK_HIGH_MAX: float = 0.75
    CLASSIFICATION_THRESHOLD: float = 0.50

    @model_validator(mode="after")
    def assemble_database_and_paths(self) -> "Settings":
        if self.DATABASE_URL.strip():
            self.DATABASE_URL = normalize_database_url(self.DATABASE_URL)
        elif self.POSTGRES_HOST.strip() and self.POSTGRES_DB.strip() and self.POSTGRES_USER.strip():
            user = quote_plus(self.POSTGRES_USER.strip())
            pwd = quote_plus(self.POSTGRES_PASSWORD)
            self.DATABASE_URL = (
                f"postgresql+psycopg://{user}:{pwd}@"
                f"{self.POSTGRES_HOST.strip()}:{self.POSTGRES_PORT}/{self.POSTGRES_DB.strip()}"
                f"?sslmode={self.POSTGRES_SSLMODE}"
            )
        else:
            # Local fallback only when no DATABASE_URL or PostgreSQL env vars are configured
            self.DATABASE_URL = f"sqlite:///{(self.STORAGE_ROOT / 'local_dev.db').as_posix()}"

        root = self.STORAGE_ROOT
        self.DATA_RAW_DIR = root / "data" / "raw"
        self.DATA_PROCESSED_DIR = root / "data" / "processed"
        self.MODELS_SAVED_DIR = root / "models" / "saved"
        self.MODELS_VERSIONS_DIR = root / "models" / "versions"
        self.REPORTS_DIR = root / "reports"
        self.EXPERIMENTS_DIR = root / "experiments"
        return self

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        for path in [
            self.DATA_RAW_DIR,
            self.DATA_PROCESSED_DIR,
            self.MODELS_SAVED_DIR,
            self.MODELS_VERSIONS_DIR,
            self.REPORTS_DIR,
            self.EXPERIMENTS_DIR,
        ]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
