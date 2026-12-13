from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from app.core.config import settings


connect_args = {}
engine_kwargs = {
    "pool_pre_ping": True,
    "future": True,
}

if settings.DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}
else:
    # Neon serverless PostgreSQL recycles idle connections; keep pool healthy
    engine_kwargs["pool_recycle"] = 300
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 10

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    **engine_kwargs,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from sqlalchemy import inspect, text
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # Ensure persistent binary columns exist if tables were created by an earlier version
    inspector = inspect(engine)
    dialect = engine.dialect.name
    bin_type = "BYTEA" if dialect == "postgresql" else "BLOB"
    migrations = [
        ("datasets", "raw_csv_gz"),
        ("datasets", "processed_csv_gz"),
        ("model_versions", "artifact_blob"),
        ("reports", "file_blob"),
    ]
    with engine.begin() as conn:
        for table_name, col_name in migrations:
            if inspector.has_table(table_name):
                existing = {col["name"] for col in inspector.get_columns(table_name)}
                if col_name not in existing:
                    if dialect == "postgresql":
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN IF NOT EXISTS "{col_name}" {bin_type}'))
                    else:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN "{col_name}" {bin_type}'))
