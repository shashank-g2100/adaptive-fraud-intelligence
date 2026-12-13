from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api import (
    adaptation,
    dashboard,
    datasets,
    drift,
    experiments,
    explainability,
    features,
    models,
    preprocessing,
    reports,
    settings as settings_api,
    transactions,
)
from app.core.config import settings
from app.core.logging import logger
from app.db.database import engine, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)...", settings.APP_NAME, settings.ENVIRONMENT)
    settings.ensure_directories()
    try:
        init_db()
        logger.info("PostgreSQL/database schema initialized (dialect=%s).", engine.dialect.name)
    except Exception as exc:
        logger.exception("Database initialization failed at startup: %s", exc)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An Adaptive and Explainable Temporal-Contextual Framework for Credit Card Fraud Detection "
        "Under Concept Drift."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX or None,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-User-Role", "X-Actor"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Validation error on %s %s: %s", request.method, request.url.path, exc.errors())
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Request validation failed.", "errors": exc.errors()},
    )


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    logger.exception("Database error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database operation failed. Verify PostgreSQL connectivity and schema."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error occurred."},
    )


for router_module in [
    dashboard,
    datasets,
    preprocessing,
    features,
    models,
    transactions,
    drift,
    adaptation,
    explainability,
    experiments,
    reports,
    settings_api,
]:
    app.include_router(router_module.router)


def _health_payload() -> tuple[dict, int]:
    db_status = "connected"
    db_error = None
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.error("Health check database ping failed: %s", exc)
        db_status = "error"
        db_error = "PostgreSQL connection unavailable."

    payload = {
        "status": "healthy" if db_status == "connected" else "degraded",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "database_status": db_status,
        "database_dialect": engine.dialect.name,
        "database_error": db_error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    code = status.HTTP_200_OK if db_status == "connected" else status.HTTP_503_SERVICE_UNAVAILABLE
    return payload, code


@app.get("/", tags=["Health"])
def root_info():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health", tags=["Health"])
def api_health_check():
    payload, code = _health_payload()
    return JSONResponse(status_code=code, content=payload)


@app.get("/health", tags=["Health"])
def health_check():
    payload, code = _health_payload()
    return JSONResponse(status_code=code, content=payload)
