"""
Root FastAPI entry point for Render and standard Uvicorn deployments:
    uvicorn main:app --host 0.0.0.0 --port $PORT
"""
from app.main import app  # noqa: F401
