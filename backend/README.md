# Adaptive Fraud Intelligence — FastAPI ML Backend

Production Python FastAPI + ML + SHAP + River concept-drift backend designed for **Render** deployment with **Neon PostgreSQL**.

## Start Command (Render)

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

## Build Command (Render)

```bash
pip install -r requirements.txt
```

## Health Check

- Endpoint: `GET /api/health`
- Verifies FastAPI readiness and executes `SELECT 1` against PostgreSQL (`200 OK` when connected, `503 Service Unavailable` when database is unreachable).

## Required Environment Variables on Render

| Variable | Description |
| :--- | :--- |
| `DATABASE_URL` | Your Neon PostgreSQL connection URI (automatically normalized to `postgresql+psycopg://...`). |
| `ALLOWED_ORIGINS` | Comma-separated frontend origins allowed via CORS (e.g. Google AI Studio preview URLs). |
| `ALLOWED_ORIGIN_REGEX` | Optional regex for preview origins (default: `https://.*\.run\.app`). |
| `PYTHON_VERSION` | `3.11.9` |
| `ENVIRONMENT` | `production` |
| `REQUIRE_AUTH` | `false` (set `true` with `API_ADMIN_KEY` if enforcing `X-API-Key`). |
| `MAX_UPLOAD_MB` | Maximum dataset upload size in MB (default `100`). |

## Persistent Storage on Render

Render web services use an ephemeral local filesystem. Datasets (`raw_csv_gz`, `processed_csv_gz`), trained `.joblib` model bundles (`artifact_blob`), and generated PDF/CSV reports (`file_blob`) are stored permanently in Neon PostgreSQL (`BYTEA`) and hydrated transparently to `/tmp/afi_cache` during runtime.

## Local Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL="postgresql://USER:PASS@NEON_HOST/DB?sslmode=require"
uvicorn main:app --host 0.0.0.0 --port 8000
```

Run tests:

```bash
pytest tests -v
```
