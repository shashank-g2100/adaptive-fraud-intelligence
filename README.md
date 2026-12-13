# Adaptive Fraud Intelligence

**An Adaptive and Explainable Temporal-Contextual Framework for Credit Card Fraud Detection Under Concept Drift**

An end-to-end M.Tech Cybersecurity research platform integrating leakage-free chronological preprocessing, strictly causal temporal-contextual feature engineering, class-imbalance handling, Scikit-learn / XGBoost / LightGBM / Isolation Forest modeling, streaming concept drift monitoring (`river` ADWIN, DDM, EDDM + KS/PSI), gated adaptive retraining & rollback, real `SHAP` explainability, Neon PostgreSQL persistence, and automated PDF/CSV research reporting.

---

## 1. Architecture & Connectivity

- **Frontend (`src/`)**: React 19, TypeScript, Vite, Tailwind CSS v4, Recharts, React Router, and a centralized Axios client (`src/services/api.ts`) configured via `VITE_API_BASE_URL` or the in-app **Settings** page.
- **Backend (`backend/`)**: Standalone deployable Python FastAPI service (`uvicorn main:app --host 0.0.0.0 --port $PORT`) using SQLAlchemy 2.0 + `psycopg` (psycopg3). All ML training, preprocessing, drift detection, adaptive retraining, and SHAP calculations execute strictly on the Python backend.
- **Database (Neon PostgreSQL)**: Connected via `DATABASE_URL`. Dataset CSVs, trained `.joblib` model bundles, and generated PDF/CSV reports are stored permanently in PostgreSQL `BYTEA` columns so Render's ephemeral disk never causes data loss.

---

## 2. Environment Variables

| Scope | Variable | Required | Purpose |
| :--- | :--- | :--- | :--- |
| Frontend | `VITE_API_BASE_URL` | Optional (can set in UI Settings) | Public HTTPS URL of the deployed Render FastAPI backend |
| Backend DB | `DATABASE_URL` | Yes | Neon PostgreSQL connection string (`postgresql://...sslmode=require`) |
| Backend CORS | `ALLOWED_ORIGINS` | Yes | Comma-separated frontend origins allowed by CORS |
| Backend CORS | `ALLOWED_ORIGIN_REGEX` | Optional | Regex matching preview origins (default: `https://.*\.run\.app`) |
| Backend Storage | `STORAGE_ROOT` | Optional | Ephemeral cache path (defaults to `/tmp/afi_cache` on Render) |
| Backend Security | `REQUIRE_AUTH`, `API_ADMIN_KEY` | Optional | Enables `X-API-Key` enforcement when `REQUIRE_AUTH=true` |

---

## 3. Deploying the Standalone Backend on Render + Neon

1. Push the `backend/` folder to a dedicated GitHub repository (or deploy from monorepo using `render.yaml`).
2. Create a **Web Service** in Render (Python runtime):
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/api/health`
3. Add Render Environment Variables:
   - `PYTHON_VERSION`: `3.11.9`
   - `ENVIRONMENT`: `production`
   - `DATABASE_URL`: your Neon PostgreSQL connection string
   - `ALLOWED_ORIGINS`: `https://ais-dev-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app,https://ais-pre-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app`
4. Verify health at `https://<your-render-service>.onrender.com/api/health`.
5. In the frontend app, open **Settings**, enter your Render HTTPS URL, and click **Save & Test Connection**.

---

## 4. Testing (`pytest`)

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests -v
```
