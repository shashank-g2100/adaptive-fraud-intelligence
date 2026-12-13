#!/usr/bin/env bash
set -euo pipefail

# Deploy Adaptive Fraud Intelligence Python FastAPI Backend to Google Cloud Run
# Prerequisites:
#   1. gcloud auth login && gcloud config set project YOUR_GCP_PROJECT_ID
#   2. Create a PostgreSQL database (Cloud SQL, Neon, or Supabase) and set DATABASE_URL

REGION="${REGION:-asia-southeast1}"
SERVICE_NAME="${SERVICE_NAME:-adaptive-fraud-api}"

if [[ -z "${DATABASE_URL:-}" ]]; then
  echo "Error: Set DATABASE_URL before running deployment."
  echo "Example: export DATABASE_URL='postgresql+psycopg://user:pass@host:5432/adaptive_fraud_db?sslmode=require'"
  exit 1
fi

gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --dockerfile Dockerfile \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --set-env-vars "ENVIRONMENT=production,DATABASE_URL=${DATABASE_URL},ALLOWED_ORIGINS=https://ais-dev-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app,https://ais-pre-nwfyqxhpx4r6fke5obeufh-231988316721.asia-southeast1.run.app"
