#!/usr/bin/env bash
# Deploy Face + Speech AI API to Google Cloud Run (free-tier friendly).
set -euo pipefail
cd "$(dirname "$0")/../.."

REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-face-speech-ai-api}"

ENV_VARS="WHISPER_MODEL=small,WHISPER_DEVICE=cpu,FACE_DB_PATH=/tmp/faces.db"
if [ -n "${API_KEY:-}" ]; then
  ENV_VARS="$ENV_VARS,API_KEY=$API_KEY"
else
  echo "WARNING: API_KEY is not set - the service will be a public open API."
  echo "Set one first:  export API_KEY=\$(openssl rand -hex 24)"
fi

gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --timeout 300 \
  --concurrency 4 \
  --min-instances 0 \
  --max-instances 2 \
  --set-env-vars "$ENV_VARS"
