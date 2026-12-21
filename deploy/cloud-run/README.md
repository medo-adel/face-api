# Google Cloud Run deployment (speech + face, full stack)

Cloud Run runs the same root Dockerfile. It injects `PORT` (8080) and the
container already binds `0.0.0.0:${PORT}`, so no code change is needed.

## Prerequisites

- A Google Cloud project with billing enabled (a card is required even for
  the free tier; usage past the free allowance is billed).
- `gcloud` CLI authenticated: `gcloud auth login` and
  `gcloud config set project <PROJECT_ID>`.

## Deploy

```bash
bash deploy/cloud-run/deploy.sh
```

Settings chosen for this workload:

- `--memory 4Gi --cpu 2`: Whisper small + Piper + OpenCV need well over
  512MB; 4Gi leaves comfortable headroom.
- `--timeout 300`: long audio transcription.
- `--concurrency 4 --max-instances 2`: caps cost and protects the shared
  in-process models; raise later if traffic needs it.
- `--min-instances 0`: scale to zero, so idle time is free (first request
  after idle pays a cold start while models load).
- Region `us-central1`: Cloud Run free-tier pricing applies there.
- `API_KEY` is passed from your shell environment if set; set it before
  deploying so the public URL is not an open API:
  `export API_KEY=$(openssl rand -hex 24)`.

## Free tier and cost guardrails

Request-based free allowance per month: 180,000 vCPU-seconds,
360,000 GiB-seconds, 2M requests. At 2 vCPU / 4Gi that is roughly
25 hours of busy container time per month. Set a budget alert in
Billing, and keep `--max-instances` low: budget alerts notify, they do
not stop billing.

## Notes

- Face enrollments use SQLite in /tmp and are ephemeral per instance,
  same as Vercel. Use an external database for durable enrollments.
- Request bodies are limited to 32MB by Cloud Run, matching the app's
  MAX_CONTENT_LENGTH default.
