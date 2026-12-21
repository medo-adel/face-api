# Dockerfile — Face + Speech AI API (Docker / Hugging Face Spaces)
# HF Spaces runs the container as UID 1000 and routes traffic to app_port
# (7860 by default, see README frontmatter in the Space repo).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl ffmpeg espeak-ng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PORT=7860 \
    FACE_DB_PATH=/tmp/faces.db \
    HF_HOME=/tmp/hf-home \
    HF_HUB_DISABLE_XET=1 \
    WHISPER_MODEL=small \
    WHISPER_DEVICE=cpu

WORKDIR $HOME/app
COPY requirements.txt requirements-speech.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-speech.txt

COPY --chown=user . $HOME/app

# Pre-download the speech models at build time so the first request is fast:
# Piper Arabic voice (~63MB) and Whisper small (~500MB).  Set
# --build-arg PRELOAD_SPEECH_MODELS=0 to skip (models then download lazily).
ARG PRELOAD_SPEECH_MODELS=1
USER user
RUN python scripts/download_models.py && python scripts/download_liveness_model.py
RUN if [ "$PRELOAD_SPEECH_MODELS" = "1" ]; then \
        python scripts/download_tts_voice.py && \
        python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8', download_root='models/whisper')"; \
    fi

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300 app:app"]
