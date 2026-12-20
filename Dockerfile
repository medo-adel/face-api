# Dockerfile — تشغيل Face Verify API في حاوية (python:3.12-slim)
FROM python:3.12-slim
WORKDIR /app
# تثبيت أدوات النظام اللازمة لـ OpenCV و dlib و TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl ffmpeg espeak-ng && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-speech.txt .
RUN pip install --no-cache-dir -r requirements.txt -r requirements-speech.txt
COPY . .
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 CMD curl -f http://localhost:5000/health || exit 1
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
