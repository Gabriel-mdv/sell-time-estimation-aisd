# Build from the repository root so the image can reuse src/ and data/raw/:
#   docker build -f mobile_app/backend/Dockerfile -t multicrop-api .
#   docker run --rm -p 8000:8000 multicrop-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_ARTIFACT=/app/artifacts/advisor.joblib \
    OMP_NUM_THREADS=1 \
    PORT=8000

# Unprivileged user (UID 1000 is also what Hugging Face Spaces expects).
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY mobile_app/backend/requirements.txt /app/mobile_app/backend/requirements.txt
RUN pip install -r /app/mobile_app/backend/requirements.txt

COPY src/ /app/src/
COPY data/raw/ /app/data/raw/
COPY mobile_app/__init__.py /app/mobile_app/__init__.py
COPY mobile_app/backend/*.py /app/mobile_app/backend/

# Fit the model once at build time; the server then only loads it (fast, deterministic cold starts).
RUN python -m mobile_app.backend.build_artifact && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"
# Hosting platforms (Render, Railway, Cloud Run, Fly, HF Spaces) inject PORT.
CMD ["sh", "-c", "uvicorn mobile_app.backend.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
