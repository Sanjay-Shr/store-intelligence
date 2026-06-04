# syntax=docker/dockerfile:1.7
# =============================================================================
# Store Intelligence Hackathon - Production-ready Dockerfile
# =============================================================================
# AI PROMPT USED:
# Generate an enterprise-grade Dockerfile for a FastAPI + OpenCV + SQLite retail
# store intelligence hackathon application. It must run reliably in local/Docker
# acceptance tests, avoid unnecessary bloat, use a non-root user, install Linux
# libraries required by OpenCV/Pillow, expose the API port, include healthcheck,
# support pipeline execution, and preserve data/output runtime folders.
# =============================================================================

FROM python:3.11-slim AS base

LABEL org.opencontainers.image.title="Store Intelligence API"
LABEL org.opencontainers.image.description="Retail CCTV event intelligence API with ingestion, metrics, funnel, heatmap, anomalies, health, and detection pipeline."
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.source="hackathon-submission"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_HOME=/app \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    STORE_INTELLIGENCE_ENV=production \
    DATABASE_URL=sqlite:////app/data/store_intelligence.db \
    DATA_DIR=/app/data \
    OUTPUT_DIR=/app/data/output

WORKDIR ${APP_HOME}

# -----------------------------------------------------------------------------
# OS dependencies
# -----------------------------------------------------------------------------
# libgl1/libglib2.0 are required by opencv-python in slim images.
# curl is used only for Docker HEALTHCHECK.
# tini provides correct signal handling for uvicorn in containers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        tini \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libjpeg62-turbo \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# Python dependencies
# -----------------------------------------------------------------------------
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# Application source
# -----------------------------------------------------------------------------
COPY app ./app
COPY pipeline ./pipeline
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY tests ./tests
COPY README.md ./README.md
COPY CHOICES.md ./CHOICES.md
COPY pyproject.toml ./pyproject.toml

# Optional data directory copy.
# If the dataset is mounted at runtime, this copied directory can be empty.
COPY data ./data

# -----------------------------------------------------------------------------
# Runtime filesystem and non-root user
# -----------------------------------------------------------------------------
RUN mkdir -p /app/data/output /app/data/output/layouts /app/logs \
    && chmod +x /app/pipeline/run.sh || true \
    && groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# -----------------------------------------------------------------------------
# Container healthcheck
# -----------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${API_PORT}/health" >/dev/null || exit 1

# -----------------------------------------------------------------------------
# Entrypoint / command
# -----------------------------------------------------------------------------
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sh", "-c", "uvicorn app.main:app --host ${API_HOST} --port ${API_PORT}"]
