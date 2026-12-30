# Multi-stage Dockerfile for the gigaseal analysis web app.
#
# Build:   docker build -t gigaseal-web .
# Public:  docker run -p 8000:8000 -e GIGASEAL_SECRET_KEY=$(openssl rand -hex 32) gigaseal-web
# Lab:     docker run -p 8000:8000 -e GIGASEAL_WEB_PROFILE=lab \
#              -e GIGASEAL_API_TOKEN=changeme \
#              -v gigaseal-databases:/var/lib/gigaseal/databases \
#              gigaseal-web
#
# Railway / Fly / Render inject $PORT; it defaults to 8000 locally.

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    GIGASEAL_WEB_PROFILE=public \
    GIGASEAL_SESSION_DIR=/var/lib/gigaseal/sessions \
    GIGASEAL_DATABASE_DIR=/var/lib/gigaseal/databases \
    GIGASEAL_DEMO_DIR=/app/data \
    PORT=8000 \
    WEB_THREADS=8

# Allocate anything over 1 MB with mmap so freed sweep arrays go straight back to the
# OS. glibc's default threshold grows to 32 MB, after which large arrays come from the
# heap and stay counted against the container after they are freed.
ENV MALLOC_MMAP_THRESHOLD_=1048576

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential libhdf5-dev curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY gigaseal/ ./gigaseal/
# Only the demo recordings are needed at runtime (see .dockerignore).
COPY data/ ./data/

RUN pip install --upgrade pip \
 && pip install ".[server]"

RUN mkdir -p /var/lib/gigaseal/sessions /var/lib/gigaseal/databases \
 && useradd -m -u 1000 gigaseal \
 && chown -R gigaseal:gigaseal /var/lib/gigaseal

USER gigaseal

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

# Exactly ONE worker: uploads' job records and results live in that
# process's memory, so a second worker would 404 on job polls. Threads give
# request concurrency; the job queue has its own cap. No --max-requests —
# recycling the worker would wipe in-flight jobs.
CMD exec gunicorn \
     --workers 1 \
     --threads "${WEB_THREADS}" \
     --bind "0.0.0.0:${PORT}" \
     --timeout 300 \
     --access-logfile - \
     gigaseal.webViz.analysis_web.wsgi:app
