# syntax=docker/dockerfile:1

# Build stage: one venv with every runtime dependency, resolved once.
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install -r requirements.txt

# Runtime stage: no compiler, no pip cache, one unprivileged user.
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    WEB_CONCURRENCY=2

# onnxruntime, pulled by fastembed, links libgomp at run time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 10001 app \
 && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY app ./app
RUN mkdir -p /app/.cache && chown -R app:app /app

USER app
EXPOSE 8080

# /health is public on purpose so the probe needs no secret. It returns 200 only
# when Postgres and pgvector answer; Redis is reported but never fatal.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).status == 200 else 1)"]

# Gunicorn supervises uvicorn workers so WEB_CONCURRENCY is a real process
# count and a crashed worker is replaced.
CMD ["sh", "-c", "exec gunicorn -k uvicorn.workers.UvicornWorker --workers ${WEB_CONCURRENCY:-2} --bind 0.0.0.0:8080 --timeout 120 --graceful-timeout 30 --access-logfile - app.main:app"]
