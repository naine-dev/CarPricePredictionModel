# syntax=docker/dockerfile:1
# Build:  docker build -t carprice-api .
# Run:    docker run -p 8000:8000 -v "$PWD/artifacts/models/v1.0.0:/models:ro" carprice-api
# The model file is not baked into the image (it is git-ignored). Either mount it as above, or set
# MODEL_S3_BUCKET (+ AWS_REGION and the read-only AWS keys) and the service downloads it at startup.

FROM python:3.15-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
# runtime + api groups only: no dev, train or tf dependencies
RUN uv sync --frozen --no-dev --no-default-groups --group api

FROM python:3.15-slim
# LightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY service ./service
# the project is installed in editable mode, so the venv points at /app/src: it must exist here too
COPY src ./src
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/models/model.json.gz \
    STORE=memory
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"
# Render/Fly inject $PORT; default 8000 locally. One worker: the model is held in memory.
CMD ["sh", "-c", "exec uvicorn service.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-server-header"]
