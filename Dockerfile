# Backend image: used by the API, the MCP server and the ingestion job.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# git: the ingestion job clones the documentation. curl: container health checks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Dependencies first, so editing code does not invalidate this layer.
COPY pyproject.toml ./
RUN uv pip install --system --no-cache -r pyproject.toml --extra tracing

COPY supportdesk ./supportdesk
COPY evals ./evals

RUN useradd --create-home app && mkdir -p /app/data /app/.cache && chown -R app:app /app
USER app
