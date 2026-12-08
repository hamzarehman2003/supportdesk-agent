# Chat UI image. It only talks to the API over HTTP, so it carries no agent code.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# The OpenTelemetry cap works around an upstream conflict: Chainlit 2.12 imports
# traceloop-sdk, which fails to import against opentelemetry-sdk 1.40 and later.
RUN uv pip install --system --no-cache "chainlit>=2.0" "httpx>=0.27" "opentelemetry-sdk<1.40"

WORKDIR /app
COPY app.py chainlit.md ./
RUN useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8080
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8080", "--headless"]
