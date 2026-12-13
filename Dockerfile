# LedgerLens: one image for the API, the UI and the CLI (ingest, eval). CPU-only PyTorch (pyproject: tool.uv.sources).
#   docker compose up            api :8000, ui :8501, qdrant :6333, phoenix :6006
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# dependencies first: this layer is rebuilt only when the lock file changes
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build --chown=app:app /app /app
COPY --chown=app:app eval ./eval
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app users.example.json ./
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    LEDGERLENS_DATA_DIR=/data \
    LEDGERLENS_CACHE_DIR=/cache \
    HF_HOME=/cache/huggingface
RUN mkdir -p /data /cache && chown app:app /data /cache
USER app
EXPOSE 8000 8501
# /ready, not /health: /health answers as soon as the process is up, even when startup failed (e.g. nothing ingested yet)
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready')" || exit 1
CMD ["ledgerlens", "serve", "--host", "0.0.0.0", "--port", "8000"]
