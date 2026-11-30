FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache
COPY figment ./figment
COPY workflows ./workflows
RUN useradd --uid 1000 --create-home figment && mkdir /data && chown figment /data
USER figment
ENV FIGMENT_HOST=0.0.0.0 FIGMENT_DATA=/data COMFYUI_URL=http://host.docker.internal:8188
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/healthz', timeout=4)"]
CMD ["python", "-m", "figment"]
