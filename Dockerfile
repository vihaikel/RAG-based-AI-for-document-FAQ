# Satu image untuk layanan index, api, dan ui. Perintahnya diatur di compose.yaml.
FROM python:3.11-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.10.11 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dipisah dari kode, supaya perubahan kode tidak memasang ulang semua paket.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

COPY .streamlit/config.toml ./.streamlit/config.toml
COPY data/chunks.jsonl ./data/chunks.jsonl
COPY ui ./ui

# Volume baru meniru pemilik folder ini, jadi pengguna app bisa menyimpan model.
RUN useradd --create-home app && mkdir -p .cache/fastembed && chown -R app:app .cache
USER app

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
