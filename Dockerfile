# Deps resolved with uv, weights baked in for fast cold start.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    HF_HOME=/opt/hf-cache \
    PYTHONPATH=/srv \
    PATH="/srv/.venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /srv

# Dependencies only — the app itself runs from /srv via PYTHONPATH, so the
# venv layer is built once and never rewritten (keeps the image lean).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --extra redis

COPY app ./app
COPY scripts ./scripts

# Bake model weights (safetensors + tokenizer files only) into the image so
# cold start is a disk load (~10-30 s), not a multi-GB download.
ARG BINOCULARS_PROFILE=small
ENV BINOCULARS_PROFILE=${BINOCULARS_PROFILE}
RUN python scripts/download_models.py --profile ${BINOCULARS_PROFILE}

# Run as non-root. No chown: a recursive chown of the venv + weights would
# duplicate ~9 GB into a new layer; read access (default perms) is all the
# app needs. Offline mode keeps startup off the network entirely.
ENV HF_HUB_OFFLINE=1
RUN useradd --create-home detector
USER detector

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
