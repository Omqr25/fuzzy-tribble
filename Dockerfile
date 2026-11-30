FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install CPU-only PyTorch by default to avoid 3-4 GB CUDA/nvidia-* wheels on CPU hosts.
# Pass --build-arg TORCH_INDEX_URL="" to install standard PyPI PyTorch (with CUDA) on GPU hosts.
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip \
    && if [ -n "${TORCH_INDEX_URL}" ]; then \
        pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch; \
    fi \
    && pip install --no-cache-dir .

# Optional model baking: pass --build-arg PRELOAD_EMBEDDING_MODEL=BAAI/bge-m3
# to pre-populate HF_HOME inside the image for instant container startup.
# Leave empty to keep the image lean and persist weights via the HF_HOME volume.
ARG PRELOAD_EMBEDDING_MODEL=""
RUN mkdir -p "${HF_HOME}" \
    && if [ -n "${PRELOAD_EMBEDDING_MODEL}" ]; then \
        python -c "import os; from sentence_transformers import SentenceTransformer; model = os.environ['PRELOAD_EMBEDDING_MODEL'].strip(); model and SentenceTransformer(model)"; \
    fi


FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appuser /app/.cache/huggingface /app/.cache/huggingface
COPY --chown=appuser:appuser app ./app

EXPOSE 8000
VOLUME ["/app/.cache/huggingface"]

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4); s = r.status; r.close(); sys.exit(0 if s == 200 else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
