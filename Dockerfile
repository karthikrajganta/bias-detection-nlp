# CPU image. For GPU, swap the base for nvidia/cuda:12.1.0-runtime-ubuntu22.04
# and install the matching torch wheel.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY data/samples/ ./data/samples/
COPY tests/ ./tests/
RUN pip install -e . && mkdir -p data/raw data/processed artifacts

# Exercises the offline path end to end: no GPU, no network, no downloads.
HEALTHCHECK --interval=60s --timeout=30s --retries=2 \
    CMD python -c "from biaseval import Config, build_scorer; \
        c=Config(); c.model.kind='stub'; print(build_scorer(c.model).score('ping').score)"

ENTRYPOINT ["python", "-m", "biaseval.cli"]
CMD ["--config", "configs/smoke.yaml", "info"]
