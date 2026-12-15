FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt README.md BENCHMARKS.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    python scripts/run_benchmark.py && \
    chmod -R a+rwX /app

ENV HOME=/tmp
EXPOSE 7860

CMD ["sh", "-c", "uvicorn urban_triage.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
