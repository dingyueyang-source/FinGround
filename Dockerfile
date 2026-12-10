FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FINGROUND_WORK_DIR=/data HF_HOME=/models
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements*.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

# Bake the versioned retrieval index (downloaded from the GitHub Release and verified by SHA-256)
# and the embedding/reranker weights into the image. The container then starts in seconds and
# answers queries without any further downloads.
COPY pyproject.toml ./
COPY finground_rag ./finground_rag
COPY scripts/setup_data.py ./scripts/setup_data.py
RUN python scripts/setup_data.py --prefetch-models --smoke-test

COPY . .
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=8)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
