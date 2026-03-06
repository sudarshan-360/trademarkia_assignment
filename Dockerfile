FROM python:3.11-slim

# Set working directory
WORKDIR /app

# System deps for torch/scikit (reduce image size by using slim + targeted installs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY scripts/ ./scripts/

# Create data and model directories
RUN mkdir -p data/chroma_db models

# Environment defaults (override at runtime with -e or docker-compose)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SIMILARITY_THRESHOLD=0.85 \
    N_CLUSTERS=15

# Pre-download the embedding model so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Expose API port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start the API
# Note: run scripts/01_prepare_data.py and scripts/02_run_clustering.py
# as init containers or before building if you want pre-populated data.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
