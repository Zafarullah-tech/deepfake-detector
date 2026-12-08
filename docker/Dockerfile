# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Prevent Python from buffering stdout/stderr or writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    DFD_MAX_UPLOAD_MB=50

WORKDIR /app

# Install minimal runtime libraries needed by OpenCV headless and PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to keep image size small (~600MB vs ~3GB CUDA)
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install trimmed inference dependencies + facenet-pytorch without dependency backtracking
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt && \
    pip install --no-cache-dir facenet-pytorch==2.6.0 --no-deps

# Copy only application code and configs (weights come from volume mount or startup download)
COPY .streamlit/ .streamlit/
COPY configs/ configs/
COPY src/ src/
COPY app/ app/
COPY outputs/reports/ outputs/reports/

# Create runtime directories and switch to non-root user for security
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser && \
    mkdir -p /app/outputs/checkpoints /app/outputs/logs /app/outputs/figures && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

# Container healthcheck hitting Streamlit's built-in health endpoint (no curl required)
HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8501\")}/_stcore/health')" || exit 1

# Honor dynamic PORT environment variable (required by Render / Cloud Run) with 8501 default
CMD ["sh", "-c", "streamlit run app/main.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.maxUploadSize=${DFD_MAX_UPLOAD_MB:-50}"]

