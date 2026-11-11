# =================================================================
# Dockerfile: Persian Exam OCR - Fully-Baked Offline Golden Image
# =================================================================
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

LABEL maintainer="Alireza Taheri Fard <alireza-taheriF>"
LABEL description="Fully-Baked Offline Golden Container for Persian Exam & Handwriting OCR"

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Tehran

# 1. System packages & dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    build-essential \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    tesseract-ocr-fas \
    curl \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 2. Setup isolated Virtual Environment for Web App & Surya Layout (/opt/venv-app)
RUN python3 -m venv /opt/venv-app && \
    /opt/venv-app/bin/pip install --no-cache-dir --upgrade pip setuptools wheel && \
    /opt/venv-app/bin/pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

COPY requirements.txt requirements-app.txt requirements-qwen.txt /app/

RUN /opt/venv-app/bin/pip install --no-cache-dir -r requirements.txt

# 3. Setup isolated Virtual Environment for Native LoRA Engine (/opt/venv-qwen)
RUN python3 -m venv /opt/venv-qwen && \
    /opt/venv-qwen/bin/pip install --no-cache-dir --upgrade pip setuptools wheel && \
    /opt/venv-qwen/bin/pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    /opt/venv-qwen/bin/pip install --no-cache-dir "transformers>=4.49.0" accelerate peft bitsandbytes Pillow requests pydantic

# 4. Prepare required directories
RUN mkdir -p /app/uploads /app/outputs /app/logs /app/models /app/.cache/huggingface/hub

# 5. Copy entire application source code, models and dictionaries into the container
COPY . /app/

# 6. Environment Variables for 100% Offline Golden Operation
ENV PATH="/opt/venv-app/bin:$PATH"
ENV OCR_PYTHON="/opt/venv-qwen/bin/python"
ENV HF_HOME="/app/.cache/huggingface"
ENV HUGGINGFACE_HUB_CACHE="/app/.cache/huggingface/hub"
ENV OCR_ALLOW_REMOTE="0"
ENV OCR_ENGINE="qwen25vl-master-lora"
ENV LORA_ADAPTER="/app/models/lora_persian_htr_master"
ENV BASE_MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"
ENV PYTHONUNBUFFERED="1"

# 7. Make entrypoint and scripts executable
RUN chmod +x /app/scripts/docker_entrypoint.sh /app/scripts/docker_self_test.py

# 8. Container Healthcheck (Monitors API readiness)
HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

ENTRYPOINT ["/bin/bash", "/app/scripts/docker_entrypoint.sh"]
