# ---- Base: official Python 3.12 on a small Debian Linux ----
FROM python:3.12-slim

# No .pyc files, logs appear immediately, pip keeps no download cache
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ---- 1. Packages first: this layer is reused until requirements-serve.txt changes ----
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# ---- 2. Our code, installed as a normal package ----
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-deps .

# ---- 3. The model this image serves ----
COPY models/ models/
ENV PDM_MODEL_BUNDLE=/app/models/model_bundle.joblib \
    PDM_MODEL_INFO=/app/models/model_info.json

# ---- 4. Run as a normal user, not root ----
RUN useradd --create-home appuser
USER appuser

# ---- 5. Health check and start command ----
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "pdm.api:app", "--host", "0.0.0.0", "--port", "8000"]