FROM node:24-bookworm-slim@sha256:115c0283a4266dd3efe6c0cd3841738842d8fd66fb8b4fd2eebbaee2ff7d27b8 AS ui
WORKDIR /ui
COPY app/frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
LABEL org.opencontainers.image.version="3.0.4"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba HOME=/tmp
WORKDIR /studio
COPY requirements-data.txt requirements-audit.txt app/requirements.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-data.txt -r requirements.txt && pip check
COPY models/releases/v2.1/ models/releases/v2.1/
RUN echo 'e78357a5e238fd7eed971c51e580105c2aba63f209e234d8a887e403e66895d6  models/releases/v2.1/best.pt' | sha256sum -c - || (echo "Fetch the released model with git lfs pull" && exit 1)
COPY data_pipeline/ data_pipeline/
COPY segmentation/ segmentation/
COPY configs/ configs/
COPY docs/ docs/
COPY experiments/ experiments/
COPY app/assets/ app/assets/
COPY app/backend/ app/backend/
COPY --from=ui /ui/dist/ app/frontend/dist/
USER 10001:10001
EXPOSE 8769
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 CMD ["python", "-c", "import json,urllib.request as u; h=json.load(u.urlopen('http://127.0.0.1:8769/api/health', timeout=4)); exit(0 if h['available'] and h['model_loads']==1 else 1)"]
CMD ["python", "-m", "uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8769", "--workers", "1"]
