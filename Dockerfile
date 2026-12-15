FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    INDEX_PATH=/srv/data/index.json EMBEDDING_CACHE_DIR=/srv/data/models

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-deps -e .

COPY config ./config
COPY documents ./documents
COPY eval ./eval
RUN build-index && python -c "from app.config import get_settings; from app.retrieval.rerank import make_reranker; make_reranker(get_settings())"
COPY tests ./tests
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
