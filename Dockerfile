FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/appuser \
    INDEX_PATH=/srv/data/index.json \
    EMBEDDING_CACHE_DIR=/srv/data/models

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --create-home --shell /bin/bash appuser

WORKDIR /srv

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY app ./app
COPY client ./client
RUN pip install --no-deps -e . -e ./client

COPY config ./config
COPY documents ./documents
COPY eval ./eval
RUN mkdir -p /srv/data/models /srv/state /srv/reports \
    && build-index \
    && python -c "from app.config import get_settings; from app.retrieval.embeddings import make_embedder; from app.retrieval.index import Retriever; from app.retrieval.rerank import make_reranker; s = get_settings(); r, st = make_reranker(s); Retriever.load(s.index_path, embedder=make_embedder(s), reranker=r, reranker_status=st)" \
    && chown -R appuser:appuser /srv /home/appuser

COPY --chown=appuser:appuser tests ./tests
COPY --chown=appuser:appuser scripts ./scripts

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
