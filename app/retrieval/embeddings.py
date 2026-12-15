from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import Settings


class Embedder(Protocol):
    name: str

    def passages(self, texts: list[str]) -> np.ndarray: ...

    def queries(self, texts: list[str]) -> np.ndarray: ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class LocalEmbedder:
    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed import TextEmbedding

        self.name = model_name
        self.model = TextEmbedding(model_name, cache_dir=str(cache_dir))

    def passages(self, texts: list[str]) -> np.ndarray:
        return normalize(list(self.model.passage_embed(texts, batch_size=64)))

    def queries(self, texts: list[str]) -> np.ndarray:
        return normalize(list(self.model.query_embed(texts)))


def make_embedder(settings: Settings) -> Embedder | None:
    if not settings.embedding_model or settings.embedding_model.lower() == "none":
        return None
    return LocalEmbedder(settings.embedding_model, settings.embedding_cache_dir)


def passage_text(title: str, text: str) -> str:
    return f"{title}\n{text}" if title else text


def vectors_path(index_path: Path) -> Path:
    return index_path.with_name(index_path.stem + ".vectors.npy")


def load_or_build_vectors(embedder: Embedder, texts: list[str], index_path: Path) -> np.ndarray:
    path = vectors_path(index_path)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") == embedder.name and meta.get("count") == len(texts):
            return np.load(path)
    vectors = embedder.passages(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    meta_path.write_text(json.dumps({"model": embedder.name, "count": len(texts)}), encoding="utf-8")
    return vectors
