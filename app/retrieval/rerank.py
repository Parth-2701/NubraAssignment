from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from app.config import Settings

log = logging.getLogger("compliance_planner.rerank")


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class LocalCrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self.model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir))

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.rerank(query, passages)]


def make_reranker(settings: Settings) -> tuple[Reranker | None, str]:
    if not settings.reranker_enabled or not settings.reranker_model or settings.reranker_model.lower() == "none":
        return None, "disabled"
    try:
        return LocalCrossEncoderReranker(settings.reranker_model, settings.embedding_cache_dir), "enabled"
    except Exception as exc:
        log.warning("reranker '%s' unavailable (%s); degrading to RRF", settings.reranker_model, exc)
        return None, f"unavailable: {exc}"
