from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.config import ModelConfig, ModelsFile, Settings, load_models
from app.evaluation.caching import CachingGateway
from app.evaluation.judge import METRIC_VERSION, Judge
from app.llm.gateway import LLMGateway
from app.pipeline.planner import Planner
from app.retrieval.embeddings import make_embedder
from app.retrieval.index import Retriever
from app.retrieval.rerank import make_reranker


@dataclass
class OfflineStack:
    models: ModelsFile
    available: list[ModelConfig]
    gateway: CachingGateway
    planner: Planner
    judge: Judge


def judge_chain(models: ModelsFile, available: list[ModelConfig]) -> list[str]:
    by_price = sorted(available, key=lambda m: m.cost_usd(3_000, 1_000), reverse=True)
    ids = [m.id for m in by_price]
    if models.judge and models.judge in ids:
        ids.remove(models.judge)
        ids.insert(0, models.judge)
    return ids


def build_offline_stack(
    settings: Settings,
    models_path=None,
    transport=None,
    *,
    cache_enabled: bool = True,
    cache_path: Path | None = None,
) -> OfflineStack:
    models = load_models(models_path or settings.models_config)
    raw_gateway = LLMGateway(models, settings, transport=transport)
    available = [m for m in models.models if raw_gateway.is_available(m)]
    if not available:
        names = ", ".join(sorted({m.api_key_env for m in models.models}))
        raise SystemExit(f"no usable models: set at least one of these environment variables: {names}")
    reranker, reranker_status = make_reranker(settings)
    retriever = Retriever.load(
        settings.index_path,
        embedder=make_embedder(settings),
        reranker=reranker,
        reranker_status=reranker_status,
    )
    resolved_cache_path = cache_path if cache_path is not None else (settings.ledger_path.parent / "eval_cache.db")
    gateway = CachingGateway(
        raw_gateway,
        enabled=cache_enabled,
        db_path=resolved_cache_path,
        index_hash=retriever.index_hash,
        metric_version=METRIC_VERSION,
    )
    planner = Planner(gateway, retriever, settings)
    judge = Judge(gateway, retriever, judge_chain(models, available))
    return OfflineStack(models, available, gateway, planner, judge)
