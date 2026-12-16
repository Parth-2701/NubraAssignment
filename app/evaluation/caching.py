from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from app.errors import OutputParseError
from app.llm.types import LLMResult, Message
from app.pipeline.steps import parse_json_object, prompt_version_hash


def is_json_object(text: str) -> bool:
    try:
        parse_json_object(text)
    except OutputParseError:
        return False
    return True


def _model_nonsecret_hash(gateway: object, model_id: str) -> str:
    models_file = getattr(gateway, "models", None)
    by_id = getattr(models_file, "by_id", None)
    if not callable(by_id):
        return ""
    cfg = by_id().get(model_id)
    if cfg is None:
        return ""
    payload = {
        "id": cfg.id,
        "api": cfg.api,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "max_output_tokens": cfg.max_output_tokens,
        "context_window": cfg.context_window,
        "roles": list(cfg.roles),
        "supports_json_mode": cfg.supports_json_mode,
        "extra_body": cfg.extra_body,
        "price_per_million_tokens": cfg.price_per_million_tokens.model_dump(),
        "limits": cfg.limits.model_dump(),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def cache_key(
    model_id: str,
    messages: list[Message],
    max_output_tokens: int,
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    prompt_version: str = "",
    model_hash: str = "",
    index_hash: str = "",
    metric_version: str = "",
) -> str:
    payload = json.dumps(
        [
            model_id,
            model_hash,
            prompt_version,
            index_hash,
            metric_version,
            bool(json_mode),
            round(float(temperature), 6),
            max_output_tokens,
            [(m.role, m.content) for m in messages],
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CachingGateway:
    def __init__(
        self,
        gateway,
        *,
        enabled: bool = True,
        db_path: Path | None = None,
        prompt_version: str | None = None,
        index_hash: str = "",
        metric_version: str = "",
    ):
        self.gateway = gateway
        self.enabled = enabled
        self.db_path = Path(db_path) if db_path is not None else None
        self.prompt_version = prompt_version_hash() if prompt_version is None else prompt_version
        self.index_hash = index_hash
        self.metric_version = metric_version
        self.cache: dict[str, LLMResult] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.hits = 0
        self.misses = 0
        self.saved_usd = 0.0
        self.step_tokens: dict[str, list[tuple[int, int]]] = {}
        self._conn: sqlite3.Connection | None = None
        if self.enabled and self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_cache (
                    key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def _read_db(self, key: str) -> LLMResult | None:
        if self._conn is None:
            return None
        row = self._conn.execute(
            "SELECT model_id, text, input_tokens, output_tokens, cost_usd, latency_ms FROM eval_cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return LLMResult(
            text=row[1],
            model_id=row[0],
            input_tokens=int(row[2]),
            output_tokens=int(row[3]),
            cost_usd=float(row[4]),
            latency_ms=int(row[5]),
        )

    def _write_db(self, key: str, result: LLMResult) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO eval_cache
                (key, model_id, text, input_tokens, output_tokens, cost_usd, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                result.model_id,
                result.text,
                result.input_tokens,
                result.output_tokens,
                result.cost_usd,
                result.latency_ms,
                time.time(),
            ),
        )
        self._conn.commit()

    async def complete(
        self,
        *,
        step,
        chain,
        messages,
        budget,
        max_output_tokens,
        json_mode=False,
        temperature=0.0,
        deadline=None,
    ) -> LLMResult:
        if not self.enabled:
            self.misses += 1
            result = await self.gateway.complete(
                step=step,
                chain=chain,
                messages=messages,
                budget=budget,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
                temperature=temperature,
                deadline=deadline,
            )
            self.step_tokens.setdefault(step, []).append((result.input_tokens, result.output_tokens))
            return result

        model_hash = _model_nonsecret_hash(self.gateway, chain[0])
        key = cache_key(
            chain[0],
            messages,
            max_output_tokens,
            json_mode=json_mode,
            temperature=temperature,
            prompt_version=self.prompt_version,
            model_hash=model_hash,
            index_hash=self.index_hash,
            metric_version=self.metric_version,
        )
        lock = self.locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.cache.get(key)
            if cached is None:
                cached = self._read_db(key)
                if cached is not None:
                    self.cache[key] = cached
            if cached is not None:
                self.hits += 1
                self.saved_usd += cached.cost_usd
                if hasattr(budget, "cached_cost_usd"):
                    budget.cached_cost_usd += cached.cost_usd
                    budget.cached_latency_ms += cached.latency_ms
                return cached
            self.misses += 1
            result = await self.gateway.complete(
                step=step,
                chain=chain,
                messages=messages,
                budget=budget,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
                temperature=temperature,
                deadline=deadline,
            )
            self.step_tokens.setdefault(step, []).append((result.input_tokens, result.output_tokens))
            if result.model_id == chain[0] and is_json_object(result.text):
                self.cache[key] = result
                self._write_db(key, result)
            return result

    def is_available(self, model) -> bool:
        return self.gateway.is_available(model)

    def stats(self):
        return self.gateway.stats()

    async def aclose(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if hasattr(self.gateway, "aclose"):
            await self.gateway.aclose()
