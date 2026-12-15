from __future__ import annotations

import asyncio
import hashlib
import json

from app.errors import OutputParseError
from app.llm.types import LLMResult, Message
from app.pipeline.steps import parse_json_object


def is_json_object(text: str) -> bool:
    try:
        parse_json_object(text)
    except OutputParseError:
        return False
    return True


def cache_key(model_id: str, messages: list[Message], max_output_tokens: int) -> str:
    payload = json.dumps([model_id, max_output_tokens, [(m.role, m.content) for m in messages]])
    return hashlib.sha256(payload.encode()).hexdigest()


class CachingGateway:
    def __init__(self, gateway):
        self.gateway = gateway
        self.cache: dict[str, LLMResult] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.hits = 0
        self.saved_usd = 0.0
        self.step_tokens: dict[str, list[tuple[int, int]]] = {}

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
        key = cache_key(chain[0], messages, max_output_tokens)
        lock = self.locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.hits += 1
                self.saved_usd += cached.cost_usd
                if hasattr(budget, "cached_cost_usd"):
                    budget.cached_cost_usd += cached.cost_usd
                    budget.cached_latency_ms += cached.latency_ms
                return cached
            result = await self.gateway.complete(
                step=step, chain=chain, messages=messages, budget=budget,
                max_output_tokens=max_output_tokens, json_mode=json_mode, temperature=temperature,
                deadline=deadline,
            )
            self.step_tokens.setdefault(step, []).append((result.input_tokens, result.output_tokens))
            if result.model_id == chain[0] and is_json_object(result.text):
                self.cache[key] = result
            return result

    def is_available(self, model) -> bool:
        return self.gateway.is_available(model)

    def stats(self):
        return self.gateway.stats()

    async def aclose(self) -> None:
        await self.gateway.aclose()
