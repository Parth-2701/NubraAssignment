from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from app.config import ModelConfig, ModelsFile, Settings
from app.errors import AllModelsFailedError, BudgetExceededError, ModelBusyError, ProviderError, RateLimitedError
from app.llm.budget import RequestBudget
from app.llm.providers import Provider, ProviderReply, estimate_input_tokens, is_local_url, make_provider
from app.llm.ratelimit import RateLimiter
from app.llm.types import LLMResult, Message

log = logging.getLogger("compliance_planner.gateway")
RATE_LIMIT_PAUSE_S = 10.0


@dataclass
class ModelStats:
    calls: int = 0
    failures: int = 0
    retries: int = 0
    fallbacks: int = 0
    last_error: str = ""


class CircuitBreaker:
    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0, clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.consecutive_failures = 0
        self.opened_at: float | None = None

    def is_open(self) -> bool:
        return self.opened_at is not None and self.clock() - self.opened_at < self.cooldown_s

    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "open" if self.is_open() else "half_open"

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.threshold:
            self.opened_at = self.clock()


@dataclass
class Attempt:
    reply: ProviderReply
    latency_ms: int


@dataclass
class AttemptCounter:
    count: int = 0


@dataclass
class ChainCall:
    step: str
    messages: list[Message]
    budget: RequestBudget
    max_output_tokens: int
    json_mode: bool
    temperature: float
    estimated_input: int
    counter: AttemptCounter = field(default_factory=AttemptCounter)
    failed_models: list[str] = field(default_factory=list)
    busy: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    budget_error: BudgetExceededError | None = None


class LLMGateway:
    def __init__(
        self,
        models: ModelsFile,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        max_connections: int = 100,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 8.0,
        breaker_threshold: int = 5,
        breaker_cooldown_s: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self.models = models.by_id()
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.sleep = sleep
        self.clock = clock
        self.client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(settings.request_timeout_s),
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        )
        self.providers: dict[str, Provider] = {m.id: make_provider(m, self.client) for m in models.models}
        self.limiters = {
            m.id: RateLimiter(
                m.limits.requests_per_minute, m.limits.tokens_per_minute, clock=clock, sleep=sleep, name=m.id
            )
            for m in models.models
        }
        self.breakers = {m.id: CircuitBreaker(breaker_threshold, breaker_cooldown_s, clock) for m in models.models}
        self.model_stats = {m.id: ModelStats() for m in models.models}

    async def aclose(self) -> None:
        await self.client.aclose()

    def is_available(self, model: ModelConfig) -> bool:
        return bool(model.api_key()) or is_local_url(model.base_url)

    def stats(self) -> dict[str, dict[str, int | str]]:
        return {
            model_id: {
                "calls": s.calls,
                "failures": s.failures,
                "retries": s.retries,
                "fallbacks": s.fallbacks,
                "breaker": self.breakers[model_id].state(),
                "last_error": s.last_error,
            }
            for model_id, s in self.model_stats.items()
        }

    async def complete(
        self,
        *,
        step: str,
        chain: list[str],
        messages: list[Message],
        budget: RequestBudget,
        max_output_tokens: int,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> LLMResult:
        call = ChainCall(step, messages, budget, max_output_tokens, json_mode, temperature, estimate_input_tokens(messages))
        for model_id in chain:
            result = await self._try_model(call, model_id, self.settings.max_queue_wait_s)
            if result is not None:
                return result
        for model_id in list(call.busy):
            result = await self._try_model(call, model_id, None)
            if result is not None:
                return result
        if call.budget_error is not None and not call.failed_models:
            raise call.budget_error
        raise AllModelsFailedError(f"all models failed for step '{step}': " + "; ".join(call.problems))

    async def _try_model(self, call: "ChainCall", model_id: str, queue_wait_s: float | None) -> LLMResult | None:
        model = self.models.get(model_id)
        if model is None:
            call.problems.append(f"{model_id}: unknown model")
            return None
        if not self.is_available(model):
            call.problems.append(f"{model_id}: {model.api_key_env} is not set")
            return None
        if self.breakers[model_id].is_open():
            call.problems.append(f"{model_id}: circuit breaker open")
            return None

        output_tokens = min(call.max_output_tokens, model.max_output_tokens)
        if call.estimated_input + output_tokens > model.limits.tokens_per_minute:
            call.problems.append(
                f"{model_id}: request of about {call.estimated_input + output_tokens} tokens exceeds its "
                f"{model.limits.tokens_per_minute} tokens-per-minute limit"
            )
            return None
        try:
            reservation = await call.budget.reserve(model.cost_usd(call.estimated_input, output_tokens))
        except BudgetExceededError as exc:
            call.budget_error = exc
            call.problems.append(f"{model_id}: {exc.message}")
            return None

        if call.failed_models:
            self.model_stats[model_id].fallbacks += 1
        try:
            attempt = await self._call_with_retries(
                model, call.messages, call.estimated_input, output_tokens, call.temperature, call.json_mode,
                call.counter, queue_wait_s if queue_wait_s is not None else model.timeout_s,
            )
        except ModelBusyError as exc:
            await call.budget.release(reservation)
            call.problems.append(exc.message)
            if queue_wait_s is not None and exc.wait_s <= model.timeout_s:
                call.busy.append(model_id)
            else:
                call.failed_models.append(model_id)
            return None
        except (ProviderError, RateLimitedError) as exc:
            await call.budget.release(reservation)
            call.failed_models.append(model_id)
            call.problems.append(exc.message)
            return None
        except BaseException:
            await call.budget.release(reservation)
            raise

        reply = attempt.reply
        cost_usd = model.cost_usd(reply.input_tokens, reply.output_tokens)
        await call.budget.settle(
            reservation,
            step=call.step,
            model_id=model_id,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=cost_usd,
            latency_ms=attempt.latency_ms,
        )
        return LLMResult(
            text=reply.text,
            model_id=model_id,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=cost_usd,
            latency_ms=attempt.latency_ms,
            attempts=call.counter.count,
            fallbacks_used=list(call.failed_models),
        )

    async def _call_with_retries(
        self,
        model: ModelConfig,
        messages: list[Message],
        estimated_input: int,
        output_tokens: int,
        temperature: float,
        json_mode: bool,
        counter: AttemptCounter,
        max_queue_wait_s: float,
    ) -> Attempt:
        provider = self.providers[model.id]
        limiter = self.limiters[model.id]
        breaker = self.breakers[model.id]
        stats = self.model_stats[model.id]
        attempts = 0

        while True:
            ticket = await limiter.acquire(estimated_input + output_tokens, max_wait_s=max_queue_wait_s)
            attempts += 1
            counter.count += 1
            stats.calls += 1
            started = time.perf_counter()
            try:
                reply = await asyncio.wait_for(
                    provider.complete(messages, output_tokens, temperature, json_mode), timeout=model.timeout_s
                )
            except TimeoutError:
                error = ProviderError(
                    f"{model.id}: no reply within {model.timeout_s}s", model_id=model.id, retryable=True
                )
            except ProviderError as exc:
                error = exc
            else:
                limiter.record(ticket, reply.input_tokens + reply.output_tokens)
                breaker.record_success()
                return Attempt(reply, int((time.perf_counter() - started) * 1000))

            stats.failures += 1
            stats.last_error = error.message[:300]
            log.warning("model call failed: %s", stats.last_error)
            breaker.record_failure()
            if error.status == 429:
                limiter.pause(error.retry_after_s or RATE_LIMIT_PAUSE_S)
            delay = self._backoff_delay(attempts, error.retry_after_s)
            give_up = (
                not error.retryable
                or attempts > self.settings.max_retries
                or breaker.is_open()
                or delay > model.timeout_s
            )
            if give_up:
                raise error
            stats.retries += 1
            await self.sleep(delay)

    def _backoff_delay(self, attempt: int, retry_after_s: float | None) -> float:
        ceiling = min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1))
        delay = random.uniform(0, ceiling)
        if retry_after_s is not None:
            delay = max(delay, retry_after_s)
        return delay
