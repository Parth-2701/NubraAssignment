from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

from app.config import MODEL_ROLES, ModelConfig, ModelsFile, Settings
from app.errors import (
    AllModelsFailedError,
    BudgetExceededError,
    ModelBusyError,
    ProviderError,
    RateLimitedError,
    UpstreamTimeoutError,
)
from app.llm.budget import RequestBudget, estimate_worst_case_cost_usd
from app.llm.providers import ModelAdapter, estimate_input_tokens, is_local_url, make_provider
from app.llm.ratelimit import RateLimiter, Ticket
from app.llm.types import LLMResult, Message, ModelResponse

log = logging.getLogger("compliance_planner.gateway")
RATE_LIMIT_PAUSE_S = 10.0
STEP_DEADLINE_SHARE = {"decompose": 0.15, "draft": 0.6, "verify": 0.25}
MIN_CALL_TIMEOUT_S = 10.0
NON_TRANSIENT_CATEGORIES = {"auth_error", "model_not_found", "provider_quota", "bad_request", "context_too_large"}


@dataclass
class ModelStats:
    calls: int = 0
    failures: int = 0
    retries: int = 0
    fallbacks: int = 0
    last_error: str = ""
    unavailable_reason: str = ""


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

    def trip(self) -> None:
        self.consecutive_failures = max(self.consecutive_failures + 1, self.threshold)
        self.opened_at = self.clock()


@dataclass
class Attempt:
    reply: ModelResponse
    latency_ms: int
    cost_usd: float
    usage_provenance: str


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
    deadline: float | None = None
    window_end: float | None = None
    models_left: int = 1
    counter: AttemptCounter = field(default_factory=AttemptCounter)
    failed_models: list[str] = field(default_factory=list)
    busy: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    error_categories: list[str] = field(default_factory=list)
    budget_error: BudgetExceededError | None = None


def compact_messages(messages: list[Message], max_user_chars: int = 8000) -> list[Message]:
    compacted: list[Message] = []
    for m in messages:
        if m.role == "user" and len(m.content) > max_user_chars:
            half = max_user_chars // 2
            trimmed = f"{m.content[:half]}\n\n[... middle evidence compacted for context limit ...]\n\n{m.content[-half:]}"
            compacted.append(Message(role=m.role, content=trimmed))
        else:
            compacted.append(m)
    return compacted


def log_gateway_event(event: str, **fields: object) -> None:
    log.info(json.dumps({"event": event, **fields}, default=str))


class LLMGateway:
    def __init__(
        self,
        models: ModelsFile,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        adapters: dict[str, ModelAdapter] | None = None,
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
        self.providers: dict[str, ModelAdapter] = {
            m.id: (adapters[m.id] if adapters and m.id in adapters else make_provider(m, self.client))
            for m in models.models
        }
        self.limiters = {
            m.id: RateLimiter(
                m.limits.requests_per_minute, m.limits.tokens_per_minute, clock=clock, sleep=sleep, name=m.id
            )
            for m in models.models
        }
        self.group_limiters: dict[str, RateLimiter] = {
            group_name: RateLimiter(
                limits.requests_per_minute,
                limits.tokens_per_minute,
                clock=clock,
                sleep=sleep,
                name=f"quota_group:{group_name}",
            )
            for group_name, limits in models.resolved_quota_groups().items()
        }
        self.breakers = {m.id: CircuitBreaker(breaker_threshold, breaker_cooldown_s, clock) for m in models.models}
        self.model_stats = {m.id: ModelStats() for m in models.models}

    async def aclose(self) -> None:
        await self.client.aclose()

    def is_available(self, model: ModelConfig) -> bool:
        if not model.enabled:
            return False
        return bool(model.api_key()) or model.is_local() or is_local_url(model.base_url)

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

    def limiter_stats(self) -> dict[str, dict[str, int | str]]:
        return {
            model_id: {
                **self.limiters[model_id].stats(),
                "quota_group": self.models[model_id].quota_group or "",
                "unavailable_reason": self.model_stats[model_id].unavailable_reason,
            }
            for model_id in self.model_stats
        }

    def quota_group_stats(self) -> dict[str, dict[str, int | str]]:
        return {
            group_name: {
                **lim.stats(),
                "rpm_limit": lim.rpm,
                "tpm_limit": lim.tpm,
            }
            for group_name, lim in self.group_limiters.items()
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
        deadline: float | None = None,
    ) -> LLMResult:
        call = ChainCall(
            step, messages, budget, max_output_tokens, json_mode, temperature,
            estimate_input_tokens(messages), deadline=deadline,
        )
        if deadline is not None:
            share = STEP_DEADLINE_SHARE.get(step, 1.0)
            call.window_end = self.clock() + max(0.0, deadline - self.clock()) * share
        seen_endpoints: set[str] = set()
        for index, model_id in enumerate(chain):
            if deadline is not None and self.clock() >= deadline:
                raise UpstreamTimeoutError(f"request deadline exceeded before step '{step}'")
            model = self.models.get(model_id)
            if model is not None:
                endpoint_key = f"{model.api}:{model.base_url}:{model.model}:{model.api_key_env}"
                if endpoint_key in seen_endpoints:
                    continue
                seen_endpoints.add(endpoint_key)
            call.models_left = max(1, sum(self._is_runnable(call.step, m) for m in chain[index:]))
            result = await self._try_model(call, model_id, self.settings.max_queue_wait_s)
            if result is not None:
                return result
        call.models_left = 1
        for model_id in list(call.busy):
            if deadline is not None and self.clock() >= deadline:
                raise UpstreamTimeoutError(f"request deadline exceeded waiting for rate limit on step '{step}'")
            result = await self._try_model(call, model_id, None)
            if result is not None:
                return result
        if call.budget_error is not None and not call.failed_models:
            raise call.budget_error
        if call.error_categories and all(c == "timeout" for c in call.error_categories):
            raise AllModelsFailedError(
                f"all models timed out for step '{step}': " + "; ".join(call.problems),
                status_code=504,
                error_type="timeout",
            )
        if call.error_categories and all(c == "rate_limited" for c in call.error_categories):
            raise AllModelsFailedError(
                f"all models rate limited for step '{step}': " + "; ".join(call.problems),
                status_code=429,
                error_type="rate_limited",
            )
        raise AllModelsFailedError(f"all models failed for step '{step}': " + "; ".join(call.problems))

    def _is_runnable(self, step: str, model_id: str) -> bool:
        model = self.models.get(model_id)
        if model is None or not self.is_available(model) or self.breakers[model_id].is_open():
            return False
        return step not in MODEL_ROLES or model.supports_role(step)

    def _call_timeout_s(self, call: ChainCall, model: ModelConfig) -> float:
        if call.deadline is None or call.window_end is None:
            return model.timeout_s
        window_left = max(0.0, call.window_end - self.clock())
        share = max(MIN_CALL_TIMEOUT_S, window_left / call.models_left)
        return min(model.timeout_s, share, max(0.01, call.deadline - self.clock()))

    def _remaining_deadline_s(self, call: ChainCall) -> float | None:
        if call.deadline is None:
            return None
        return max(0.0, call.deadline - self.clock())

    async def _try_model(self, call: ChainCall, model_id: str, queue_wait_s: float | None) -> LLMResult | None:
        model = self.models.get(model_id)
        if model is None:
            call.problems.append(f"{model_id}: unknown model")
            return None
        if not model.enabled:
            call.problems.append(f"{model_id}: model disabled")
            return None
        if call.step in MODEL_ROLES and not model.supports_role(call.step):
            call.problems.append(f"{model_id}: incompatible role for '{call.step}'")
            return None
        if not self.is_available(model):
            call.problems.append(f"{model_id}: {model.api_key_env} is not set")
            return None
        if self.breakers[model_id].is_open():
            call.problems.append(f"{model_id}: circuit breaker open")
            return None

        output_tokens = min(call.max_output_tokens, model.max_output_tokens)
        messages = call.messages
        est_input = call.estimated_input
        if model.context_window is not None and est_input + output_tokens > model.context_window:
            max_chars = max(1000, int((model.context_window - output_tokens - 500) * 3.0))
            messages = compact_messages(messages, max_user_chars=max_chars)
            est_input = estimate_input_tokens(messages)
            if est_input + output_tokens > model.context_window:
                call.problems.append(f"{model_id}: request exceeds context_window {model.context_window}")
                return None

        group_limiter = self.group_limiters.get(model.quota_group) if model.quota_group else None
        effective_tpm = model.limits.tokens_per_minute
        if group_limiter is not None:
            effective_tpm = min(effective_tpm, group_limiter.tpm)
        if est_input + output_tokens > effective_tpm:
            call.problems.append(
                f"{model_id}: request of about {est_input + output_tokens} tokens exceeds its "
                f"{effective_tpm} tokens-per-minute limit"
            )
            return None

        if call.failed_models:
            self.model_stats[model_id].fallbacks += 1

        effective_wait = queue_wait_s if queue_wait_s is not None else model.timeout_s
        rem = self._remaining_deadline_s(call)
        if rem is not None:
            if rem <= 0:
                call.error_categories.append("timeout")
                call.problems.append(f"{model_id}: request deadline exceeded")
                return None
            effective_wait = min(effective_wait, rem)

        try:
            attempt = await self._call_with_retries(
                model, call.step, messages, est_input, output_tokens,
                call.temperature, call.json_mode, call.budget, call.counter,
                effective_wait, self._call_timeout_s(call, model),
            )
        except BudgetExceededError as exc:
            call.budget_error = exc
            call.problems.append(f"{model_id}: {exc.message}")
            return None
        except ModelBusyError as exc:
            call.problems.append(exc.message)
            if queue_wait_s is not None and exc.wait_s <= model.timeout_s:
                call.busy.append(model_id)
            else:
                call.failed_models.append(model_id)
                call.error_categories.append("rate_limited")
            return None
        except (ProviderError, RateLimitedError) as exc:
            call.failed_models.append(model_id)
            call.problems.append(exc.message)
            call.error_categories.append(getattr(exc, "category", "provider_error"))
            return None

        reply = attempt.reply
        return LLMResult(
            text=reply.text,
            model_id=model_id,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=attempt.cost_usd,
            latency_ms=attempt.latency_ms,
            attempts=call.counter.count,
            fallbacks_used=list(call.failed_models),
            usage_source=attempt.usage_provenance,
            finish_reason=reply.finish_reason,
            provider_request_id=reply.provider_request_id,
        )

    async def _acquire_limiters(
        self,
        model: ModelConfig,
        estimated_tokens: int,
        max_wait_s: float | None,
    ) -> tuple[Ticket, RateLimiter | None, Ticket | None]:
        limiter = self.limiters[model.id]
        group_limiter = self.group_limiters.get(model.quota_group) if model.quota_group else None
        if group_limiter is None:
            return await limiter.acquire(estimated_tokens, max_wait_s=max_wait_s), None, None

        deadline_q = None if max_wait_s is None else self.clock() + max(0.0, max_wait_s)
        group_ticket = await group_limiter.acquire(estimated_tokens, max_wait_s=max_wait_s)
        try:
            rem_wait = None if deadline_q is None else max(0.0, deadline_q - self.clock())
            ticket = await limiter.acquire(estimated_tokens, max_wait_s=rem_wait)
        except BaseException:
            await group_limiter.release(group_ticket)
            raise
        return ticket, group_limiter, group_ticket

    async def _call_with_retries(
        self,
        model: ModelConfig,
        step: str,
        messages: list[Message],
        estimated_input: int,
        output_tokens: int,
        temperature: float,
        json_mode: bool,
        budget: RequestBudget,
        counter: AttemptCounter,
        max_queue_wait_s: float,
        call_budget_s: float,
    ) -> Attempt:
        provider = self.providers[model.id]
        limiter = self.limiters[model.id]
        breaker = self.breakers[model.id]
        stats = self.model_stats[model.id]
        attempts = 0
        compacted_once = False
        cur_messages = messages
        cur_est_input = estimated_input
        model_deadline: float | None = None

        while True:
            worst_case = estimate_worst_case_cost_usd(model, cur_est_input, output_tokens)
            reservation = await budget.reserve(
                worst_case,
                step=step,
                provider=model.api,
                configured_model_id=model.id,
                estimated_input_tokens=cur_est_input,
                max_output_tokens=output_tokens,
                price_input_per_m=model.price_per_million_tokens.input,
                price_output_per_m=model.price_per_million_tokens.output,
                attempt=attempts + 1,
            )
            try:
                ticket, group_limiter, group_ticket = await self._acquire_limiters(
                    model, cur_est_input + output_tokens, max_queue_wait_s
                )
            except BaseException as exc:
                await budget.release(reservation, error_type=type(exc).__name__)
                raise

            if model_deadline is None:
                model_deadline = self.clock() + call_budget_s
            attempts += 1
            counter.count += 1
            stats.calls += 1
            started = time.perf_counter()
            call_timeout = min(model.timeout_s, max(0.01, model_deadline - self.clock()))

            try:
                reply = await asyncio.wait_for(
                    provider.complete(cur_messages, output_tokens, temperature, json_mode),
                    timeout=call_timeout,
                )
            except TimeoutError:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                error = ProviderError(
                    f"{model.id}: no reply within {call_timeout:.1f}s",
                    model_id=model.id,
                    retryable=True,
                    category="timeout",
                    post_dispatch=True,
                )
                await budget.ambiguous_settle(
                    reservation,
                    step=step,
                    model_id=model.id,
                    estimated_input_tokens=cur_est_input,
                    max_output_tokens=output_tokens,
                    latency_ms=elapsed_ms,
                    error_type="timeout",
                    status_code=504,
                )
            except ProviderError as exc:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                error = exc
                if exc.post_dispatch:
                    await budget.ambiguous_settle(
                        reservation,
                        step=step,
                        model_id=model.id,
                        estimated_input_tokens=cur_est_input,
                        max_output_tokens=output_tokens,
                        latency_ms=elapsed_ms,
                        error_type=exc.category,
                        status_code=exc.status,
                    )
                else:
                    await budget.release(reservation, error_type=exc.category, status_code=exc.status)
            except BaseException:
                await budget.release(reservation, error_type="cancelled")
                raise
            else:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                actual_tokens = reply.input_tokens + reply.output_tokens
                limiter.record(ticket, actual_tokens)
                if group_limiter is not None and group_ticket is not None:
                    group_limiter.record(group_ticket, actual_tokens)
                breaker.record_success()
                stats.unavailable_reason = ""
                is_paid = model.price_per_million_tokens.input > 0 or model.price_per_million_tokens.output > 0
                if reply.usage_source == "estimated" and is_paid:
                    cost_usd = max(model.cost_usd(reply.input_tokens, reply.output_tokens), reservation.amount_usd)
                    provenance = "reserved_max"
                else:
                    cost_usd = model.cost_usd(reply.input_tokens, reply.output_tokens)
                    provenance = reply.usage_source
                await budget.settle(
                    reservation,
                    step=step,
                    model_id=model.id,
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    cost_usd=cost_usd,
                    latency_ms=elapsed_ms,
                    returned_model_id=reply.model_id,
                    usage_provenance=provenance,
                    status_code=reply.raw_status_code,
                )
                log_gateway_event(
                    "llm_call",
                    request_id=budget.request_id,
                    step=step,
                    model_id=model.id,
                    attempt=attempts,
                    status=reply.raw_status_code,
                    latency_ms=elapsed_ms,
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    cost_usd=round(cost_usd, 8),
                    usage_source=provenance,
                    breaker=breaker.state(),
                )
                return Attempt(reply, elapsed_ms, cost_usd, provenance)

            stats.failures += 1
            stats.last_error = error.message[:300]
            log.warning("model call failed: %s", stats.last_error)

            if error.category in NON_TRANSIENT_CATEGORIES:
                stats.unavailable_reason = error.category
                if error.category == "context_too_large" and not compacted_once:
                    compacted_once = True
                    cur_messages = compact_messages(cur_messages)
                    cur_est_input = estimate_input_tokens(cur_messages)
                    stats.retries += 1
                    continue
                raise error

            if error.category == "timeout":
                breaker.trip()
                raise error

            breaker.record_failure()
            if error.status == 429:
                limiter.pause(error.retry_after_s or RATE_LIMIT_PAUSE_S)

            delay = self._backoff_delay(attempts, error.retry_after_s)
            rem_deadline = max(0.0, model_deadline - self.clock())
            give_up = (
                not error.retryable
                or attempts > self.settings.max_retries
                or breaker.is_open()
                or delay > model.timeout_s
                or delay >= rem_deadline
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