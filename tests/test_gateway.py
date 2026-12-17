from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from app.config import ModelsFile
from app.errors import AllModelsFailedError, BudgetExceededError
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.llm.types import Message

MESSAGES = [Message("system", "Be brief."), Message("user", "Plan it.")]


def openai_ok(text: str = "done", prompt_tokens: int = 100, completion_tokens: int = 20) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        },
    )


def model_of(request: httpx.Request) -> str:
    return json.loads(request.content)["model"]


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)
        self.now += max(seconds, 0.0)
        await asyncio.sleep(0)


@pytest.fixture
def two_models(make_model) -> ModelsFile:
    return ModelsFile(
        models=[
            make_model(id="primary", model="primary-model"),
            make_model(
                id="backup",
                model="backup-model",
                api_key_env="TEST_LLM_KEY_B",
                price_per_million_tokens={"input": 0.5, "output": 1.0},
            ),
        ]
    )


def make_gateway(models, settings, handler, sleep=None, **options) -> LLMGateway:
    sleep = sleep or RecordingSleep()
    options.setdefault("clock", sleep.clock)
    return LLMGateway(
        models,
        settings,
        transport=httpx.MockTransport(handler),
        backoff_base_s=0.001,
        sleep=sleep,
        **options,
    )


def fresh_budget(cap: float = 1.0, total: float = 10.0) -> RequestBudget:
    return RequestBudget(cap_usd=cap, ledger=BudgetLedger(total_budget_usd=total))


async def test_retries_429_and_500_then_succeeds(two_models, make_settings, api_keys):
    responses = iter([httpx.Response(429, headers={"retry-after": "2"}), httpx.Response(500), openai_ok()])
    sleep = RecordingSleep()
    gateway = make_gateway(two_models, make_settings(), lambda request: next(responses), sleep=sleep)
    budget = fresh_budget()

    result = await gateway.complete(step="draft", chain=["primary"], messages=MESSAGES, budget=budget, max_output_tokens=200)
    await gateway.aclose()

    assert result.model_id == "primary"
    assert result.attempts == 3
    assert result.fallbacks_used == []
    assert sleep.delays[0] >= 2.0
    assert sleep.delays[1] < 2.0
    assert gateway.stats()["primary"] == {"calls": 3, "failures": 2, "retries": 2, "fallbacks": 0, "breaker": "closed", "last_error": "primary: HTTP 500: "}
    assert result.cost_usd == pytest.approx((100 * 1.0 + 20 * 2.0) / 1_000_000)
    assert budget.spent_usd == pytest.approx(result.cost_usd)
    assert budget.reserved_usd == 0.0


async def test_non_retryable_error_falls_back_immediately(two_models, make_settings, api_keys):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad") if model_of(request) == "primary-model" else openai_ok()

    gateway = make_gateway(two_models, make_settings(), handler)
    result = await gateway.complete(
        step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=200
    )
    await gateway.aclose()

    assert result.model_id == "backup"
    assert result.fallbacks_used == ["primary"]
    assert gateway.stats()["primary"]["calls"] == 1
    assert gateway.stats()["backup"]["fallbacks"] == 1


async def test_timeout_falls_back_to_second_model(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(id="slow", model="slow-model", timeout_s=0.05),
            make_model(id="fast", model="fast-model", api_key_env="TEST_LLM_KEY_B"),
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        if model_of(request) == "slow-model":
            await asyncio.sleep(1)
        return openai_ok()

    gateway = make_gateway(models, make_settings(max_retries=1), handler)
    budget = fresh_budget()
    result = await gateway.complete(step="verify", chain=["slow", "fast"], messages=MESSAGES, budget=budget, max_output_tokens=100)
    await gateway.aclose()

    assert result.model_id == "fast"
    assert result.attempts == 2
    assert gateway.stats()["slow"]["failures"] == 1
    assert [c.model_id for c in budget.calls] == ["fast"]


async def test_circuit_breaker_opens_and_skips_model(two_models, make_settings, api_keys):
    primary_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        if model_of(request) == "primary-model":
            primary_calls += 1
            return httpx.Response(503)
        return openai_ok()

    gateway = make_gateway(two_models, make_settings(max_retries=10), handler)
    first = await gateway.complete(
        step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=100
    )
    second = await gateway.complete(
        step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=100
    )
    await gateway.aclose()

    assert first.model_id == second.model_id == "backup"
    assert primary_calls == 5
    assert gateway.stats()["primary"]["breaker"] == "open"


async def test_breaker_half_opens_after_cooldown(two_models, make_settings, api_keys):
    now = [0.0]
    gateway = make_gateway(two_models, make_settings(), lambda r: openai_ok(), clock=lambda: now[0])
    breaker = gateway.breakers["primary"]
    for _ in range(5):
        breaker.record_failure()

    assert breaker.state() == "open"
    now[0] = 31.0
    assert breaker.state() == "half_open"
    result = await gateway.complete(
        step="draft", chain=["primary"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=100
    )
    await gateway.aclose()
    assert result.model_id == "primary"
    assert breaker.state() == "closed"


async def test_models_without_key_are_skipped_but_localhost_allowed(make_model, make_settings, monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    monkeypatch.delenv("MISSING_KEY", raising=False)
    models = ModelsFile(
        models=[
            make_model(id="cloud", api="anthropic", api_key_env="MISSING_KEY"),
            make_model(id="local", base_url="http://localhost:11434/v1", api_key_env="MISSING_KEY"),
        ]
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return openai_ok()

    gateway = make_gateway(models, make_settings(), handler)
    result = await gateway.complete(
        step="draft", chain=["cloud", "local"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=100
    )
    await gateway.aclose()

    assert result.model_id == "local"
    assert len(seen) == 1
    assert "authorization" not in seen[0].headers


async def test_all_models_failing_raises(two_models, make_settings, api_keys):
    gateway = make_gateway(two_models, make_settings(max_retries=1), lambda r: httpx.Response(500))
    budget = fresh_budget()
    with pytest.raises(AllModelsFailedError):
        await gateway.complete(step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=budget, max_output_tokens=100)
    await gateway.aclose()

    assert budget.spent_usd == 0.0
    assert budget.reserved_usd == 0.0
    assert budget.ledger.reserved_usd == 0.0


async def test_budget_skips_expensive_model_for_cheaper_one(two_models, make_settings, api_keys):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(model_of(request))
        return openai_ok()

    gateway = make_gateway(two_models, make_settings(), handler)
    primary_worst = two_models.models[0].cost_usd(0, 1000)
    budget = fresh_budget(cap=primary_worst * 0.9)
    result = await gateway.complete(
        step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=budget, max_output_tokens=1000
    )
    await gateway.aclose()

    assert result.model_id == "backup"
    assert seen == ["backup-model"]
    assert gateway.stats()["backup"]["fallbacks"] == 0


async def test_budget_exceeded_when_no_model_fits(two_models, make_settings, api_keys):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return openai_ok()

    gateway = make_gateway(two_models, make_settings(), handler)
    with pytest.raises(BudgetExceededError) as info:
        await gateway.complete(
            step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=fresh_budget(cap=0.0001), max_output_tokens=1000
        )
    await gateway.aclose()

    assert info.value.scope == "request"
    assert calls == 0


async def test_rate_limit_wait_beyond_timeout_falls_back(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(id="tiny", model="tiny-model", limits={"requests_per_minute": 1, "tokens_per_minute": 100000}),
            make_model(id="big", model="big-model", api_key_env="TEST_LLM_KEY_B"),
        ]
    )
    gateway = make_gateway(models, make_settings(), lambda r: openai_ok())
    first = await gateway.complete(step="draft", chain=["tiny", "big"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    second = await gateway.complete(step="draft", chain=["tiny", "big"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    await gateway.aclose()

    assert (first.model_id, second.model_id) == ("tiny", "big")


async def test_30_parallel_calls_with_flaky_provider(two_models, make_settings, api_keys, tmp_path):
    rng = random.Random(7)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(rng.uniform(0, 0.005))
        roll = rng.random()
        if model_of(request) == "primary-model" and roll < 0.4:
            return httpx.Response(rng.choice([429, 500, 502, 503]))
        tokens = rng.randint(50, 500)
        return openai_ok(prompt_tokens=tokens, completion_tokens=tokens // 5)

    settings = make_settings(max_retries=2)
    gateway = make_gateway(two_models, settings, handler, breaker_threshold=1000)
    ledger = BudgetLedger(total_budget_usd=settings.total_budget_usd, path=settings.ledger_path)

    async def one_request(i: int) -> RequestBudget:
        budget = RequestBudget(cap_usd=0.10, ledger=ledger)
        for step in ("decompose", "draft", "verify"):
            await gateway.complete(
                step=step, chain=["primary", "backup"], messages=MESSAGES, budget=budget, max_output_tokens=300
            )
        return budget

    budgets = await asyncio.gather(*(one_request(i) for i in range(30)))
    await gateway.aclose()

    assert all(len(b.calls) == 3 for b in budgets)
    assert ledger.calls == 90
    assert ledger.spent_usd == pytest.approx(sum(b.spent_usd for b in budgets), abs=1e-9)
    assert ledger.input_tokens == sum(b.input_tokens for b in budgets)
    assert ledger.output_tokens == sum(b.output_tokens for b in budgets)
    assert ledger.reserved_usd == 0.0
    assert sum(s["retries"] for s in gateway.stats().values()) > 0
    reloaded = BudgetLedger(total_budget_usd=settings.total_budget_usd, path=settings.ledger_path)
    assert reloaded.calls == 90
    assert reloaded.spent_usd == pytest.approx(ledger.spent_usd, abs=1e-9)


async def test_rate_limited_model_is_paused_and_traffic_spills_over(two_models, make_settings, api_keys):
    hits = {"primary-model": 0, "backup-model": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        model = model_of(request)
        hits[model] += 1
        if model == "primary-model":
            return httpx.Response(429, headers={"retry-after": "30"})
        return openai_ok()

    gateway = make_gateway(two_models, make_settings(max_queue_wait_s=10.0), handler)
    with pytest.raises(AllModelsFailedError):
        await gateway.complete(step="draft", chain=["primary"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    result = await gateway.complete(
        step="draft", chain=["primary", "backup"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50
    )
    await gateway.aclose()
    assert result.model_id == "backup"
    assert hits["primary-model"] == 1
    assert "429" in gateway.stats()["primary"]["last_error"]


async def test_when_every_model_is_busy_the_call_waits_instead_of_failing(make_model, make_settings, api_keys):
    one_per_minute = {"requests_per_minute": 1, "tokens_per_minute": 10_000_000}
    models = ModelsFile(models=[
        make_model(id="a", model="a-model", limits=one_per_minute, timeout_s=90.0),
        make_model(id="b", model="b-model", api_key_env="TEST_LLM_KEY_B", limits=one_per_minute, timeout_s=90.0),
    ])
    sleep = RecordingSleep()
    gateway = make_gateway(models, make_settings(max_queue_wait_s=10.0), lambda request: openai_ok(), sleep=sleep)
    chain = ["a", "b"]
    first = await gateway.complete(step="draft", chain=chain, messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    second = await gateway.complete(step="draft", chain=chain, messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    third = await gateway.complete(step="draft", chain=chain, messages=MESSAGES, budget=fresh_budget(), max_output_tokens=50)
    await gateway.aclose()
    assert (first.model_id, second.model_id, third.model_id) == ("a", "b", "a")
    assert sum(sleep.delays) >= 59.0


async def test_model_whose_token_limit_cannot_fit_the_request_is_skipped(make_model, make_settings, api_keys):
    hits = []
    models = ModelsFile(models=[
        make_model(id="tiny", model="tiny-model", limits={"requests_per_minute": 100, "tokens_per_minute": 500}),
        make_model(id="big", model="big-model", api_key_env="TEST_LLM_KEY_B"),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(model_of(request))
        return openai_ok()

    gateway = make_gateway(models, make_settings(), handler)
    result = await gateway.complete(step="draft", chain=["tiny", "big"], messages=MESSAGES, budget=fresh_budget(), max_output_tokens=800)
    await gateway.aclose()
    assert result.model_id == "big" and hits == ["big-model"]
