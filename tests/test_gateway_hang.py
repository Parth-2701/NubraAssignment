from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from app.config import ModelsFile
from app.errors import AllModelsFailedError
from app.llm import gateway as gateway_module
from tests.fake_llm import FakeLLM
from tests.test_gateway import MESSAGES, fresh_budget, make_gateway, model_of, openai_ok
from tests.test_service import SCENARIO, call_plan, fake_key, make_settings as make_service_settings  # noqa: F401

DEADLINE_S = 2.0


@pytest.fixture(autouse=True)
def small_floor(monkeypatch):
    monkeypatch.setattr(gateway_module, "MIN_CALL_TIMEOUT_S", 0.05)


@pytest.fixture
def three_models(make_model) -> ModelsFile:
    return ModelsFile(
        models=[
            make_model(id="first", model="first-model"),
            make_model(id="second", model="second-model", api_key_env="TEST_LLM_KEY_B"),
            make_model(id="third", model="third-model", api_key_env="TEST_LLM_KEY_C"),
        ]
    )


def hanging_handler(hanging: set[str], seen: list[str]):
    async def handler(request: httpx.Request) -> httpx.Response:
        model = model_of(request)
        seen.append(model)
        if model in hanging:
            await asyncio.Event().wait()
        return openai_ok(model)

    return handler


async def run(gateway, chain, budget, step="draft"):
    return await gateway.complete(
        step=step,
        chain=chain,
        messages=MESSAGES,
        budget=budget,
        max_output_tokens=100,
        deadline=time.monotonic() + DEADLINE_S,
    )


async def test_hanging_primary_is_called_once_and_backup_answers(three_models, make_settings, api_keys, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY_C", "k")
    seen: list[str] = []
    gateway = make_gateway(three_models, make_settings(max_retries=5), hanging_handler({"first-model"}, seen), clock=time.monotonic)
    budget = fresh_budget()
    started = time.monotonic()

    result = await run(gateway, ["first", "second"], budget)
    await gateway.aclose()

    assert result.model_id == "second"
    assert result.fallbacks_used == ["first"]
    assert seen == ["first-model", "second-model"]
    assert time.monotonic() - started < DEADLINE_S
    assert budget.reserved_usd == 0.0
    assert budget.ledger.reserved_usd == 0.0


async def test_two_hanging_models_third_answers(three_models, make_settings, api_keys, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY_C", "k")
    seen: list[str] = []
    gateway = make_gateway(
        three_models, make_settings(max_retries=5), hanging_handler({"first-model", "second-model"}, seen), clock=time.monotonic
    )
    started = time.monotonic()

    result = await run(gateway, ["first", "second", "third"], fresh_budget())
    await gateway.aclose()

    assert result.model_id == "third"
    assert seen == ["first-model", "second-model", "third-model"]
    assert time.monotonic() - started < DEADLINE_S


async def test_all_models_hanging_fails_cleanly_inside_deadline(three_models, make_settings, api_keys, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY_C", "k")
    seen: list[str] = []
    hanging = {"first-model", "second-model", "third-model"}
    gateway = make_gateway(three_models, make_settings(max_retries=5), hanging_handler(hanging, seen), clock=time.monotonic)
    budget = fresh_budget()
    started = time.monotonic()

    with pytest.raises(AllModelsFailedError) as info:
        await run(gateway, ["first", "second", "third"], budget)
    await gateway.aclose()

    assert info.value.status_code == 504
    assert sorted(seen) == sorted(hanging)
    assert time.monotonic() - started < DEADLINE_S
    assert budget.reserved_usd == 0.0
    assert budget.ledger.reserved_usd == 0.0


async def test_next_call_skips_hung_model_during_cooldown(three_models, make_settings, api_keys):
    seen: list[str] = []
    gateway = make_gateway(three_models, make_settings(), hanging_handler({"first-model"}, seen), clock=time.monotonic)

    await run(gateway, ["first", "second"], fresh_budget())
    started = time.monotonic()
    second_call = await run(gateway, ["first", "second"], fresh_budget())
    await gateway.aclose()

    assert second_call.model_id == "second"
    assert seen == ["first-model", "second-model", "second-model"]
    assert gateway.stats()["first"]["breaker"] == "open"
    assert time.monotonic() - started < 0.05


async def test_budget_totals_exact_after_hangs(three_models, make_settings, api_keys):
    seen: list[str] = []
    gateway = make_gateway(three_models, make_settings(), hanging_handler({"first-model"}, seen), clock=time.monotonic)
    budget = fresh_budget()

    result = await run(gateway, ["first", "second"], budget)
    await gateway.aclose()

    assert budget.reserved_usd == 0.0
    assert budget.ledger.reserved_usd == 0.0
    assert budget.spent_usd >= result.cost_usd
    assert budget.ledger.spent_usd == pytest.approx(budget.spent_usd)
    assert budget.spent_usd <= budget.cap_usd


async def test_non_timeout_errors_still_retry_same_model(three_models, make_settings, api_keys):
    responses = iter([httpx.Response(503), openai_ok()])
    gateway = make_gateway(three_models, make_settings(max_retries=2), lambda r: next(responses), clock=time.monotonic)

    result = await run(gateway, ["first", "second"], fresh_budget())
    await gateway.aclose()

    assert result.model_id == "first"
    assert result.attempts == 2


async def test_step_window_limits_hanging_primary(three_models, make_settings, api_keys):
    seen: list[str] = []
    gateway = make_gateway(three_models, make_settings(), hanging_handler({"first-model"}, seen), clock=time.monotonic)
    started = time.monotonic()

    await run(gateway, ["first", "second"], fresh_budget(), step="decompose")
    await gateway.aclose()

    assert time.monotonic() - started < DEADLINE_S * gateway_module.STEP_DEADLINE_SHARE["decompose"]


async def test_service_answers_when_primary_model_hangs(tmp_path, fake_key, shared_index, monkeypatch):
    monkeypatch.setattr(gateway_module, "MIN_CALL_TIMEOUT_S", 0.3)
    settings = make_service_settings(tmp_path, index_path=shared_index, request_timeout_s=6)
    fake = FakeLLM(hang_models={"cheap-model"})

    [response] = await call_plan(settings, fake, [{"scenario": SCENARIO}])

    assert response.status_code == 200, response.text
    assert response.json()["plan"]
    assert "cheap" not in str(response.json()["usage"]["models"])
