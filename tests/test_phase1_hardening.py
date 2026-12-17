from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from app.config import DEFAULT_TOTAL_BUDGET_USD, ModelsFile, Settings, load_models, load_selected
from app.errors import AllModelsFailedError, BudgetExceededError
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.llm.providers import redact_secrets
from app.llm.types import Message
from app.main import build_container, create_app
from app.optimize.cli import parse_args as opt_parse_args
from app.evaluation.cli import parse_args as eval_parse_args
from tests.fake_llm import FakeLLM
from tests.test_service import MODELS, SCENARIO, call_plan, make_settings


def test_env_budget_defaults_and_accepts_any_positive(monkeypatch):
    monkeypatch.delenv("TOTAL_BUDGET_USD", raising=False)
    s = Settings.from_env()
    assert s.total_budget_usd == DEFAULT_TOTAL_BUDGET_USD == 5.00

    monkeypatch.setenv("TOTAL_BUDGET_USD", "50")
    assert Settings.from_env().total_budget_usd == 50.0

    monkeypatch.setenv("TOTAL_BUDGET_USD", "0")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_cli_budget_is_whatever_user_passes():
    assert opt_parse_args(["--budget-usd", "5"]).budget_usd == 5.0
    assert opt_parse_args(["--budget-usd", "40"]).budget_usd == 40.0
    assert eval_parse_args(["--budget-usd", "7"]).budget_usd == 7.0
    for bad in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            opt_parse_args(["--budget-usd", bad])


async def test_sqlite_ledger_shared_across_instances_and_processes(tmp_path):
    db_path = tmp_path / "shared_ledger.db"
    ledger_a = BudgetLedger(total_budget_usd=0.30, path=db_path, stage="optimize", stage_budget_usd=0.20)
    ledger_b = BudgetLedger(total_budget_usd=0.30, path=db_path, stage="evaluate")
    try:
        res_a = await ledger_a.reserve(0.15, step="draft", configured_model_id="m1")
        await ledger_a.settle(res_a, 0.12, 100, 50)
        assert ledger_b.spent_usd == pytest.approx(0.12)
        with pytest.raises(BudgetExceededError) as stage_err:
            await ledger_a.reserve(0.10, step="draft", configured_model_id="m1")
        assert stage_err.value.scope == "stage"

        code = (
            "import asyncio; "
            f"from pathlib import Path; from app.llm.budget import BudgetLedger; "
            f"l = BudgetLedger(0.30, Path(r'{db_path}'), stage='serve'); "
            "r = asyncio.run(l.reserve(0.10, step='draft', configured_model_id='m2')); "
            "asyncio.run(l.settle(r, 0.10, 10, 5)); l.close()"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert ledger_a.spent_usd == pytest.approx(0.22)

        with pytest.raises(BudgetExceededError) as total_err:
            await ledger_b.reserve(0.10, step="draft", configured_model_id="m2")
        assert total_err.value.scope == "total"

        with pytest.raises(ValueError):
            ledger_a.reset(confirm=False)
        ledger_a.reset(confirm=True, reason="unit_test")
        assert ledger_a.spent_usd == 0.0
    finally:
        ledger_a.close()
        ledger_b.close()


async def test_post_dispatch_timeout_and_missing_usage_accounted_conservatively(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(id="paid-a", model="paid-a-model", timeout_s=0.5),
            make_model(id="paid-b", model="paid-b-model", api_key_env="TEST_LLM_KEY_B"),
        ]
    )
    fake = FakeLLM(
        model_faults={"paid-a-model": [httpx.ReadTimeout("slow read")]},
        omit_usage_models={"paid-b-model"},
    )
    settings = make_settings(max_retries=0)
    gateway = LLMGateway(models, settings, transport=fake.transport(), backoff_base_s=0.001)
    ledger = BudgetLedger(total_budget_usd=5.0, stage="serve")
    budget = RequestBudget(cap_usd=1.0, ledger=ledger)
    try:
        result = await gateway.complete(
            step="draft",
            chain=["paid-a", "paid-b"],
            messages=[Message("user", "Explain algo rules")],
            budget=budget,
            max_output_tokens=100,
        )
        assert result.model_id == "paid-b"
        assert result.usage_source == "reserved_max"
        assert result.cost_usd > 0
        assert len(budget.ambiguous_calls) == 1
        assert ledger.spent_usd > result.cost_usd
        assert ledger.reserved_usd == 0.0
    finally:
        await gateway.aclose()
        ledger.close()


async def test_auth_and_404_errors_fallback_without_opening_breaker(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(id="bad-auth", model="auth-fail-model"),
            make_model(id="missing-ep", model="not-found-model"),
            make_model(id="ok", model="ok-model", api_key_env="TEST_LLM_KEY_B"),
        ]
    )
    fake = FakeLLM(model_faults={"auth-fail-model": [401], "not-found-model": [404]})
    gateway = LLMGateway(models, make_settings(max_retries=2), transport=fake.transport(), breaker_threshold=1)
    budget = RequestBudget(cap_usd=1.0, ledger=BudgetLedger(5.0))
    try:
        res = await gateway.complete(
            step="draft",
            chain=["bad-auth", "missing-ep", "ok"],
            messages=[Message("user", "hi")],
            budget=budget,
            max_output_tokens=50,
        )
        assert res.model_id == "ok"
        assert gateway.breakers["bad-auth"].state() == "closed"
        assert gateway.breakers["missing-ep"].state() == "closed"
        assert fake.by_model["auth-fail-model"] == 1
        assert fake.by_model["not-found-model"] == 1
    finally:
        await gateway.aclose()


async def test_413_compacts_context_and_529_retries_then_falls_back(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(id="ctx-small", model="ctx-model"),
            make_model(id="anthropic-ol", api="anthropic", base_url="https://fake-ant.test", model="ant-model"),
            make_model(id="backup", model="backup-model", api_key_env="TEST_LLM_KEY_B"),
        ]
    )
    seen_lens: list[int] = []

    def handler(req: httpx.Request, body: dict) -> httpx.Response | None:
        if body["model"] == "ctx-model":
            content_len = len(body["messages"][0]["content"])
            seen_lens.append(content_len)
            if content_len > 9000:
                return httpx.Response(413, json={"error": {"message": "payload too large"}})
        return None

    fake = FakeLLM(custom_handler=handler, model_faults={"ant-model": [529, 529]})
    gateway = LLMGateway(models, make_settings(max_retries=1), transport=fake.transport(), backoff_base_s=0.001)
    budget = RequestBudget(cap_usd=1.0, ledger=BudgetLedger(5.0))
    try:
        r1 = await gateway.complete(
            step="draft", chain=["ctx-small"], messages=[Message("user", "x" * 15000)], budget=budget, max_output_tokens=50
        )
        assert r1.model_id == "ctx-small"
        assert len(seen_lens) == 2 and seen_lens[1] < seen_lens[0]

        r2 = await gateway.complete(
            step="draft", chain=["anthropic-ol", "backup"], messages=[Message("user", "hi")], budget=budget, max_output_tokens=50
        )
        assert r2.model_id == "backup"
        assert fake.by_model["ant-model"] == 2
    finally:
        await gateway.aclose()


async def test_provider_swap_config_only_and_malformed_config_rejected(tmp_path, monkeypatch, shared_index):
    bad_yaml = tmp_path / "bad_models.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({
            "models": [{
                "id": "broken",
                "api": "openai",
                "base_url": "not-a-url",
                "api_key_env": "FAKE_KEY",
                "model": "m",
                "price_per_million_tokens": {"input": -1.0, "output": 1.0},
                "limits": {"requests_per_minute": 10, "tokens_per_minute": 1000},
            }]
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_models(bad_yaml)

    monkeypatch.setenv("FAKE_KEY", "sk-secret-value-123456")
    monkeypatch.setenv("OTHER_KEY", "sk-other-value-123456")
    swapped = {
        "models": [
            {"id": "oai-1", "api": "openai", "base_url": "https://provider-one.test/v1", "api_key_env": "FAKE_KEY",
             "model": "m1", "price_per_million_tokens": {"input": 0.1, "output": 0.2},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}, "roles": ["decompose"]},
            {"id": "ant-1", "api": "anthropic", "base_url": "https://api.anthropic.test", "api_key_env": "OTHER_KEY",
             "model": "m2", "price_per_million_tokens": {"input": 0.2, "output": 0.4},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}, "roles": ["draft"]},
            {"id": "oai-2", "api": "openai", "base_url": "https://provider-two.test/v1", "api_key_env": "FAKE_KEY",
             "model": "m3", "price_per_million_tokens": {"input": 0.15, "output": 0.3},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}, "roles": ["verify"]},
        ]
    }
    settings = make_settings(tmp_path, index_path=shared_index, models=swapped)
    sel = load_selected(settings.selected_config, load_models(settings.models_config))
    assert sel.steps == {"decompose": "oai-1", "draft": "ant-1", "verify": "oai-2"}

    [resp] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert resp.status_code == 200
    used = {m["step"]: m["model"] for m in resp.json()["usage"]["models"]}
    assert used == {"decompose": "oai-1", "draft": "ant-1", "verify": "oai-2"}


async def test_idempotency_replay_conflict_and_single_flight(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "test-key")
    settings = make_settings(tmp_path, index_path=shared_index)
    fake = FakeLLM(latency_s=0.02)
    container = build_container(settings, transport=fake.transport())
    app = create_app(container)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://planner") as client:
            headers = {"Idempotency-Key": "req-key-1"}
            r1, r2 = await asyncio.gather(
                client.post("/v1/plan", json={"scenario": SCENARIO}, headers=headers),
                client.post("/v1/plan", json={"scenario": SCENARIO}, headers=headers),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            assert r1.json()["plan"] == r2.json()["plan"]
            assert container.ledger.calls == 3

            conflict = await client.post(
                "/v1/plan", json={"scenario": SCENARIO + " extra"}, headers=headers
            )
            assert conflict.status_code == 409
            assert conflict.json()["error"]["type"] == "idempotency_conflict"
            assert conflict.headers.get("X-Request-ID")
    finally:
        await container.gateway.aclose()
        container.ledger.close()
        container.idempotency.close()


async def test_60_parallel_requests_fault_injection_stress(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "test-key")
    settings = make_settings(tmp_path, index_path=shared_index, total_budget_usd=5.0, max_cost_per_request_usd=0.25)
    fake = FakeLLM(latency_s=0.005, fail_rate=0.25, fail_status=503)
    responses = await call_plan(settings, fake, [{"scenario": SCENARIO}] * 60)
    assert [r.status_code for r in responses] == [200] * 60
    total_reported = sum(r.json()["usage"]["cost_usd"] for r in responses)
    ledger_data = json.loads(settings.ledger_path.read_text(encoding="utf-8"))
    assert ledger_data["spent_usd"] <= 5.0
    assert ledger_data["spent_usd"] == pytest.approx(total_reported, abs=1e-6)


def test_secret_redaction():
    cleaned = redact_secrets("Authorization: Bearer sk-abc1234567890 and AIzaSyDummyKeyValue12345")
    assert "sk-abc1234567890" not in cleaned
    assert "AIzaSyDummyKeyValue12345" not in cleaned
