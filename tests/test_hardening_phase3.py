from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from app.config import ModelsFile, get_settings, load_models, models_config_hash
from app.errors import BudgetExceededError, ModelBusyError
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.llm.ratelimit import RateLimiter
from app.llm.types import Message
from app.main import build_container, create_app
from scripts import smoke_live
from tests.fake_llm import FakeLLM
from tests.test_gateway import MESSAGES, RecordingSleep, fresh_budget, make_gateway, openai_ok
from tests.test_service import MODELS, SCENARIO, make_settings


async def test_quota_group_throttles_shared_aliases_and_records_actual_tokens(make_model, make_settings, api_keys):
    models = ModelsFile.model_validate(
        {
            "version": 1,
            "quota_groups": {"shared_key": {"requests_per_minute": 2, "tokens_per_minute": 5000}},
            "models": [
                make_model(
                    id="alias-a",
                    model="alias-a-model",
                    quota_group="shared_key",
                    limits={"requests_per_minute": 100, "tokens_per_minute": 100000},
                ).model_dump(),
                make_model(
                    id="alias-b",
                    model="alias-b-model",
                    quota_group="shared_key",
                    limits={"requests_per_minute": 100, "tokens_per_minute": 100000},
                ).model_dump(),
            ],
        }
    )

    sleep = RecordingSleep()
    gateway = make_gateway(
        models,
        make_settings(max_queue_wait_s=120.0),
        lambda req: openai_ok(prompt_tokens=80, completion_tokens=20),
        sleep=sleep,
    )
    ledger = BudgetLedger(total_budget_usd=5.0)
    try:
        chains = [["alias-a"], ["alias-b"], ["alias-a"], ["alias-b"]]
        results = await asyncio.gather(
            *(
                gateway.complete(
                    step="draft",
                    chain=chain,
                    messages=MESSAGES,
                    budget=RequestBudget(cap_usd=1.0, ledger=ledger),
                    max_output_tokens=100,
                )
                for chain in chains
            )
        )
        assert len(results) == 4
        # 4 calls across two aliases sharing RPM=2 must spill into window >= 60s.
        assert sleep.now >= 60.0
        qstats = gateway.quota_group_stats()
        assert qstats["shared_key"]["rpm_limit"] == 2
        assert qstats["shared_key"]["waits"] >= 1
        assert qstats["shared_key"]["active_tpm"] <= 400
    finally:
        await gateway.aclose()
        ledger.close()


async def test_quota_group_tpm_preflight_and_rollback_on_busy(make_model, make_settings, api_keys):
    # Unknown quota_group rejected when quota_groups mapping is explicitly declared.
    with pytest.raises(ValidationError, match="unknown quota_group"):
        ModelsFile.model_validate(
            {
                "version": 1,
                "quota_groups": {"known": {"requests_per_minute": 10, "tokens_per_minute": 10000}},
                "models": [make_model(id="m1", quota_group="typo_group").model_dump()],
            }
        )

    # Real config/models.yaml stays valid and compatible with config/selected.yaml hash.
    real_models = load_models(Path("config/models.yaml"))
    assert "gemini_free" in real_models.quota_groups
    assert "groq_free" in real_models.quota_groups
    selected_raw = yaml.safe_load(Path("config/selected.yaml").read_text(encoding="utf-8"))
    assert selected_raw["optimized"]["models_hash"] == models_config_hash(real_models)

    models = ModelsFile.model_validate(
        {
            "version": 1,
            "quota_groups": {"tight_group": {"requests_per_minute": 10, "tokens_per_minute": 150}},
            "models": [
                make_model(
                    id="big-model",
                    model="big-m",
                    quota_group="tight_group",
                    limits={"requests_per_minute": 1, "tokens_per_minute": 50000},
                ).model_dump(),
                make_model(
                    id="fallback-model",
                    model="fb-m",
                    limits={"requests_per_minute": 10, "tokens_per_minute": 50000},
                ).model_dump(),
            ],
        }
    )
    sleep = RecordingSleep()
    gateway = make_gateway(models, make_settings(), lambda req: openai_ok(), sleep=sleep)
    try:
        # Pre-flight group TPM limit rejects big-model (>150 tokens) and routes cleanly to fallback-model.
        res = await gateway.complete(
            step="draft",
            chain=["big-model", "fallback-model"],
            messages=MESSAGES,
            budget=fresh_budget(),
            max_output_tokens=145,
        )
        assert res.model_id == "fallback-model"

        # If group_limiter acquires a ticket and per-model limiter rejects with ModelBusyError,
        # the group_limiter ticket MUST be released immediately (zero slot leak).
        model_a = models.by_id()["big-model"]
        await gateway.limiters["big-model"].acquire(10, max_wait_s=0)
        with pytest.raises(ModelBusyError):
            await gateway._acquire_limiters(model_a, 10, max_wait_s=0.0)
        assert gateway.group_limiters["tight_group"].usage() == (0, 0)
    finally:
        await gateway.aclose()


async def test_health_credentials_usage_and_smoke_live_cli(tmp_path, monkeypatch, shared_index):
    monkeypatch.delenv("FAKE_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL", "")
    monkeypatch.setenv("RERANKER_ENABLED", "0")
    settings = make_settings(tmp_path, index_path=shared_index, embedding_model="", reranker_enabled=False)
    container = build_container(settings, transport=FakeLLM().transport())
    app = create_app(container)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://planner") as client:
            assert (await client.get("/healthz")).status_code == 200
            readyz = await client.get("/readyz")
            assert readyz.status_code == 503
            health = (await client.get("/health")).json()
            assert health["ready"] is False
            assert health["credentials"] == {"FAKE_KEY": False}
            usage = (await client.get("/v1/usage")).json()
            assert "quota_groups" in usage
            plan = await client.post("/v1/plan", json={"scenario": SCENARIO})
            assert plan.status_code == 503
    finally:
        await container.gateway.aclose()
        container.ledger.close()
        container.idempotency.close()

    # smoke_live validation guards + clean 1-request in-process smoke run with FakeLLM transport.
    with pytest.raises(SystemExit):
        smoke_live.parse_args(["--requests", "0"])
    with pytest.raises(SystemExit):
        smoke_live.parse_args(["--requests", "6"])
    with pytest.raises(SystemExit):
        smoke_live.parse_args(["--max-cost-usd", "1.0"])

    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(MODELS), encoding="utf-8")
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(
        yaml.safe_dump({"steps": {"decompose": "cheap", "draft": "cheap", "verify": "cheap"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FAKE_KEY", "sk-secret-value-never-leaked")
    monkeypatch.setenv("MODELS_CONFIG", str(models_path))
    monkeypatch.setenv("SELECTED_CONFIG", str(selected_path))
    monkeypatch.setenv("INDEX_PATH", str(shared_index))
    monkeypatch.setenv("LEDGER_PATH", str(tmp_path / "smoke_ledger.db"))
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(tmp_path / "smoke_idem.db"))
    get_settings.cache_clear()
    try:
        args = smoke_live.parse_args(["--requests", "1", "--max-cost-usd", "0.05", "--scenario", SCENARIO])
        rc, payload = await smoke_live.run_smoke(args, transport=FakeLLM().transport())
        assert rc == 0, payload
        assert payload["ok"] is True
        assert payload["requests"] == 1
        assert payload["credentials"] == {"FAKE_KEY": True}
        assert "sk-secret-value-never-leaked" not in json.dumps(payload)
    finally:
        get_settings.cache_clear()


async def test_anthropic_openai_retry_and_fallback_contract(make_model, make_settings, api_keys):
    models = ModelsFile(
        models=[
            make_model(
                id="anth-primary",
                api="anthropic",
                base_url="https://api.anthropic.com",
                model="claude-test",
                timeout_s=10.0,
            ),
            make_model(
                id="oai-backup",
                api="openai",
                base_url="https://api.openai.com/v1",
                api_key_env="TEST_LLM_KEY_B",
                model="oai-test",
                timeout_s=10.0,
            ),
        ]
    )
    seen_headers: list[dict[str, str]] = []
    anth_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal anth_calls
        if "anthropic.com" in str(request.url):
            anth_calls += 1
            seen_headers.append(dict(request.headers))
            if anth_calls == 1:
                return httpx.Response(429, headers={"retry-after": "1"}, text="rate limited")
            return httpx.Response(529, text="overloaded")
        return openai_ok(text="fallback ok", prompt_tokens=60, completion_tokens=15)

    sleep = RecordingSleep()
    gateway = make_gateway(models, make_settings(max_retries=1), handler, sleep=sleep)
    try:
        res = await gateway.complete(
            step="draft",
            chain=["anth-primary", "oai-backup"],
            messages=MESSAGES,
            budget=fresh_budget(),
            max_output_tokens=100,
        )
        assert res.model_id == "oai-backup"
        assert res.text == "fallback ok"
        assert res.fallbacks_used == ["anth-primary"]
        assert anth_calls == 2
        assert seen_headers[0]["x-api-key"] == "sk-test"
        assert seen_headers[0]["anthropic-version"] == "2023-06-01"
        assert sleep.delays[0] >= 1.0
    finally:
        await gateway.aclose()


@pytest.mark.live
def test_live_marker_smoke_placeholder():
    """Marker-only placeholder proving `-m 'not live'` cleanly separates live tests."""
    assert True
