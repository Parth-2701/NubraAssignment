from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import ROOT, Settings
from app.main import build_container, create_app
from tests.fake_llm import FakeLLM

MODELS = {
    "judge": "strong",
    "models": [
        {"id": "cheap", "api": "openai", "base_url": "https://fake-openai.test/v1", "api_key_env": "FAKE_KEY",
         "model": "cheap-model", "price_per_million_tokens": {"input": 0.1, "output": 0.2},
         "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
        {"id": "strong", "api": "anthropic", "base_url": "https://fake-anthropic.test", "api_key_env": "FAKE_KEY",
         "model": "strong-model", "price_per_million_tokens": {"input": 1.0, "output": 5.0},
         "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
    ],
}
SCENARIO = "A fintech app with no SEBI registration wants to place orders for its users through a broker API using one shared API key."


def make_settings(tmp_path: Path, **overrides) -> Settings:
    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(overrides.pop("models", MODELS)), encoding="utf-8")
    values = dict(
        models_config=models_path,
        selected_config=tmp_path / "missing-selected.yaml",
        documents_config=ROOT / "config" / "documents.yaml",
        index_path=tmp_path / "index.json",
        ledger_path=tmp_path / "ledger.json",
        total_budget_usd=5.0,
        max_cost_per_request_usd=0.5,
        request_timeout_s=30,
        max_retries=2,
        retrieval_k=8,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def fake_key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "test-key")


async def call_plan(settings: Settings, fake: FakeLLM, payloads: list[dict]) -> list[httpx.Response]:
    container = build_container(settings, transport=fake.transport())
    app = create_app(container)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://planner") as client:
            return await asyncio.gather(*(client.post("/v1/plan", json=p) for p in payloads))
    finally:
        await container.gateway.aclose()


async def test_plan_returns_verified_citations(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["plan"], body
    for step in body["plan"]:
        for c in step["citations"]:
            assert c["document"].endswith((".pdf", ".docx")) and c["page"] >= 1 and c["quote"]
    assert body["not_allowed"] and body["open_questions"]
    assert body["usage"]["cost_usd"] > 0
    assert {m["step"] for m in body["usage"]["models"]} == {"decompose", "draft", "verify"}


async def test_invented_quotes_are_dropped(tmp_path, fake_key, shared_index):
    models = yaml.safe_load(yaml.safe_dump(MODELS))
    models["models"][0]["model"] = "bad-model"
    models["models"] = models["models"][:1]
    models["judge"] = None
    settings = make_settings(tmp_path, index_path=shared_index, models=models)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert response.status_code == 200
    assert response.json()["plan"] == [] and response.json()["not_allowed"] == []


async def test_25_parallel_requests_with_flaky_provider(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index, total_budget_usd=50.0)
    fake = FakeLLM(latency_s=0.01, fail_rate=0.2, fail_status=503)
    responses = await call_plan(settings, fake, [{"scenario": SCENARIO}] * 30)
    assert [r.status_code for r in responses] == [200] * 30
    total = sum(r.json()["usage"]["cost_usd"] for r in responses)
    ledger = yaml.safe_load(settings.ledger_path.read_text(encoding="utf-8"))
    assert ledger["spent_usd"] == pytest.approx(total, abs=1e-6)


async def test_primary_down_falls_back(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index)
    fake = FakeLLM(fail_models={"cheap-model"}, fail_status=500)
    [response] = await call_plan(settings, fake, [{"scenario": SCENARIO}])
    assert response.status_code == 200
    assert {m["model"] for m in response.json()["usage"]["models"]} == {"strong"}


async def test_request_cap_fails_cleanly(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO, "max_cost_usd": 0.0000001}])
    assert response.status_code == 402
    assert response.json()["error"]["type"] == "budget_exceeded"


async def test_total_budget_never_overspent(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index, total_budget_usd=0.01)
    responses = await call_plan(settings, FakeLLM(latency_s=0.01), [{"scenario": SCENARIO}] * 20)
    assert {r.status_code for r in responses} <= {200, 402, 503}
    assert any(r.status_code == 402 for r in responses)
    ledger = yaml.safe_load(settings.ledger_path.read_text(encoding="utf-8"))
    assert ledger["spent_usd"] <= 0.01


async def test_all_providers_down(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index)
    [response] = await call_plan(settings, FakeLLM(fail_rate=1.0, fail_status=503), [{"scenario": SCENARIO}])
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "upstream_unavailable"


async def test_validation_error_shape(tmp_path, fake_key, shared_index):
    settings = make_settings(tmp_path, index_path=shared_index)
    for bad in ("short", "          "):
        [response] = await call_plan(settings, FakeLLM(), [{"scenario": bad}])
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "invalid_request"


def test_load_selected_falls_back_when_models_swapped(tmp_path):
    from app.config import load_models, load_selected

    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(MODELS), encoding="utf-8")
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(
        yaml.safe_dump({"steps": {"decompose": "old-a", "draft": "old-b", "verify": "old-c"}}),
        encoding="utf-8",
    )
    sel = load_selected(selected_path, load_models(models_path))
    assert sel.steps == {"decompose": "cheap", "draft": "cheap", "verify": "cheap"}
    assert sel.chain("draft") == ["cheap", "strong"]


async def test_newly_added_provider_key_is_used_even_with_stale_selected_yaml(tmp_path, monkeypatch, shared_index):
    models = {
        "models": [
            {"id": "cheap", "api": "openai", "base_url": "https://fake-openai.test/v1", "api_key_env": "UNSET_KEY",
             "model": "cheap-model", "price_per_million_tokens": {"input": 0.1, "output": 0.2},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
            {"id": "claude-new", "api": "anthropic", "base_url": "https://fake-anthropic.test/v1",
             "api_key_env": "ANTHROPIC_API_KEY", "model": "claude-model",
             "price_per_million_tokens": {"input": 1.0, "output": 5.0},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
        ]
    }
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(
        yaml.safe_dump({"steps": {"decompose": "cheap", "draft": "cheap", "verify": "cheap"},
                        "fallbacks": {"decompose": [], "draft": [], "verify": []}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("UNSET_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    settings = make_settings(tmp_path, index_path=shared_index, models=models, selected_config=selected_path)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert response.status_code == 200
    assert {m["model"] for m in response.json()["usage"]["models"]} == {"claude-new"}


async def test_single_openrouter_retries_bad_json_instead_of_masking_error(tmp_path, monkeypatch, shared_index):
    from tests import fake_llm

    models = {
        "models": [
            {"id": "gemini-unset", "api": "openai", "base_url": "https://fake-openai.test/v1",
             "api_key_env": "GEMINI_API_KEY", "model": "gemini-model",
             "price_per_million_tokens": {"input": 0.1, "output": 0.4},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
            {"id": "openrouter-free", "api": "openai", "base_url": "https://fake-openai.test/v1",
             "api_key_env": "OPENROUTER_API_KEY", "model": "openrouter/free",
             "price_per_million_tokens": {"input": 0.0, "output": 0.0},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000},
             "supports_json_mode": False},
        ]
    }
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(
        yaml.safe_dump({"steps": {"decompose": "gemini-unset", "draft": "gemini-unset", "verify": "gemini-unset"},
                        "fallbacks": {"decompose": [], "draft": [], "verify": []}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    original = fake_llm.respond
    draft_calls = 0

    def flaky_json(system, user, bad):
        nonlocal draft_calls
        if system.startswith("You are a senior compliance analyst"):
            draft_calls += 1
            if draft_calls == 1:
                return "not valid json"
        return original(system, user, bad)

    monkeypatch.setattr(fake_llm, "respond", flaky_json)
    settings = make_settings(tmp_path, index_path=shared_index, models=models, selected_config=selected_path)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert response.status_code == 200
    assert [m["model"] for m in response.json()["usage"]["models"] if m["step"] == "draft"] == [
        "openrouter-free", "openrouter-free", "openrouter-free",
    ]


async def test_gemini_preferred_over_openrouter_and_openai_works_when_supplied(tmp_path, monkeypatch, shared_index):
    models = {
        "models": [
            {"id": "gemini-pref", "api": "openai", "base_url": "https://fake-openai.test/v1",
             "api_key_env": "GEMINI_API_KEY", "model": "gemini-model",
             "price_per_million_tokens": {"input": 0.12, "output": 0.45},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
            {"id": "openai-company", "api": "openai", "base_url": "https://fake-openai.test/v1",
             "api_key_env": "OPENAI_API_KEY", "model": "gpt-company",
             "price_per_million_tokens": {"input": 0.15, "output": 0.60},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
            {"id": "openrouter-free", "api": "openai", "base_url": "https://fake-openai.test/v1",
             "api_key_env": "OPENROUTER_API_KEY", "model": "openrouter/free",
             "price_per_million_tokens": {"input": 0.0, "output": 0.0},
             "limits": {"requests_per_minute": 1000, "tokens_per_minute": 5_000_000}},
        ]
    }
    selected_path = tmp_path / "selected.yaml"
    selected_path.write_text(
        yaml.safe_dump({"steps": {"decompose": "gemini-pref", "draft": "gemini-pref", "verify": "gemini-pref"},
                        "fallbacks": {"decompose": [], "draft": [], "verify": []}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
    settings = make_settings(tmp_path, index_path=shared_index, models=models, selected_config=selected_path)
    [preferred] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert preferred.status_code == 200
    assert {m["model"] for m in preferred.json()["usage"]["models"]} == {"gemini-pref"}

    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    [openai_only] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert openai_only.status_code == 200
    assert {m["model"] for m in openai_only.json()["usage"]["models"]} == {"openai-company"}


async def test_missing_all_keys_starts_health_and_errors_clearly(tmp_path, monkeypatch, shared_index):
    monkeypatch.delenv("FAKE_KEY", raising=False)
    settings = make_settings(tmp_path, index_path=shared_index)
    container = build_container(settings, transport=FakeLLM().transport())
    app = create_app(container)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://planner") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            plan = await client.post("/v1/plan", json={"scenario": SCENARIO})
            assert plan.status_code == 503
            assert "FAKE_KEY is not set" in plan.json()["error"]["message"]
    finally:
        await container.gateway.aclose()


async def test_empty_draft_is_retried_on_next_model(tmp_path, fake_key, shared_index):
    models = yaml.safe_load(yaml.safe_dump(MODELS))
    models["models"][0]["model"] = "bad-model"
    settings = make_settings(tmp_path, index_path=shared_index, models=models)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    assert response.status_code == 200
    body = response.json()
    assert body["plan"]
    assert [m["model"] for m in body["usage"]["models"] if m["step"] == "draft"][:2] == ["cheap", "strong"]


def test_extra_body_and_dotenv(tmp_path, monkeypatch):
    from app.config import ModelConfig, load_dotenv
    from app.llm.providers import OpenAIProvider

    env = tmp_path / ".env"
    env.write_text('export DOTENV_KEY_A = "abc"\n# comment\nDOTENV_KEY_B=\'x\'\n', encoding="utf-8")
    monkeypatch.delenv("DOTENV_KEY_A", raising=False)
    monkeypatch.setenv("DOTENV_KEY_B", "already-set")
    load_dotenv(env)
    import os
    assert os.environ["DOTENV_KEY_A"] == "abc" and os.environ["DOTENV_KEY_B"] == "already-set"
    model = ModelConfig.model_validate({**MODELS["models"][0], "api_key_env": "DOTENV_KEY_A", "extra_body": {"reasoning_effort": "low"}})
    assert model.api_key() == "abc"
    payload = OpenAIProvider(model, None).build_payload([], 10, 0.0, json_mode=True)
    assert payload["reasoning_effort"] == "low"


async def test_open_questions_trigger_one_refine_draft(tmp_path, fake_key, shared_index):
    on = make_settings(tmp_path, index_path=shared_index, refine_open_questions=True)
    off = make_settings(tmp_path, index_path=shared_index)
    [with_refine] = await call_plan(on, FakeLLM(), [{"scenario": SCENARIO}])
    [without] = await call_plan(off, FakeLLM(), [{"scenario": SCENARIO}])
    drafts = lambda r: [m for m in r.json()["usage"]["models"] if m["step"] == "draft"]
    assert len(drafts(with_refine)) == 3 and len(drafts(without)) == 2
    assert with_refine.json()["plan"] and without.json()["plan"]


async def test_answer_with_no_verified_claims_explains_itself(tmp_path, fake_key, shared_index, monkeypatch):
    import json as json_module

    from tests import fake_llm

    original = fake_llm.respond

    def no_open_questions(system, user, bad):
        text = original(system, user, bad)
        if system.startswith("You are a senior compliance analyst"):
            data = json_module.loads(text)
            data["open_questions"] = []
            return json_module.dumps(data)
        return text

    monkeypatch.setattr(fake_llm, "respond", no_open_questions)
    models = yaml.safe_load(yaml.safe_dump(MODELS))
    models["models"][0]["model"] = "bad-model"
    models["models"] = models["models"][:1]
    models["judge"] = None
    settings = make_settings(tmp_path, index_path=shared_index, models=models)
    [response] = await call_plan(settings, FakeLLM(), [{"scenario": SCENARIO}])
    body = response.json()
    assert response.status_code == 200 and body["plan"] == [] and body["not_allowed"] == []
    assert len(body["open_questions"]) == 1 and "could not be verified" in body["open_questions"][0]["why_unclear"]
