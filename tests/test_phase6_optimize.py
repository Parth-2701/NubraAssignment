from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from app.config import ModelConfig, ModelsFile, get_settings, load_selected, models_config_hash
from app.evaluation.scenarios import load_scenarios
from app.optimize.cli import parse_args, run as optimize_cli_run
from app.optimize.search import ModelSearch
from app.bootstrap import build_offline_stack
from tests.fake_llm import FakeLLM
from tests.test_optimize import MODELS, write_inputs
from tests.test_service import make_settings


def test_openrouter_rejects_paid_model_configs():
    with pytest.raises(ValidationError, match="openrouter/free"):
        ModelConfig(
            id="or-paid",
            enabled=True,
            api="openai",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            model="openai/gpt-4o",
            price_per_million_tokens={"input": 2.5, "output": 10.0},
            limits={"requests_per_minute": 10, "tokens_per_minute": 10000},
        )

    with pytest.raises(ValidationError, match="\\$0\\.00 pricing"):
        ModelConfig(
            id="or-bad-price",
            enabled=True,
            api="openai",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            model="meta/llama:free",
            price_per_million_tokens={"input": 0.1, "output": 0.1},
            limits={"requests_per_minute": 10, "tokens_per_minute": 10000},
        )

    free_cfg = ModelConfig(
        id="or-free",
        enabled=True,
        api="openai",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        model="openrouter/free",
        price_per_million_tokens={"input": 0.0, "output": 0.0},
        limits={"requests_per_minute": 10, "tokens_per_minute": 10000},
    )
    assert free_cfg.model == "openrouter/free"


async def test_optimizer_never_overwrites_selected_on_fail_or_exploratory(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "k")
    monkeypatch.setenv("INDEX_PATH", str(shared_index))
    monkeypatch.setenv("LEDGER_PATH", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(tmp_path / "idempotency.db"))

    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(MODELS), encoding="utf-8")
    eval_path = write_inputs(tmp_path)

    selected_path = tmp_path / "config" / "selected.yaml"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel = "steps:\n  decompose: big\n  draft: big\n  verify: big\n"
    selected_path.write_text(sentinel, encoding="utf-8")

    report_path = tmp_path / "reports" / "optimize.csv"
    get_settings.cache_clear()
    try:
        # Exploratory run (< 0.80) must write selected_best_effort.yaml and keep selected.yaml untouched.
        args = parse_args(
            [
                "--eval", str(eval_path),
                "--models", str(models_path),
                "--selected-out", str(selected_path),
                "--report", str(report_path),
                "--min-quality", "0.70",
                "--budget-usd", "2.00",
                "--screen-size", "2",
            ]
        )
        fake = FakeLLM()
        rc = await optimize_cli_run(args, transport=fake.transport())
        assert rc == 2
        assert selected_path.read_text(encoding="utf-8") == sentinel

        best_effort = selected_path.with_name("selected_best_effort.yaml")
        assert best_effort.exists()
        saved = yaml.safe_load(best_effort.read_text(encoding="utf-8"))
        assert saved["optimized"]["pass"] is False
        assert saved["optimized"]["exploratory"] is True
        assert report_path.exists()
        assert report_path.with_suffix(".json").exists()
        assert report_path.with_suffix(".md").exists()
        opt_json = json.loads(report_path.with_suffix(".json").read_text(encoding="utf-8"))
        assert opt_json["metadata"]["exploratory"] is True
        assert opt_json["trials"]
    finally:
        get_settings.cache_clear()


async def test_optimizer_rejects_degraded_unavailable_verifier(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "k")
    models_dict = {
        "judge": "mid",
        "models": [
            {
                "id": "bad-ver",
                "api": "openai",
                "base_url": "https://fake-openai.test/v1",
                "api_key_env": "FAKE_KEY",
                "model": "bad-ver-model",
                "price_per_million_tokens": {"input": 0.01, "output": 0.01},
                "limits": {"requests_per_minute": 5000, "tokens_per_minute": 50_000_000},
                "roles": ["verify"],
            },
            MODELS["models"][1],
            MODELS["models"][2],
        ],
    }
    settings = make_settings(tmp_path, index_path=shared_index, models=models_dict)
    fake = FakeLLM(fail_models={"bad-ver-model"}, fail_status=503)
    stack = build_offline_stack(settings, transport=fake.transport())
    scenarios = load_scenarios(write_inputs(tmp_path))
    search = ModelSearch(
        stack.planner,
        stack.judge,
        stack.models,
        stack.available,
        scenarios,
        min_quality=0.80,
        budget_usd=2.50,
        per_answer_cap_usd=0.5,
        screen_size=2,
        log=lambda *_: None,
    )
    try:
        chosen, trials = await search.run()
    finally:
        await stack.gateway.aclose()

    degraded = [t for t in trials if t.assignment["verify"] == "bad-ver"]
    assert degraded and all(not t.passed and "verifier_unavailable" in t.note for t in degraded)
    assert chosen is not None and chosen["verify"] != "bad-ver"


def test_startup_warns_on_stale_selected_yaml(tmp_path, caplog):
    models = ModelsFile.model_validate(MODELS)
    sel_path = tmp_path / "selected.yaml"
    sel_path.write_text(
        yaml.safe_dump(
            {
                "steps": {"decompose": "mid", "draft": "mid", "verify": "mid"},
                "optimized": {"models_hash": "0000deadbeef0000"},
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="compliance_planner"):
        sel = load_selected(sel_path, models)
    assert sel.steps["draft"] == "mid"
    assert "stale models_hash" in caplog.text
