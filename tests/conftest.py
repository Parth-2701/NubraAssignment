from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from app.config import ModelConfig, Settings


@pytest.fixture(autouse=True)
def clear_learned_params() -> None:
    from app.llm.providers import reset_learned_params

    reset_learned_params()


@pytest.fixture
def make_model() -> Callable[..., ModelConfig]:
    def build(**overrides: Any) -> ModelConfig:
        fields: dict[str, Any] = {
            "id": "test-model",
            "api": "openai",
            "base_url": "https://llm.example.com/v1",
            "api_key_env": "TEST_LLM_KEY",
            "model": "test-model-name",
            "price_per_million_tokens": {"input": 1.0, "output": 2.0},
            "limits": {"requests_per_minute": 1000, "tokens_per_minute": 10_000_000},
            "max_output_tokens": 1000,
            "timeout_s": 5.0,
        }
        fields.update(overrides)
        return ModelConfig.model_validate(fields)

    return build


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    def build(**overrides: Any) -> Settings:
        fields: dict[str, Any] = {
            "models_config": tmp_path / "models.yaml",
            "selected_config": tmp_path / "selected.yaml",
            "documents_config": tmp_path / "documents.yaml",
            "index_path": tmp_path / "index.json",
            "ledger_path": tmp_path / "ledger.json",
            "total_budget_usd": 10.0,
            "max_cost_per_request_usd": 0.10,
            "request_timeout_s": 30.0,
            "max_retries": 3,
            "retrieval_k": 14,
        }
        fields.update(overrides)
        return Settings(**fields)

    return build


@pytest.fixture
def api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    monkeypatch.setenv("TEST_LLM_KEY_B", "sk-test-b")


@pytest.fixture(scope="session")
def shared_index(tmp_path_factory):
    from app.config import ROOT
    from app.ingest.build import build_index_data, write_index

    path = tmp_path_factory.mktemp("index") / "index.json"
    write_index(build_index_data(ROOT / "documents", ROOT / "config" / "documents.yaml"), path)
    return path
