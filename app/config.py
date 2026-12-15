from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("compliance_planner")

PIPELINE_STEPS: tuple[str, ...] = ("decompose", "draft", "verify")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


class Price(BaseModel):
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Limits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)


class ModelConfig(BaseModel):
    id: str
    api: Literal["openai", "anthropic"]
    base_url: str
    api_key_env: str
    model: str
    price_per_million_tokens: Price
    limits: Limits
    max_output_tokens: int = 4096
    timeout_s: float = 60.0
    supports_json_mode: bool = True
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip().strip("\"'")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        p = self.price_per_million_tokens
        return (input_tokens * p.input + output_tokens * p.output) / 1_000_000


class ModelsFile(BaseModel):
    models: list[ModelConfig]
    judge: str | None = None

    @field_validator("models")
    @classmethod
    def unique_ids(cls, v: list[ModelConfig]) -> list[ModelConfig]:
        ids = [m.id for m in v]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        if not v:
            raise ValueError("at least one model is required")
        return v

    def by_id(self) -> dict[str, ModelConfig]:
        return {m.id: m for m in self.models}


class SelectedFile(BaseModel):
    steps: dict[str, str]
    fallbacks: dict[str, list[str]] = Field(default_factory=dict)

    def chain(self, step: str) -> list[str]:
        primary = self.steps[step]
        rest = [m for m in self.fallbacks.get(step, []) if m != primary]
        return [primary, *rest]


class Settings(BaseModel):
    models_config: Path
    selected_config: Path
    documents_config: Path
    index_path: Path
    ledger_path: Path
    total_budget_usd: float
    max_cost_per_request_usd: float
    request_timeout_s: float
    max_retries: int
    max_queue_wait_s: float = 10.0
    retrieval_k: int
    refine_open_questions: bool = False
    embedding_model: str = ""
    embedding_cache_dir: Path = ROOT / "data" / "models"

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        return cls(
            models_config=Path(e("MODELS_CONFIG", ROOT / "config" / "models.yaml")),
            selected_config=Path(e("SELECTED_CONFIG", ROOT / "config" / "selected.yaml")),
            documents_config=Path(e("DOCUMENTS_CONFIG", ROOT / "config" / "documents.yaml")),
            index_path=Path(e("INDEX_PATH", ROOT / "data" / "index.json")),
            ledger_path=Path(e("LEDGER_PATH", ROOT / "data" / "ledger.json")),
            total_budget_usd=float(e("TOTAL_BUDGET_USD", "10")),
            max_cost_per_request_usd=float(e("MAX_COST_PER_REQUEST_USD", "0.10")),
            request_timeout_s=float(e("REQUEST_TIMEOUT_S", "180")),
            max_retries=int(e("MAX_RETRIES", "3")),
            max_queue_wait_s=float(e("MAX_QUEUE_WAIT_S", "10")),
            retrieval_k=int(e("RETRIEVAL_K", "20")),
            embedding_model=e("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            embedding_cache_dir=Path(e("EMBEDDING_CACHE_DIR", ROOT / "data" / "models")),
            refine_open_questions=e("REFINE_OPEN_QUESTIONS", "0").strip().lower() not in {"0", "false", "no"},
        )


def load_models(path: Path) -> ModelsFile:
    with open(path, encoding="utf-8") as f:
        return ModelsFile.model_validate(yaml.safe_load(f))


def load_selected(path: Path, models: ModelsFile) -> SelectedFile:
    ranked = sorted(models.models, key=lambda m: m.cost_usd(1000, 1000))
    cheapest = ranked[0]
    known = models.by_id()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if isinstance(raw, dict) and isinstance(raw.get("steps"), dict):
            sel = SelectedFile.model_validate(raw)
        else:
            log.warning("%s has no valid steps mapping; falling back to cheapest model '%s'", path, cheapest.id)
            sel = SelectedFile(steps={})
    else:
        sel = SelectedFile(steps={s: cheapest.id for s in PIPELINE_STEPS})

    for step in PIPELINE_STEPS:
        chosen = sel.steps.get(step)
        if chosen not in known:
            if path.exists() and chosen is not None:
                log.warning(
                    "selected config step '%s' uses unknown model '%s'; falling back to '%s'",
                    step,
                    chosen,
                    cheapest.id,
                )
            sel.steps[step] = cheapest.id
        valid_fallbacks = [mid for mid in sel.fallbacks.get(step, []) if mid in known and mid != sel.steps[step]]
        extra_models = [m.id for m in ranked if m.id != sel.steps[step] and m.id not in valid_fallbacks]
        sel.fallbacks[step] = [*valid_fallbacks, *extra_models]
    return sel


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        os.environ.setdefault(name, value.strip().strip("\"'"))


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    return Settings.from_env()
