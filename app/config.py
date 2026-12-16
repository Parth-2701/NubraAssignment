from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("compliance_planner")

PIPELINE_STEPS: tuple[str, ...] = ("decompose", "draft", "verify")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

GLOBAL_HARD_CAP_USD = 5.00
OPTIMIZER_MAX_BUDGET_USD = 2.75
EVAL_MAX_BUDGET_USD = 1.25
REAL_LOAD_MAX_BUDGET_USD = 0.50
CONTINGENCY_BUDGET_USD = 0.50

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
MODEL_ROLES = ("decompose", "analyze", "draft", "verify", "judge")
RoleName = Literal["decompose", "analyze", "draft", "verify", "judge"]


class Price(BaseModel):
    input: float = Field(ge=0)
    output: float = Field(ge=0)

    @field_validator("input", "output")
    @classmethod
    def finite_price(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("price must be finite")
        return v


class Limits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)


class ModelConfig(BaseModel):
    id: str = Field(min_length=1)
    enabled: bool = True
    api: Literal["openai", "anthropic"]
    base_url: str = Field(min_length=1)
    api_key_env: str
    model: str = Field(min_length=1)
    price_per_million_tokens: Price
    limits: Limits
    max_output_tokens: int = Field(default=4096, gt=0)
    context_window: int | None = Field(default=None, gt=0)
    timeout_s: float = Field(default=60.0, gt=0)
    supports_json_mode: bool = True
    roles: list[RoleName] = Field(default_factory=lambda: ["decompose", "draft", "verify", "judge"])
    quota_group: str | None = None
    local: bool | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def strip_slash(cls, v: str) -> str:
        cleaned = v.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"invalid base_url: {v!r}")
        return cleaned

    @model_validator(mode="after")
    def validate_model_config(self) -> "ModelConfig":
        if self.quota_group is not None:
            self.quota_group = self.quota_group.strip() or None
        is_local = self.is_local()
        if not is_local and not self.api_key_env.strip():
            raise ValueError(f"model '{self.id}' must specify api_key_env for non-local endpoint")
        if self.local is False and is_local:
            raise ValueError(f"model '{self.id}' sets local=false on a localhost URL")
        host = (urlparse(self.base_url).hostname or "").lower()
        is_openrouter = host == "openrouter.ai" or host.endswith(".openrouter.ai") or self.api_key_env == "OPENROUTER_API_KEY"
        if is_openrouter and self.enabled:
            is_free_id = self.model == "openrouter/free" or self.model.endswith(":free")
            if not is_free_id or self.price_per_million_tokens.input > 0 or self.price_per_million_tokens.output > 0:
                raise ValueError(
                    f"OpenRouter model '{self.id}' ({self.model}) must use ':free' or 'openrouter/free' with $0.00 pricing"
                )
        return self

    def is_local(self) -> bool:
        if self.local is True:
            return True
        return urlparse(self.base_url).hostname in LOCAL_HOSTS

    def supports_role(self, step: str) -> bool:
        if step in self.roles:
            return True
        if step == "decompose" and "analyze" in self.roles:
            return True
        if step == "analyze" and "decompose" in self.roles:
            return True
        return False

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "").strip().strip("\"'")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        p = self.price_per_million_tokens
        return (input_tokens * p.input + output_tokens * p.output) / 1_000_000


class ModelsFile(BaseModel):
    version: int = 1
    models: list[ModelConfig]
    judge: str | None = None
    quota_groups: dict[str, Limits] = Field(default_factory=dict)

    @field_validator("models")
    @classmethod
    def unique_ids(cls, v: list[ModelConfig]) -> list[ModelConfig]:
        ids = [m.id for m in v]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        if not v:
            raise ValueError("at least one model is required")
        return v

    @model_validator(mode="after")
    def validate_quota_groups(self) -> "ModelsFile":
        if self.quota_groups:
            for m in self.models:
                if m.quota_group and m.quota_group not in self.quota_groups:
                    raise ValueError(f"model '{m.id}' references unknown quota_group '{m.quota_group}'")
        return self

    def resolved_quota_groups(self) -> dict[str, Limits]:
        groups: dict[str, Limits] = dict(self.quota_groups)
        for m in self.models:
            if not m.quota_group or m.quota_group in groups:
                continue
            members = [other for other in self.models if other.quota_group == m.quota_group]
            groups[m.quota_group] = Limits(
                requests_per_minute=min(other.limits.requests_per_minute for other in members),
                tokens_per_minute=min(other.limits.tokens_per_minute for other in members),
            )
        return groups

    def by_id(self) -> dict[str, ModelConfig]:
        return {m.id: m for m in self.models}

    def enabled_models(self) -> list[ModelConfig]:
        return [m for m in self.models if m.enabled]


def models_config_hash(models: ModelsFile) -> str:
    payload = [
        {
            "id": m.id,
            "enabled": m.enabled,
            "api": m.api,
            "base_url": m.base_url,
            "model": m.model,
            "price_per_million_tokens": m.price_per_million_tokens.model_dump(),
            "limits": m.limits.model_dump(),
            "max_output_tokens": m.max_output_tokens,
            "context_window": m.context_window,
            "roles": list(m.roles),
            "supports_json_mode": m.supports_json_mode,
        }
        for m in models.models
    ]
    raw = json.dumps({"version": models.version, "judge": models.judge, "models": payload}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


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
    idempotency_db_path: Path = ROOT / "data" / "idempotency.db"
    total_budget_usd: float = GLOBAL_HARD_CAP_USD
    max_cost_per_request_usd: float = 0.10
    request_timeout_s: float = 180.0
    max_retries: int = 3
    max_queue_wait_s: float = 10.0
    retrieval_k: int = 18
    rrf_k: int = 60
    rerank_candidates: int = 50
    reranker_enabled: bool = False
    reranker_model: str = DEFAULT_RERANKER_MODEL
    refine_open_questions: bool = False
    embedding_model: str = ""
    embedding_cache_dir: Path = ROOT / "data" / "models"
    as_of_date: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        total_budget = float(e("TOTAL_BUDGET_USD", f"{GLOBAL_HARD_CAP_USD:.2f}"))
        if not math.isfinite(total_budget) or total_budget <= 0:
            raise ValueError(f"TOTAL_BUDGET_USD must be positive and finite, got {total_budget}")
        if total_budget > GLOBAL_HARD_CAP_USD:
            raise ValueError(
                f"TOTAL_BUDGET_USD ({total_budget:.2f}) exceeds GLOBAL_HARD_CAP_USD ({GLOBAL_HARD_CAP_USD:.2f})"
            )
        max_req = float(e("MAX_COST_PER_REQUEST_USD", "0.10"))
        if not math.isfinite(max_req) or max_req <= 0:
            raise ValueError(f"MAX_COST_PER_REQUEST_USD must be positive and finite, got {max_req}")
        return cls(
            models_config=Path(e("MODELS_CONFIG", ROOT / "config" / "models.yaml")),
            selected_config=Path(e("SELECTED_CONFIG", ROOT / "config" / "selected.yaml")),
            documents_config=Path(e("DOCUMENTS_CONFIG", ROOT / "config" / "documents.yaml")),
            index_path=Path(e("INDEX_PATH", ROOT / "data" / "index.json")),
            ledger_path=Path(e("LEDGER_PATH", ROOT / "data" / "ledger.db")),
            idempotency_db_path=Path(e("IDEMPOTENCY_DB_PATH", ROOT / "data" / "idempotency.db")),
            total_budget_usd=total_budget,
            max_cost_per_request_usd=max_req,
            request_timeout_s=float(e("REQUEST_TIMEOUT_S", "180")),
            max_retries=int(e("MAX_RETRIES", "3")),
            max_queue_wait_s=float(e("MAX_QUEUE_WAIT_S", "10")),
            retrieval_k=int(e("RETRIEVAL_K", "18")),
            rrf_k=int(e("RRF_K", "60")),
            rerank_candidates=int(e("RERANK_CANDIDATES", "40")),
            reranker_enabled=e("RERANKER_ENABLED", "1").strip().lower() in {"1", "true", "yes"},
            reranker_model=e("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip(),
            embedding_model=e("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            embedding_cache_dir=Path(e("EMBEDDING_CACHE_DIR", ROOT / "data" / "models")),
            refine_open_questions=e("REFINE_OPEN_QUESTIONS", "0").strip().lower() not in {"0", "false", "no"},
            as_of_date=e("AS_OF_DATE", "").strip(),
        )


def load_models(path: Path) -> ModelsFile:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"models config {path} must be a YAML mapping")
    return ModelsFile.model_validate(data)


def load_selected(path: Path, models: ModelsFile) -> SelectedFile:
    enabled = models.enabled_models() or models.models
    ranked = sorted(enabled, key=lambda m: m.cost_usd(1000, 1000))
    known = {m.id: m for m in enabled}

    def eligible_for(step: str) -> list[ModelConfig]:
        role_ok = [m for m in ranked if m.supports_role(step)]
        return role_ok or ranked

    if path.exists():
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if isinstance(raw, dict) and isinstance(raw.get("steps"), dict):
            sel = SelectedFile.model_validate(raw)
            opt_meta = raw.get("optimized")
            if isinstance(opt_meta, dict):
                saved_models_hash = opt_meta.get("models_hash")
                cur_models_hash = models_config_hash(models)
                if saved_models_hash and saved_models_hash != cur_models_hash:
                    log.warning(
                        "%s has stale models_hash (%s != %s); rerun optimizer to refresh selection",
                        path,
                        saved_models_hash,
                        cur_models_hash,
                    )
        else:
            log.warning("%s has no valid steps mapping; falling back to cheapest eligible models", path)
            sel = SelectedFile(steps={})
    else:
        sel = SelectedFile(steps={s: eligible_for(s)[0].id for s in PIPELINE_STEPS})

    for step in PIPELINE_STEPS:
        step_pool = eligible_for(step)
        cheapest = step_pool[0]
        chosen = sel.steps.get(step)
        if chosen not in known or not known[chosen].supports_role(step):
            if path.exists() and chosen is not None:
                log.warning(
                    "selected config step '%s' uses unavailable/incompatible model '%s'; falling back to '%s'",
                    step,
                    chosen,
                    cheapest.id,
                )
            sel.steps[step] = cheapest.id
        valid_fallbacks = [
            mid for mid in sel.fallbacks.get(step, [])
            if mid in known and mid != sel.steps[step] and known[mid].supports_role(step)
        ]
        extra_models = [m.id for m in step_pool if m.id != sel.steps[step] and m.id not in valid_fallbacks]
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
