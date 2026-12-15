from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")


class PlanRequest(_Model):
    scenario: str
    max_cost_usd: float | None = None


class Citation(_Model):
    document: str
    page: int
    quote: str


class PlanStep(_Model):
    step: str
    why: str
    citations: list[Citation] = Field(default_factory=list)


class NotAllowed(_Model):
    what: str
    alternative: str
    citations: list[Citation] = Field(default_factory=list)


class OpenQuestion(_Model):
    question: str
    why_unclear: str


class ModelUse(_Model):
    step: str
    model: str


class Usage(_Model):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUse] = Field(default_factory=list)


class PlanResponse(_Model):
    plan: list[PlanStep] = Field(default_factory=list)
    not_allowed: list[NotAllowed] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    documents_relied_on: list[str] = Field(default_factory=list)
    usage: Usage


class HealthResponse(_Model):
    status: str
