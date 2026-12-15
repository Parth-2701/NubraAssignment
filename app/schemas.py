from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PlanRequest(BaseModel):
    scenario: str = Field(min_length=10, max_length=4000)
    max_cost_usd: float | None = Field(default=None, gt=0)

    @field_validator("scenario", mode="before")
    @classmethod
    def strip_scenario(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("max_cost_usd")
    @classmethod
    def finite_max_cost(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("max_cost_usd must be finite")
        return value


class Citation(BaseModel):
    document: str
    page: int
    quote: str


class PlanStep(BaseModel):
    step: str
    why: str
    citations: list[Citation]


class NotAllowed(BaseModel):
    what: str
    alternative: str
    citations: list[Citation]


class OpenQuestion(BaseModel):
    question: str
    why_unclear: str


class ModelUse(BaseModel):
    step: str
    model: str


class Usage(BaseModel):
    cost_usd: float
    input_tokens: int
    output_tokens: int
    latency_ms: int
    models: list[ModelUse]


class PlanResponse(BaseModel):
    plan: list[PlanStep]
    not_allowed: list[NotAllowed]
    open_questions: list[OpenQuestion]
    documents_relied_on: list[str] = Field(default_factory=list)
    usage: Usage


class ErrorBody(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
