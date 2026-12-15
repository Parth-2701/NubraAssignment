from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class ModelResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str = ""
    usage_source: Literal["provider_reported", "estimated", "reserved_max"] = "provider_reported"
    finish_reason: str = ""
    provider_request_id: str = ""
    raw_status_code: int = 200
    latency_ms: int = 0
    response_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    text: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    attempts: int = 1
    fallbacks_used: list[str] = field(default_factory=list)
    usage_source: str = "provider_reported"
    finish_reason: str = ""
    provider_request_id: str = ""