from __future__ import annotations

import math
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from app.config import LOCAL_HOSTS, ModelConfig
from app.errors import ProviderError
from app.llm.types import Message, ModelResponse

ANTHROPIC_VERSION = "2023-06-01"
RETRYABLE_STATUSES = {408, 409, 429}
SECRET_PATTERN = re.compile(r"(Bearer\s+[^\s]+|sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{8,}|gsk_[A-Za-z0-9_\-]{8,})")

ProviderReply = ModelResponse

REJECTION_WORDS = ("unsupported", "not supported", "unknown", "unrecognized", "deprecated", "does not support", "only the default", "use max_completion_tokens", "invalid")
OPTIONAL_PARAMS = ("temperature", "top_p", "response_format")
MAX_ADAPTATIONS = 3


class LearnedParams:
    def __init__(self) -> None:
        self.omit: set[str] = set()
        self.token_param: str | None = None


LEARNED: dict[str, LearnedParams] = {}


def learned_for(model_id: str) -> LearnedParams:
    return LEARNED.setdefault(model_id, LearnedParams())


def reset_learned_params() -> None:
    LEARNED.clear()


class ModelAdapter(Protocol):
    model: ModelConfig

    async def complete(
        self,
        messages: list[Message],
        max_output_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> ModelResponse: ...


def redact_secrets(text: str) -> str:
    return SECRET_PATTERN.sub("[REDACTED]", text)


def estimate_input_tokens(messages: list[Message]) -> int:
    chars = sum(len(m.content) for m in messages)
    return math.ceil(chars / 3.5) + 50


def rough_token_count(text: str) -> int:
    return len(text) // 4


def is_local_url(base_url: str) -> bool:
    return urlparse(base_url).hostname in LOCAL_HOSTS


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUSES or status >= 500


def classify_http_error(status: int) -> tuple[bool, str]:
    if status == 429:
        return True, "rate_limited"
    if status in (401, 403):
        return False, "auth_error"
    if status == 404:
        return False, "model_not_found"
    if status == 402:
        return False, "provider_quota"
    if status == 413:
        return False, "context_too_large"
    if status in (400, 415, 422):
        return False, "bad_request"
    if status in (408, 409):
        return True, "transient_conflict"
    if status >= 500:
        return True, "upstream_error"
    return False, "provider_error"


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


RETRY_DELAY_FIELD = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')
RETRY_IN_TEXT = re.compile(r"(?:try again|retry) in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+(?:\.\d+)?)s)?", re.IGNORECASE)


def retry_hint_from_body(body: str) -> float | None:
    field = RETRY_DELAY_FIELD.search(body)
    if field:
        return float(field.group(1))
    text = RETRY_IN_TEXT.search(body)
    if text and any(text.groups()):
        hours, minutes, seconds = (float(g) if g else 0.0 for g in text.groups())
        return hours * 3600 + minutes * 60 + seconds
    return None


def usage_and_source(raw_in: Any, raw_out: Any, messages: list[Message], text: str) -> tuple[int, int, str]:
    if isinstance(raw_in, int | float) and isinstance(raw_out, int | float):
        return int(raw_in), int(raw_out), "provider_reported"
    prompt_chars = "".join(m.content for m in messages)
    in_tok = int(raw_in) if isinstance(raw_in, int | float) else rough_token_count(prompt_chars)
    out_tok = int(raw_out) if isinstance(raw_out, int | float) else rough_token_count(text)
    return in_tok, out_tok, "estimated"


class Provider:
    def __init__(self, model: ModelConfig, client: httpx.AsyncClient):
        self.model = model
        self.client = client

    async def complete(
        self,
        messages: list[Message],
        max_output_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> ModelResponse:
        url = self.url()
        headers = {**self.auth_headers(), **self.model.extra_headers}
        started = time.perf_counter()
        for _ in range(MAX_ADAPTATIONS + 1):
            payload = self.apply_learned(self.build_payload(messages, max_output_tokens, temperature, json_mode))
            response = await self.send(url, payload, headers)
            if response.status_code != 400 or not self.learn_from_rejection(response.text):
                break

        latency_ms = int((time.perf_counter() - started) * 1000)
        if response.status_code >= 400:
            retryable, category = classify_http_error(response.status_code)
            raise self.error(
                f"HTTP {response.status_code}: {redact_secrets(response.text[:300])}",
                retryable=retryable,
                status=response.status_code,
                retry_after_s=parse_retry_after(response.headers.get("retry-after")) or retry_hint_from_body(response.text),
                category=category,
                post_dispatch=False,
            )
        try:
            reply = self.parse_reply(response.json(), messages)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise self.error(
                f"malformed response: {exc}",
                retryable=True,
                status=response.status_code,
                category="malformed_response",
                post_dispatch=True,
            ) from exc
        reply.raw_status_code = response.status_code
        reply.latency_ms = latency_ms
        if not reply.provider_request_id:
            reply.provider_request_id = (
                response.headers.get("x-request-id")
                or response.headers.get("request-id")
                or ""
            )
        return reply

    async def send(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        try:
            return await self.client.post(url, json=payload, headers=headers, timeout=self.model.timeout_s)
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            raise self.error(
                f"connection error ({type(exc).__name__})",
                retryable=True,
                category="connection_error",
                post_dispatch=False,
            ) from exc
        except httpx.TimeoutException as exc:
            raise self.error(
                f"request timed out ({type(exc).__name__})",
                retryable=True,
                category="timeout",
                post_dispatch=True,
            ) from exc
        except httpx.TransportError as exc:
            raise self.error(
                f"transport error ({type(exc).__name__})",
                retryable=True,
                category="connection_error",
                post_dispatch=True,
            ) from exc

    def apply_learned(self, payload: dict[str, Any]) -> dict[str, Any]:
        learned = learned_for(self.model.id)
        omit = set(learned.omit)
        if self.model.send_temperature is False:
            omit.add("temperature")
        for name in omit:
            payload.pop(name, None)
        token_param = self.model.token_limit_param or learned.token_param
        if token_param and "max_tokens" in payload and self.model.api == "openai":
            payload[token_param] = payload.pop("max_tokens")
        return payload

    def learn_from_rejection(self, body: str) -> bool:
        text = body.lower()
        if not any(word in text for word in REJECTION_WORDS):
            return False
        learned = learned_for(self.model.id)
        changed = False
        if self.model.api == "openai" and "max_tokens" in text and learned.token_param is None:
            learned.token_param = "max_completion_tokens"
            changed = True
        for name in OPTIONAL_PARAMS:
            if name in text and name not in learned.omit:
                learned.omit.add(name)
                changed = True
        return changed

    def error(
        self,
        message: str,
        retryable: bool,
        status: int | None = None,
        retry_after_s: float | None = None,
        *,
        category: str = "provider_error",
        post_dispatch: bool = False,
    ) -> ProviderError:
        return ProviderError(
            f"{self.model.id}: {redact_secrets(message)}",
            model_id=self.model.id,
            retryable=retryable,
            status=status,
            retry_after_s=retry_after_s,
            category=category,
            post_dispatch=post_dispatch,
        )

    def url(self) -> str:
        raise NotImplementedError

    def auth_headers(self) -> dict[str, str]:
        raise NotImplementedError

    def build_payload(
        self, messages: list[Message], max_output_tokens: int, temperature: float, json_mode: bool
    ) -> dict[str, Any]:
        raise NotImplementedError

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ModelResponse:
        raise NotImplementedError


def usage_or_estimate(value: Any, fallback: int) -> int:
    return int(value) if isinstance(value, int | float) else fallback


class OpenAIProvider(Provider):
    def url(self) -> str:
        return f"{self.model.base_url}/chat/completions"

    def auth_headers(self) -> dict[str, str]:
        key = self.model.api_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def build_payload(
        self, messages: list[Message], max_output_tokens: int, temperature: float, json_mode: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_output_tokens,
            "temperature": temperature,
        }
        if json_mode and self.model.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.model.extra_body)
        return payload

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ModelResponse:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        in_tok, out_tok, source = usage_and_source(
            usage.get("prompt_tokens"), usage.get("completion_tokens"), messages, text
        )
        return ModelResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=str(data.get("model") or self.model.model),
            usage_source=source,  # type: ignore[arg-type]
            finish_reason=str(choice.get("finish_reason") or ""),
            provider_request_id=str(data.get("id") or ""),
            response_metadata={"api": "openai"},
        )


class AnthropicProvider(Provider):
    def url(self) -> str:
        base = self.model.base_url
        return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"

    def auth_headers(self) -> dict[str, str]:
        headers = {"anthropic-version": ANTHROPIC_VERSION}
        key = self.model.api_key()
        if key:
            headers["x-api-key"] = key
        return headers

    def build_payload(
        self, messages: list[Message], max_output_tokens: int, temperature: float, json_mode: bool
    ) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        payload: dict[str, Any] = {
            "model": self.model.model,
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"],
        }
        if system:
            payload["system"] = system
        payload.update(self.model.extra_body)
        return payload

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ModelResponse:
        text = "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok, out_tok, source = usage_and_source(
            usage.get("input_tokens"), usage.get("output_tokens"), messages, text
        )
        return ModelResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=str(data.get("model") or self.model.model),
            usage_source=source,  # type: ignore[arg-type]
            finish_reason=str(data.get("stop_reason") or ""),
            provider_request_id=str(data.get("id") or ""),
            response_metadata={"api": "anthropic"},
        )


def make_provider(model: ModelConfig, client: httpx.AsyncClient) -> Provider:
    if model.api == "anthropic":
        return AnthropicProvider(model, client)
    return OpenAIProvider(model, client)