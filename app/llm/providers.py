from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import ModelConfig
from app.errors import ProviderError
from app.llm.types import Message

ANTHROPIC_VERSION = "2023-06-01"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
RETRYABLE_STATUSES = {408, 409, 429}


@dataclass
class ProviderReply:
    text: str
    input_tokens: int
    output_tokens: int


def estimate_input_tokens(messages: list[Message]) -> int:
    chars = sum(len(m.content) for m in messages)
    return math.ceil(chars / 3.5) + 50


def rough_token_count(text: str) -> int:
    return len(text) // 4


def is_local_url(base_url: str) -> bool:
    return urlparse(base_url).hostname in LOCAL_HOSTS


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUSES or status >= 500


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
    ) -> ProviderReply:
        url = self.url()
        headers = {**self.auth_headers(), **self.model.extra_headers}
        payload = self.build_payload(messages, max_output_tokens, temperature, json_mode)
        try:
            response = await self.client.post(url, json=payload, headers=headers, timeout=self.model.timeout_s)
        except httpx.TimeoutException as exc:
            raise self.error(f"request timed out ({type(exc).__name__})", retryable=True) from exc
        except httpx.TransportError as exc:
            raise self.error(f"connection error ({type(exc).__name__})", retryable=True) from exc
        if response.status_code >= 400:
            raise self.error(
                f"HTTP {response.status_code}: {response.text[:300]}",
                retryable=is_retryable_status(response.status_code),
                status=response.status_code,
                retry_after_s=parse_retry_after(response.headers.get("retry-after")) or retry_hint_from_body(response.text),
            )
        try:
            return self.parse_reply(response.json(), messages)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise self.error(f"malformed response: {exc}", retryable=True, status=response.status_code) from exc

    def error(
        self,
        message: str,
        retryable: bool,
        status: int | None = None,
        retry_after_s: float | None = None,
    ) -> ProviderError:
        return ProviderError(
            f"{self.model.id}: {message}",
            model_id=self.model.id,
            retryable=retryable,
            status=status,
            retry_after_s=retry_after_s,
        )

    def url(self) -> str:
        raise NotImplementedError

    def auth_headers(self) -> dict[str, str]:
        raise NotImplementedError

    def build_payload(
        self, messages: list[Message], max_output_tokens: int, temperature: float, json_mode: bool
    ) -> dict[str, Any]:
        raise NotImplementedError

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ProviderReply:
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

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ProviderReply:
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        prompt_chars = "".join(m.content for m in messages)
        return ProviderReply(
            text=text,
            input_tokens=usage_or_estimate(usage.get("prompt_tokens"), rough_token_count(prompt_chars)),
            output_tokens=usage_or_estimate(usage.get("completion_tokens"), rough_token_count(text)),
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

    def parse_reply(self, data: dict[str, Any], messages: list[Message]) -> ProviderReply:
        text = "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")
        usage = data.get("usage") or {}
        prompt_chars = "".join(m.content for m in messages)
        return ProviderReply(
            text=text,
            input_tokens=usage_or_estimate(usage.get("input_tokens"), rough_token_count(prompt_chars)),
            output_tokens=usage_or_estimate(usage.get("output_tokens"), rough_token_count(text)),
        )


def make_provider(model: ModelConfig, client: httpx.AsyncClient) -> Provider:
    if model.api == "anthropic":
        return AnthropicProvider(model, client)
    return OpenAIProvider(model, client)
