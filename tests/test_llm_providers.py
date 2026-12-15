from __future__ import annotations

import json

import httpx
import pytest

from app.errors import ProviderError
from app.llm.providers import (
    AnthropicProvider,
    OpenAIProvider,
    estimate_input_tokens,
    is_local_url,
    parse_retry_after,
)
from app.llm.types import Message

MESSAGES = [Message("system", "You are terse."), Message("user", "Say hi")]


def capture_transport(response: httpx.Response, seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return httpx.MockTransport(handler)


async def test_openai_request_and_usage(make_model, api_keys):
    seen: list[httpx.Request] = []
    body = {"choices": [{"message": {"content": "{\"a\": 1}"}}], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    async with httpx.AsyncClient(transport=capture_transport(httpx.Response(200, json=body), seen)) as client:
        provider = OpenAIProvider(make_model(), client)
        reply = await provider.complete(MESSAGES, 100, 0.0, json_mode=True)

    request = seen[0]
    payload = json.loads(request.content)
    assert str(request.url) == "https://llm.example.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    assert payload["model"] == "test-model-name"
    assert payload["messages"][0] == {"role": "system", "content": "You are terse."}
    assert payload["max_tokens"] == 100
    assert payload["response_format"] == {"type": "json_object"}
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("{\"a\": 1}", 12, 3)


async def test_openai_skips_json_mode_when_unsupported(make_model, api_keys):
    seen: list[httpx.Request] = []
    body = {"choices": [{"message": {"content": "ok"}}]}
    async with httpx.AsyncClient(transport=capture_transport(httpx.Response(200, json=body), seen)) as client:
        provider = OpenAIProvider(make_model(supports_json_mode=False), client)
        reply = await provider.complete(MESSAGES, 100, 0.0, json_mode=True)

    assert "response_format" not in json.loads(seen[0].content)
    assert reply.output_tokens == len("ok") // 4
    assert reply.input_tokens > 0


async def test_anthropic_request_and_usage(make_model, api_keys):
    seen: list[httpx.Request] = []
    body = {
        "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}],
        "usage": {"input_tokens": 20, "output_tokens": 4},
    }
    model = make_model(api="anthropic", base_url="https://api.anthropic.example/")
    async with httpx.AsyncClient(transport=capture_transport(httpx.Response(200, json=body), seen)) as client:
        reply = await AnthropicProvider(model, client).complete(MESSAGES, 50, 0.2, json_mode=True)

    request = seen[0]
    payload = json.loads(request.content)
    assert str(request.url) == "https://api.anthropic.example/v1/messages"
    assert request.headers["x-api-key"] == "sk-test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers
    assert payload["system"] == "You are terse."
    assert payload["messages"] == [{"role": "user", "content": "Say hi"}]
    assert payload["max_tokens"] == 50
    assert "response_format" not in payload
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("Hello", 20, 4)


async def test_anthropic_base_url_with_v1_suffix(make_model, api_keys):
    seen: list[httpx.Request] = []
    body = {"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 5, "output_tokens": 1}}
    model = make_model(api="anthropic", base_url="https://api.anthropic.example/v1/")
    async with httpx.AsyncClient(transport=capture_transport(httpx.Response(200, json=body), seen)) as client:
        await AnthropicProvider(model, client).complete(MESSAGES, 50, 0.0, json_mode=False)

    assert str(seen[0].url) == "https://api.anthropic.example/v1/messages"


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(400, False), (401, False), (404, False), (408, True), (409, True), (429, True), (500, True), (529, True)],
)
async def test_http_error_classification(make_model, api_keys, status, retryable):
    response = httpx.Response(status, text="boom", headers={"retry-after": "7"})
    async with httpx.AsyncClient(transport=capture_transport(response, [])) as client:
        with pytest.raises(ProviderError) as info:
            await OpenAIProvider(make_model(), client).complete(MESSAGES, 10, 0.0, False)

    assert info.value.retryable is retryable
    assert info.value.status == status
    assert info.value.retry_after_s == 7.0
    assert info.value.model_id == "test-model"
    assert "sk-test" not in info.value.message


async def test_timeout_and_connection_errors_are_retryable(make_model, api_keys):
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    for handler in (timeout, refused):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ProviderError) as info:
                await OpenAIProvider(make_model(), client).complete(MESSAGES, 10, 0.0, False)
        assert info.value.retryable is True


async def test_malformed_body_is_retryable(make_model, api_keys):
    async with httpx.AsyncClient(transport=capture_transport(httpx.Response(200, text="not json"), [])) as client:
        with pytest.raises(ProviderError) as info:
            await OpenAIProvider(make_model(), client).complete(MESSAGES, 10, 0.0, False)
    assert info.value.retryable is True


def test_parse_retry_after():
    assert parse_retry_after(None) is None
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("1.5") == 1.5
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0
    assert parse_retry_after("garbage") is None


def test_estimate_and_local_url():
    assert estimate_input_tokens([Message("user", "x" * 35)]) == 60
    assert is_local_url("http://localhost:11434/v1")
    assert is_local_url("http://127.0.0.1:8000")
    assert not is_local_url("https://api.groq.com/openai/v1")


def test_retry_hint_read_from_error_body():
    from app.llm.providers import retry_hint_from_body

    assert retry_hint_from_body('{"error": {"message": "Please try again in 31m50.5s. Need more tokens?"}}') == pytest.approx(1910.5)
    assert retry_hint_from_body('"details": [{"retryDelay": "77678s"}]') == 77678.0
    assert retry_hint_from_body("Please retry in 2h5s") == 7205.0
    assert retry_hint_from_body("internal error") is None
