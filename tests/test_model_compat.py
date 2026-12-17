from __future__ import annotations

import json

import httpx

from app.config import ModelConfig
from app.llm.providers import AnthropicProvider, OpenAIProvider
from app.llm.types import Message

MESSAGES = [Message("system", "Be terse."), Message("user", "Hi")]
OK_OPENAI = {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
OK_ANTHROPIC = {"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 5, "output_tokens": 2}}


def recording_client(handler) -> tuple[httpx.AsyncClient, list[dict]]:
    bodies: list[dict] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        return handler(body)

    return httpx.AsyncClient(transport=httpx.MockTransport(wrapped)), bodies


def test_paid_openrouter_model_loads():
    model = ModelConfig.model_validate(
        {
            "id": "or-paid",
            "api": "openai",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "model": "openai/gpt-4o",
            "price_per_million_tokens": {"input": 2.5, "output": 10.0},
            "limits": {"requests_per_minute": 10, "tokens_per_minute": 10000},
        }
    )
    assert model.enabled
    assert model.send_temperature is None
    assert model.token_limit_param is None


async def test_max_tokens_rejected_then_learned(make_model, api_keys):
    def handler(body: dict) -> httpx.Response:
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}},
            )
        return httpx.Response(200, json=OK_OPENAI)

    client, bodies = recording_client(handler)
    async with client:
        provider = OpenAIProvider(make_model(), client)
        first = await provider.complete(MESSAGES, 100, 0.0, json_mode=False)
        second = await provider.complete(MESSAGES, 100, 0.0, json_mode=False)

    assert first.text == second.text == "ok"
    assert first.output_tokens == 2
    assert len(bodies) == 3
    assert "max_tokens" in bodies[0]
    assert bodies[1]["max_completion_tokens"] == 100
    assert "max_tokens" not in bodies[2]
    assert bodies[2]["max_completion_tokens"] == 100


async def test_temperature_and_token_param_both_rejected(make_model, api_keys):
    def handler(body: dict) -> httpx.Response:
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'."}})
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0.0 with this model."}})
        return httpx.Response(200, json=OK_OPENAI)

    client, bodies = recording_client(handler)
    async with client:
        reply = await OpenAIProvider(make_model(), client).complete(MESSAGES, 50, 0.0, json_mode=False)

    assert reply.text == "ok"
    assert len(bodies) == 3
    assert "temperature" not in bodies[2] and "max_tokens" not in bodies[2]


async def test_json_mode_dropped_and_remembered(make_model, api_keys):
    def handler(body: dict) -> httpx.Response:
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format is not supported by this model"}})
        return httpx.Response(200, json=OK_OPENAI)

    client, bodies = recording_client(handler)
    async with client:
        provider = OpenAIProvider(make_model(), client)
        await provider.complete(MESSAGES, 50, 0.0, json_mode=True)
        await provider.complete(MESSAGES, 50, 0.0, json_mode=True)

    assert len(bodies) == 3
    assert "response_format" not in bodies[2]


async def test_anthropic_temperature_rejected_then_learned(make_model, api_keys):
    def handler(body: dict) -> httpx.Response:
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "`temperature` is deprecated for this model."}})
        return httpx.Response(200, json=OK_ANTHROPIC)

    client, bodies = recording_client(handler)
    model = make_model(id="claude-new", api="anthropic", base_url="https://api.anthropic.com")
    async with client:
        provider = AnthropicProvider(model, client)
        first = await provider.complete(MESSAGES, 100, 0.0, json_mode=False)
        await provider.complete(MESSAGES, 100, 0.0, json_mode=False)

    assert first.text == "ok"
    assert len(bodies) == 3
    assert bodies[1]["max_tokens"] == 100 and "temperature" not in bodies[1]
    assert "temperature" not in bodies[2]


async def test_unrelated_400_is_not_retried(make_model, api_keys):
    client, bodies = recording_client(lambda body: httpx.Response(400, json={"error": {"message": "messages must not be empty"}}))
    async with client:
        provider = OpenAIProvider(make_model(), client)
        try:
            await provider.complete(MESSAGES, 50, 0.0, json_mode=False)
        except Exception as exc:
            assert "HTTP 400" in str(exc)
    assert len(bodies) == 1


async def test_optional_overrides_apply_up_front(make_model, api_keys):
    client, bodies = recording_client(lambda body: httpx.Response(200, json=OK_OPENAI))
    model = make_model(send_temperature=False, token_limit_param="max_completion_tokens")
    async with client:
        await OpenAIProvider(model, client).complete(MESSAGES, 64, 0.2, json_mode=False)
    assert len(bodies) == 1
    assert "temperature" not in bodies[0]
    assert bodies[0]["max_completion_tokens"] == 64
