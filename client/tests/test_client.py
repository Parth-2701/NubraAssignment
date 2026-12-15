from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from compliance_planner_client import (
    AsyncPlannerClient,
    BudgetExceededError,
    InvalidRequestError,
    PlannerClient,
    PlannerConnectionError,
    PlannerError,
    PlannerTimeoutError,
    PlanResponse,
    RateLimitedError,
    ServerError,
    UpstreamUnavailableError,
)

PLAN_BODY: dict[str, Any] = {
    "plan": [
        {
            "step": "Notify the regulator within 72 hours",
            "why": "Breach notification rule",
            "citations": [{"document": "policy.pdf", "page": 3, "quote": "within 72 hours"}],
        }
    ],
    "not_allowed": [
        {"what": "Deleting logs", "alternative": "Archive them", "citations": []},
    ],
    "open_questions": [{"question": "Is the vendor in scope?", "why_unclear": "Contract is silent"}],
    "documents_relied_on": ["policy.pdf"],
    "usage": {
        "cost_usd": 0.012,
        "input_tokens": 1200,
        "output_tokens": 300,
        "latency_ms": 4200,
        "models": [{"step": "plan", "model": "model-a"}],
    },
    "future_field": "ignored",
}


def error_body(error_type: str, message: str = "boom") -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message}}


Handler = Callable[[httpx.Request], httpx.Response]


def sequence(*responses: httpx.Response | Exception) -> tuple[Handler, list[httpx.Request]]:
    queue = list(responses)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return handler, seen


def make_client(handler: Handler, **kwargs: object) -> PlannerClient:
    return PlannerClient("http://planner.test", transport=httpx.MockTransport(handler), **kwargs)


def test_plan_success_parses_response_and_sends_payload() -> None:
    handler, seen = sequence(httpx.Response(200, json=PLAN_BODY))
    with make_client(handler, api_key="secret") as client:
        result = client.plan("We found a data breach at a vendor.", max_cost_usd=0.05)
    assert isinstance(result, PlanResponse)
    assert result.plan[0].citations[0].page == 3
    assert result.not_allowed[0].alternative == "Archive them"
    assert result.open_questions[0].why_unclear == "Contract is silent"
    assert result.usage.models[0].model == "model-a"
    assert result.model_extra == {"future_field": "ignored"}
    request = seen[0]
    assert request.method == "POST"
    assert request.url.path == "/v1/plan"
    assert json.loads(request.content) == {"scenario": "We found a data breach at a vendor.", "max_cost_usd": 0.05}
    assert request.headers["Authorization"] == "Bearer secret"


def test_plan_omits_max_cost_when_not_given() -> None:
    handler, seen = sequence(httpx.Response(200, json=PLAN_BODY))
    with make_client(handler) as client:
        client.plan("A scenario long enough.")
    assert json.loads(seen[0].content) == {"scenario": "A scenario long enough."}


def test_health_and_usage() -> None:
    handler, seen = sequence(
        httpx.Response(200, json={"status": "ok", "version": "1"}),
        httpx.Response(200, json={"total_cost_usd": 1.5, "requests": 3}),
    )
    with make_client(handler) as client:
        assert client.health().status == "ok"
        assert client.usage() == {"total_cost_usd": 1.5, "requests": 3}
    assert [r.url.path for r in seen] == ["/healthz", "/v1/usage"]


def test_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMPLIANCE_PLANNER_URL", "http://from-env:9000/")
    client = PlannerClient()
    assert client.base_url == "http://from-env:9000"
    client.close()


@pytest.mark.parametrize(
    ("status", "error_type", "exc_class"),
    [
        (400, "invalid_request", InvalidRequestError),
        (402, "budget_exceeded", BudgetExceededError),
        (429, "rate_limited", RateLimitedError),
        (502, "provider_error", ServerError),
        (502, "bad_model_output", ServerError),
        (503, "upstream_unavailable", UpstreamUnavailableError),
        (504, "timeout", PlannerTimeoutError),
        (500, "internal_error", ServerError),
    ],
)
def test_error_mapping(status: int, error_type: str, exc_class: type[PlannerError]) -> None:
    handler, _ = sequence(httpx.Response(status, json=error_body(error_type, "nope")))
    with make_client(handler, max_retries=0) as client, pytest.raises(exc_class) as info:
        client.plan("A scenario long enough.")
    assert info.value.status_code == status
    assert info.value.error_type == error_type
    assert info.value.message == "nope"


def test_validation_422_maps_to_invalid_request() -> None:
    handler, _ = sequence(httpx.Response(422, json={"detail": [{"msg": "too short"}]}))
    with make_client(handler) as client, pytest.raises(InvalidRequestError):
        client.plan("short")


def test_non_json_error_body() -> None:
    handler, _ = sequence(httpx.Response(500, text="Internal Server Error"))
    with make_client(handler, max_retries=0) as client, pytest.raises(ServerError) as info:
        client.health()
    assert info.value.message == "Internal Server Error"


def test_retry_then_success(sleeps: list[float]) -> None:
    handler, seen = sequence(
        httpx.Response(503, json=error_body("upstream_unavailable")),
        httpx.Response(502, json=error_body("provider_error")),
        httpx.Response(200, json=PLAN_BODY),
    )
    with make_client(handler) as client:
        result = client.plan("A scenario long enough.")
    assert result.documents_relied_on == ["policy.pdf"]
    assert len(seen) == 3
    assert len(sleeps) == 2


def test_retries_connection_errors_then_raises(sleeps: list[float]) -> None:
    error = httpx.ConnectError("refused")
    handler, seen = sequence(error, error, error)
    with make_client(handler, max_retries=2) as client, pytest.raises(PlannerConnectionError):
        client.health()
    assert len(seen) == 3
    assert len(sleeps) == 2


def test_client_timeout_is_retried_and_typed(sleeps: list[float]) -> None:
    handler, seen = sequence(httpx.ReadTimeout("slow"), httpx.Response(200, json={"status": "ok"}))
    with make_client(handler) as client:
        assert client.health().status == "ok"
    assert len(seen) == 2

    handler, _ = sequence(httpx.ReadTimeout("slow"))
    with make_client(handler, max_retries=0) as client, pytest.raises(PlannerTimeoutError) as info:
        client.health()
    assert info.value.status_code is None


@pytest.mark.parametrize(("status", "error_type"), [(402, "budget_exceeded"), (400, "invalid_request"), (500, "internal_error")])
def test_no_retry_on_non_retryable(status: int, error_type: str, sleeps: list[float]) -> None:
    handler, seen = sequence(
        httpx.Response(status, json=error_body(error_type)),
        httpx.Response(200, json=PLAN_BODY),
    )
    with make_client(handler) as client, pytest.raises(PlannerError):
        client.plan("A scenario long enough.")
    assert len(seen) == 1
    assert sleeps == []


def test_retry_after_is_honoured(sleeps: list[float]) -> None:
    handler, _ = sequence(
        httpx.Response(429, json=error_body("rate_limited"), headers={"Retry-After": "7"}),
        httpx.Response(200, json=PLAN_BODY),
    )
    with make_client(handler) as client:
        client.plan("A scenario long enough.")
    assert sleeps == [7.0]


def test_retry_after_exposed_and_capped(sleeps: list[float]) -> None:
    handler, _ = sequence(
        httpx.Response(429, json=error_body("rate_limited"), headers={"Retry-After": "120"}),
        httpx.Response(429, json=error_body("rate_limited"), headers={"Retry-After": "120"}),
    )
    with make_client(handler, max_retries=1, backoff_max=10) as client, pytest.raises(RateLimitedError) as info:
        client.plan("A scenario long enough.")
    assert info.value.retry_after == 120.0
    assert sleeps == [10.0]


def test_backoff_grows_and_stays_within_bounds(sleeps: list[float]) -> None:
    handler, _ = sequence(*[httpx.Response(504, json=error_body("timeout"))] * 4)
    with make_client(handler, backoff_base=1.0) as client, pytest.raises(PlannerTimeoutError):
        client.plan("A scenario long enough.")
    assert len(sleeps) == 3
    for attempt, delay in enumerate(sleeps):
        assert 0 <= delay <= 2**attempt


def test_max_retries_zero_disables_retries(sleeps: list[float]) -> None:
    handler, seen = sequence(httpx.Response(503, json=error_body("upstream_unavailable")))
    with make_client(handler, max_retries=0) as client, pytest.raises(UpstreamUnavailableError):
        client.plan("A scenario long enough.")
    assert len(seen) == 1
    assert sleeps == []


def make_async_client(handler: Handler, **kwargs: object) -> AsyncPlannerClient:
    return AsyncPlannerClient("http://planner.test", transport=httpx.MockTransport(handler), **kwargs)


@pytest.mark.asyncio
async def test_async_plan_success() -> None:
    handler, seen = sequence(httpx.Response(200, json=PLAN_BODY))
    async with make_async_client(handler) as client:
        result = await client.plan("A scenario long enough.", max_cost_usd=0.1)
    assert result.usage.cost_usd == 0.012
    assert json.loads(seen[0].content)["max_cost_usd"] == 0.1


@pytest.mark.asyncio
async def test_async_health_and_usage() -> None:
    handler, _ = sequence(
        httpx.Response(200, json={"status": "ok"}),
        httpx.Response(200, json={"total_cost_usd": 0.0}),
    )
    async with make_async_client(handler) as client:
        assert (await client.health()).status == "ok"
        assert await client.usage() == {"total_cost_usd": 0.0}


@pytest.mark.asyncio
async def test_async_retry_then_success(sleeps: list[float]) -> None:
    handler, seen = sequence(
        httpx.Response(429, json=error_body("rate_limited"), headers={"Retry-After": "2"}),
        httpx.ConnectError("refused"),
        httpx.Response(200, json=PLAN_BODY),
    )
    async with make_async_client(handler) as client:
        await client.plan("A scenario long enough.")
    assert len(seen) == 3
    assert sleeps[0] == 2.0
    assert len(sleeps) == 2


@pytest.mark.asyncio
async def test_async_no_retry_on_budget_exceeded(sleeps: list[float]) -> None:
    handler, seen = sequence(httpx.Response(402, json=error_body("budget_exceeded", "cap hit")))
    async with make_async_client(handler) as client:
        with pytest.raises(BudgetExceededError) as info:
            await client.plan("A scenario long enough.")
    assert info.value.message == "cap hit"
    assert len(seen) == 1
    assert sleeps == []
