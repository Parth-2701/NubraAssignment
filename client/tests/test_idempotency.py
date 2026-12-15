from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from compliance_planner_client import AsyncPlannerClient, IdempotencyConflictError, PlannerClient

PLAN_BODY: dict[str, Any] = {
    "plan": [
        {
            "step": "Notify the regulator within 72 hours",
            "why": "Breach notification rule",
            "citations": [{"document": "policy.pdf", "page": 3, "quote": "within 72 hours"}],
        }
    ],
    "not_allowed": [],
    "open_questions": [],
    "documents_relied_on": ["policy.pdf"],
    "usage": {
        "cost_usd": 0.012,
        "input_tokens": 1200,
        "output_tokens": 300,
        "latency_ms": 4200,
        "models": [{"step": "draft", "model": "model-a"}],
    },
}


def error_body(error_type: str, message: str = "boom") -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message}}


def sequence(*responses: httpx.Response | Exception) -> tuple[Callable[[httpx.Request], httpx.Response], list[httpx.Request]]:
    queue = list(responses)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return handler, seen


def test_sync_reuses_idempotency_key_across_retries(sleeps: list[float]) -> None:
    handler, seen = sequence(
        httpx.Response(503, json=error_body("upstream_unavailable")),
        httpx.Response(200, json=PLAN_BODY),
    )
    with PlannerClient("http://planner.test", transport=httpx.MockTransport(handler)) as client:
        res = client.plan("A scenario long enough for testing.")
    assert res.plan
    keys = [r.headers.get("Idempotency-Key") for r in seen]
    assert len(keys) == 2 and keys[0] and keys[0] == keys[1]


@pytest.mark.asyncio
async def test_async_reuses_idempotency_key_across_retries(sleeps: list[float]) -> None:
    handler, seen = sequence(
        httpx.Response(502, json=error_body("provider_error")),
        httpx.Response(200, json=PLAN_BODY),
    )
    async with AsyncPlannerClient("http://planner.test", transport=httpx.MockTransport(handler)) as client:
        res = await client.plan("A scenario long enough for testing.")
    assert res.plan
    keys = [r.headers.get("Idempotency-Key") for r in seen]
    assert len(keys) == 2 and keys[0] and keys[0] == keys[1]


def test_409_idempotency_conflict_not_retried_and_exposes_metadata(sleeps: list[float]) -> None:
    body = {
        "error": {
            "type": "idempotency_conflict",
            "message": "payload mismatch",
            "request_id": "req-abc",
            "retryable": False,
        },
        "usage": {"cost_usd": 0.001, "input_tokens": 10, "output_tokens": 5},
    }
    handler, seen = sequence(
        httpx.Response(409, json=body, headers={"X-Request-ID": "req-abc"}),
        httpx.Response(200, json=PLAN_BODY),
    )
    with PlannerClient("http://planner.test", transport=httpx.MockTransport(handler)) as client, pytest.raises(IdempotencyConflictError) as info:
        client.plan("A scenario long enough for testing.")
    assert len(seen) == 1
    assert sleeps == []
    assert info.value.request_id == "req-abc"
    assert info.value.usage == {"cost_usd": 0.001, "input_tokens": 10, "output_tokens": 5}
