# compliance-planner-client

Typed Python client for the Compliance Planner service. Sync and async, typed request/response
models, typed exceptions, and retries with backoff. You do not need to read the server code to use it.

## Install

```bash
pip install ./client
# with test tools
pip install "./client[dev]"
```

Requires Python 3.11+, `httpx`, `pydantic` v2.

## Configuration

| Option | Default | Notes |
|---|---|---|
| `base_url` | `$COMPLIANCE_PLANNER_URL` or `http://localhost:8000` | Service root URL |
| `timeout` | `200` seconds | A plan can take a while; this is per HTTP attempt |
| `max_retries` | `3` | `0` disables retries |
| `backoff_base` | `0.5` seconds | Exponential backoff base |
| `backoff_max` | `30` seconds | Cap on any single wait, including `Retry-After` |
| `api_key` | `None` | Sent as `Authorization: Bearer <key>` if set |
| `transport` | `None` | Custom `httpx` transport (e.g. `httpx.MockTransport` in tests) |

## Sync usage

```python
from compliance_planner_client import PlannerClient, BudgetExceededError

with PlannerClient("http://localhost:8000") as client:
    print(client.health().status)

    try:
        result = client.plan(
            "We discovered that a vendor leaked customer emails last week.",
            max_cost_usd=0.05,
        )
    except BudgetExceededError as exc:
        print("Too expensive:", exc.message)
    else:
        for step in result.plan:
            print("-", step.step, [f"{c.document} p.{c.page}" for c in step.citations])
        for item in result.not_allowed:
            print("Not allowed:", item.what, "->", item.alternative)
        for q in result.open_questions:
            print("Open question:", q.question)
        print(f"Cost ${result.usage.cost_usd:.4f} in {result.usage.latency_ms} ms")

    print(client.usage())
```

## Async usage

```python
import asyncio
from compliance_planner_client import AsyncPlannerClient

async def main() -> None:
    async with AsyncPlannerClient() as client:
        result = await client.plan("We want to move payroll data to a new cloud region.")
        print(result.documents_relied_on)

asyncio.run(main())
```

## API

| Method | HTTP | Returns |
|---|---|---|
| `plan(scenario, max_cost_usd=None)` | `POST /v1/plan` | `PlanResponse` |
| `health()` | `GET /healthz` | `HealthResponse` (`status` plus any extra fields) |
| `usage()` | `GET /v1/usage` | `dict` of ledger totals |

`PlanResponse` has `plan: list[PlanStep]`, `not_allowed: list[NotAllowed]`,
`open_questions: list[OpenQuestion]`, `documents_relied_on: list[str]` and `usage: Usage`
(`cost_usd`, `input_tokens`, `output_tokens`, `latency_ms`, `models: list[ModelUse]`).
Every model accepts unknown extra fields, so newer servers do not break older clients
(extras are available via `.model_extra`).

## Exceptions

All errors inherit from `PlannerError`, which carries `status_code`, `error_type`, `message`,
`body` (parsed response body) and `retry_after` (seconds, from the `Retry-After` header).

| Exception | When | Retried |
|---|---|---|
| `InvalidRequestError` | 400 `invalid_request`, 422 validation error | No |
| `BudgetExceededError` | 402 `budget_exceeded` | No |
| `RateLimitedError` | 429 `rate_limited` | Yes |
| `ServerError` | 502 `provider_error` / `bad_model_output` (retried), 500 `internal_error` (not retried) | 502 only |
| `UpstreamUnavailableError` | 503 `upstream_unavailable` | Yes |
| `PlannerTimeoutError` | 504 `timeout`, or the HTTP call timed out on the client (`status_code is None`) | Yes |
| `PlannerConnectionError` | Service unreachable (DNS, refused, reset) | Yes |

## Retries

- Retried: HTTP 429, 502, 503, 504, client-side timeouts and connection errors.
- Never retried: 400, 402, 422, 500 and other 4xx. Budget exceeded is final.
- Wait: `Retry-After` if the server sends it, otherwise a random delay in
  `[0, backoff_base * 2**attempt]` (exponential backoff with full jitter). Every wait is capped at `backoff_max`.
- Up to `max_retries` retries after the first attempt; the last error is raised.

**Cost warning:** `POST /v1/plan` spends money on model calls. If the server did work and then
failed (for example a 504 or a dropped connection), a retry runs the plan again and can be billed
again. Use `max_cost_usd` to cap each attempt, lower `max_retries`, or pass `max_retries=0` to
handle retries yourself.

## Tests

```bash
pip install -e "./client[dev]"
pytest client/tests -q
```

Tests use `httpx.MockTransport`; no running server is needed.
