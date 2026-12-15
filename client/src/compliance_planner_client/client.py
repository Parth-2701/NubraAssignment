from __future__ import annotations

import os
import uuid
from types import TracebackType
from typing import Any, Self

import httpx

from . import _retry
from .exceptions import PlannerError, ServerError, error_from_response
from .models import HealthResponse, PlanRequest, PlanResponse

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_TIMEOUT_S = 200.0
ENV_BASE_URL = "COMPLIANCE_PLANNER_URL"


def _resolve_base_url(base_url: str | None) -> str:
    return (base_url or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")


def _headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": "compliance-planner-client/0.1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _plan_payload(scenario: str, max_cost_usd: float | None) -> dict[str, Any]:
    return PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd).model_dump(exclude_none=True)


def _json(response: httpx.Response) -> Any:
    if response.is_success:
        try:
            return response.json()
        except ValueError as exc:
            raise ServerError(
                "Response body is not valid JSON", status_code=response.status_code, body=response.text
            ) from exc
    raise error_from_response(response)


class PlannerClient:
    """Synchronous client for the Compliance Planner service.

    Retries 429/502/503/504, timeouts and connection errors with exponential backoff and jitter,
    honouring Retry-After. A retried `plan()` call may be billed again by the service; pass
    `max_retries=0` to disable retries.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 30.0,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = _resolve_base_url(base_url)
        self.retry_policy = _retry.RetryPolicy(max_retries, backoff_base, backoff_max)
        self._http = httpx.Client(
            base_url=self.base_url, timeout=timeout, headers=_headers(api_key), transport=transport
        )

    def plan(self, scenario: str, max_cost_usd: float | None = None, *, idempotency_key: str | None = None) -> PlanResponse:
        """Ask for a compliance plan for `scenario`, optionally capping spend at `max_cost_usd`."""
        key = idempotency_key or uuid.uuid4().hex
        data = self._request("POST", "/v1/plan", json=_plan_payload(scenario, max_cost_usd), headers={"Idempotency-Key": key})
        return PlanResponse.model_validate(data)

    def health(self) -> HealthResponse:
        """Return the service health status."""
        return HealthResponse.model_validate(self._request("GET", "/healthz"))

    def usage(self) -> dict[str, Any]:
        """Return the service's cost ledger totals as a plain dict."""
        return self._request("GET", "/v1/usage")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        attempt = 0
        while True:
            try:
                try:
                    response = self._http.request(method, path, **kwargs)
                except httpx.TransportError as exc:
                    raise _retry.transport_error(exc) from exc
                return _json(response)
            except PlannerError as error:
                if attempt >= self.retry_policy.max_retries or not _retry.is_retryable(error):
                    raise
                _retry.sleep(self.retry_policy.delay(attempt, error.retry_after))
                attempt += 1


class AsyncPlannerClient:
    """Asynchronous client for the Compliance Planner service.

    Same behaviour and retry policy as `PlannerClient`. A retried `plan()` call may be billed
    again by the service; pass `max_retries=0` to disable retries.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 30.0,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = _resolve_base_url(base_url)
        self.retry_policy = _retry.RetryPolicy(max_retries, backoff_base, backoff_max)
        self._http = httpx.AsyncClient(
            base_url=self.base_url, timeout=timeout, headers=_headers(api_key), transport=transport
        )

    async def plan(self, scenario: str, max_cost_usd: float | None = None, *, idempotency_key: str | None = None) -> PlanResponse:
        """Ask for a compliance plan for `scenario`, optionally capping spend at `max_cost_usd`."""
        key = idempotency_key or uuid.uuid4().hex
        data = await self._request("POST", "/v1/plan", json=_plan_payload(scenario, max_cost_usd), headers={"Idempotency-Key": key})
        return PlanResponse.model_validate(data)

    async def health(self) -> HealthResponse:
        """Return the service health status."""
        return HealthResponse.model_validate(await self._request("GET", "/healthz"))

    async def usage(self) -> dict[str, Any]:
        """Return the service's cost ledger totals as a plain dict."""
        return await self._request("GET", "/v1/usage")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        attempt = 0
        while True:
            try:
                try:
                    response = await self._http.request(method, path, **kwargs)
                except httpx.TransportError as exc:
                    raise _retry.transport_error(exc) from exc
                return _json(response)
            except PlannerError as error:
                if attempt >= self.retry_policy.max_retries or not _retry.is_retryable(error):
                    raise
                await _retry.async_sleep(self.retry_policy.delay(attempt, error.retry_after))
                attempt += 1
