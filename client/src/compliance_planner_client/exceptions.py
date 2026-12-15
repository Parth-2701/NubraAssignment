from __future__ import annotations

from typing import Any

import httpx


class PlannerError(Exception):
    """Base class for every error raised by the client."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        body: Any = None,
        retry_after: float | None = None,
        request_id: str | None = None,
        usage: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.body = body
        self.retry_after = retry_after
        self.request_id = request_id
        self.usage = usage

    def __str__(self) -> str:
        parts = [p for p in (str(self.status_code) if self.status_code else None, self.error_type) if p]
        prefix = f"[{' '.join(parts)}] " if parts else ""
        return f"{prefix}{self.message}"


class InvalidRequestError(PlannerError):
    """The server rejected the request (HTTP 400/422). Not retried."""


class IdempotencyConflictError(PlannerError):
    """Idempotency-Key was reused with a different request payload (HTTP 409). Not retried."""


class BudgetExceededError(PlannerError):
    """The cost cap for this request or the service budget was hit (HTTP 402). Not retried."""


class RateLimitedError(PlannerError):
    """Too many requests (HTTP 429). `retry_after` holds the server hint in seconds, if any."""


class PlannerTimeoutError(PlannerError):
    """The server reported a timeout (HTTP 504) or the HTTP call itself timed out."""


class ServerError(PlannerError):
    """The server failed (HTTP 500, or 502 provider_error / bad_model_output)."""


class UpstreamUnavailableError(PlannerError):
    """Every model provider behind the service is unavailable (HTTP 503)."""


class PlannerConnectionError(PlannerError):
    """The service could not be reached."""


_BY_TYPE: dict[str, type[PlannerError]] = {
    "invalid_request": InvalidRequestError,
    "idempotency_conflict": IdempotencyConflictError,
    "budget_exceeded": BudgetExceededError,
    "rate_limited": RateLimitedError,
    "timeout": PlannerTimeoutError,
    "provider_error": ServerError,
    "upstream_error": ServerError,
    "bad_model_output": ServerError,
    "upstream_unavailable": UpstreamUnavailableError,
    "service_unavailable": UpstreamUnavailableError,
    "model_unavailable": UpstreamUnavailableError,
    "internal_error": ServerError,
}

_BY_STATUS: dict[int, type[PlannerError]] = {
    400: InvalidRequestError,
    402: BudgetExceededError,
    409: IdempotencyConflictError,
    422: InvalidRequestError,
    429: RateLimitedError,
    503: UpstreamUnavailableError,
    504: PlannerTimeoutError,
}


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return max(seconds, 0.0)


def error_from_response(response: httpx.Response) -> PlannerError:
    try:
        body: Any = response.json()
    except ValueError:
        body = response.text
    error_type: str | None = None
    request_id: str | None = response.headers.get("X-Request-ID")
    usage: Any = None
    message = f"HTTP {response.status_code}"
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error_type = body["error"].get("type")
        message = body["error"].get("message") or message
        request_id = body["error"].get("request_id") or request_id
        usage = body.get("usage")
    elif isinstance(body, dict) and "detail" in body:
        message = str(body["detail"])
    elif isinstance(body, str) and body:
        message = body[:500]
    exc_class = _BY_TYPE.get(error_type or "") or _BY_STATUS.get(response.status_code)
    if exc_class is None:
        exc_class = ServerError if response.status_code >= 500 else PlannerError
    return exc_class(
        message,
        status_code=response.status_code,
        error_type=error_type,
        body=body,
        retry_after=parse_retry_after(response.headers.get("Retry-After")),
        request_id=request_id,
        usage=usage,
    )
