from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx

from .exceptions import PlannerConnectionError, PlannerError, PlannerTimeoutError

RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 30.0

    def delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.backoff_max)
        ceiling = min(self.backoff_max, self.backoff_base * (2**attempt))
        return random.uniform(0, ceiling)


def is_retryable(error: PlannerError) -> bool:
    if error.status_code is None:
        return isinstance(error, (PlannerConnectionError, PlannerTimeoutError))
    return error.status_code in RETRYABLE_STATUSES


def transport_error(exc: httpx.TransportError) -> PlannerError:
    if isinstance(exc, httpx.TimeoutException):
        return PlannerTimeoutError(f"Request timed out: {exc!r}")
    return PlannerConnectionError(f"Could not reach the service: {exc!r}")


def sleep(seconds: float) -> None:
    time.sleep(seconds)


async def async_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)
