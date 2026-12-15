from __future__ import annotations

import asyncio

import pytest

from app.errors import RateLimitedError
from app.llm.ratelimit import RateLimiter, Ticket


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        wake_at = self.now + seconds
        await asyncio.sleep(0)
        self.now = max(self.now, wake_at)


def max_in_any_window(tickets: list[Ticket], window_s: float) -> tuple[int, int]:
    max_requests = 0
    max_tokens = 0
    for start in tickets:
        inside = [t for t in tickets if start.started_at <= t.started_at < start.started_at + window_s]
        max_requests = max(max_requests, len(inside))
        max_tokens = max(max_tokens, sum(t.tokens for t in inside))
    return max_requests, max_tokens


async def test_100_concurrent_acquires_respect_rpm_and_tpm():
    clock = FakeClock()
    limiter = RateLimiter(rpm=10, tpm=1000, clock=clock, sleep=clock.sleep)

    tickets = await asyncio.gather(*(limiter.acquire(90) for _ in range(100)))

    max_requests, max_tokens = max_in_any_window(list(tickets), 60.0)
    assert len(tickets) == 100
    assert max_requests <= 10
    assert max_tokens <= 1000
    assert clock.now >= 9 * 60


async def test_tpm_is_the_binding_limit():
    clock = FakeClock()
    limiter = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)

    tickets = await asyncio.gather(*(limiter.acquire(300) for _ in range(30)))

    max_requests, max_tokens = max_in_any_window(list(tickets), 60.0)
    assert max_requests <= 3
    assert max_tokens <= 1000


async def test_record_corrects_estimate_and_frees_tokens():
    clock = FakeClock()
    limiter = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)

    first = await limiter.acquire(900)
    limiter.record(first, 100)
    await limiter.acquire(800)

    assert clock.now == 0.0
    assert limiter.usage() == (2, 900)


async def test_oversized_request_runs_alone_when_window_empty():
    clock = FakeClock()
    limiter = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)

    big = await limiter.acquire(5000)
    small = await limiter.acquire(10)

    assert big.started_at == 0.0
    assert small.started_at >= 60.0


async def test_wait_beyond_deadline_raises():
    clock = FakeClock()
    limiter = RateLimiter(rpm=1, tpm=1000, clock=clock, sleep=clock.sleep)

    await limiter.acquire(10)
    with pytest.raises(RateLimitedError):
        await limiter.acquire(10, max_wait_s=5.0)
    second = await limiter.acquire(10, max_wait_s=120.0)

    assert second.started_at >= 60.0
