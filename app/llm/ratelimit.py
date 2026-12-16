from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.errors import ModelBusyError


@dataclass
class Ticket:
    started_at: float
    tokens: int


class RateLimiter:
    def __init__(
        self,
        rpm: int,
        tpm: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        name: str = "model",
    ):
        self.rpm = rpm
        self.tpm = tpm
        self.window_s = window_s
        self.clock = clock
        self.sleep = sleep
        self.name = name
        self._tickets: deque[Ticket] = deque()
        self._lock = asyncio.Lock()
        self._paused_until = 0.0
        self.waits = 0
        self.throttles = 0
        self.queue_wait_ms = 0

    def pause(self, seconds: float) -> None:
        self._paused_until = max(self._paused_until, self.clock() + max(0.0, seconds))

    async def acquire(self, estimated_tokens: int, max_wait_s: float | None = None) -> Ticket:
        deadline = None if max_wait_s is None else self.clock() + max(0.0, max_wait_s)
        while True:
            async with self._lock:
                now = self.clock()
                self._drop_expired(now)
                wait_s = self._wait_needed(now, estimated_tokens)
                if wait_s <= 0:
                    ticket = Ticket(started_at=now, tokens=estimated_tokens)
                    self._tickets.append(ticket)
                    return ticket
            if deadline is not None and now + wait_s > deadline:
                self.throttles += 1
                raise ModelBusyError(
                    f"{self.name}: rate limit would need a {wait_s:.1f}s wait, more than the call allows", wait_s
                )
            self.waits += 1
            self.queue_wait_ms += int(wait_s * 1000)
            await self.sleep(wait_s)

    def record(self, ticket: Ticket, actual_tokens: int) -> None:
        ticket.tokens = max(0, actual_tokens)

    async def release(self, ticket: Ticket) -> None:
        """Remove an unused ticket if a multi-limiter acquire aborts before dispatch."""
        async with self._lock:
            try:
                self._tickets.remove(ticket)
            except ValueError:
                pass

    def usage(self) -> tuple[int, int]:
        self._drop_expired(self.clock())
        return len(self._tickets), sum(t.tokens for t in self._tickets)

    def stats(self) -> dict[str, int]:
        reqs, toks = self.usage()
        return {
            "active_rpm": reqs,
            "active_tpm": toks,
            "waits": self.waits,
            "throttles": self.throttles,
            "queue_wait_ms": self.queue_wait_ms,
        }

    def _drop_expired(self, now: float) -> None:
        while self._tickets and self._tickets[0].started_at + self.window_s <= now:
            self._tickets.popleft()

    def _wait_needed(self, now: float, tokens: int) -> float:
        if self._paused_until > now:
            return self._paused_until - now
        wait_for_request = 0.0
        if len(self._tickets) >= self.rpm:
            oldest_to_free = self._tickets[len(self._tickets) - self.rpm]
            wait_for_request = oldest_to_free.started_at + self.window_s - now
        return max(wait_for_request, self._wait_for_tokens(now, tokens))

    def _wait_for_tokens(self, now: float, tokens: int) -> float:
        used = sum(t.tokens for t in self._tickets)
        if used + tokens <= self.tpm:
            return 0.0
        for ticket in self._tickets:
            used -= ticket.tokens
            if used + tokens <= self.tpm or used == 0:
                return ticket.started_at + self.window_s - now
        return 0.0