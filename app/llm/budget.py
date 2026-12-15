from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from app.errors import BudgetExceededError

NANOS_PER_USD = 1_000_000_000


def to_nanos(usd: float) -> int:
    return round(usd * NANOS_PER_USD)


def to_usd(nanos: int) -> float:
    return nanos / NANOS_PER_USD


@dataclass
class Reservation:
    amount_nanos: int
    open: bool = True

    @property
    def amount_usd(self) -> float:
        return to_usd(self.amount_nanos)


@dataclass
class CallRecord:
    step: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


class BudgetLedger:
    def __init__(self, total_budget_usd: float, path: Path | None = None):
        self.total_budget_usd = total_budget_usd
        self.path = path
        self.spent_nanos = 0
        self.reserved_nanos = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self._lock = asyncio.Lock()
        self._load()

    @property
    def spent_usd(self) -> float:
        return to_usd(self.spent_nanos)

    @property
    def reserved_usd(self) -> float:
        return to_usd(self.reserved_nanos)

    async def reserve(self, amount_usd: float) -> Reservation:
        amount_nanos = to_nanos(amount_usd)
        async with self._lock:
            if self.spent_nanos + self.reserved_nanos + amount_nanos > to_nanos(self.total_budget_usd):
                raise BudgetExceededError(
                    f"total budget ${self.total_budget_usd:.4f} would be exceeded: "
                    f"spent ${self.spent_usd:.4f}, reserved ${self.reserved_usd:.4f}, "
                    f"this call needs up to ${amount_usd:.4f}",
                    scope="total",
                )
            self.reserved_nanos += amount_nanos
            return Reservation(amount_nanos=amount_nanos)

    async def settle(self, reservation: Reservation, cost_usd: float, input_tokens: int, output_tokens: int) -> None:
        async with self._lock:
            if not reservation.open:
                return
            reservation.open = False
            self.reserved_nanos -= reservation.amount_nanos
            self.spent_nanos += to_nanos(cost_usd)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls += 1
            self._save()

    async def release(self, reservation: Reservation) -> None:
        async with self._lock:
            if not reservation.open:
                return
            reservation.open = False
            self.reserved_nanos -= reservation.amount_nanos

    def snapshot(self) -> dict[str, float | int]:
        return {
            "total_budget_usd": self.total_budget_usd,
            "spent_usd": self.spent_usd,
            "reserved_usd": self.reserved_usd,
            "remaining_usd": max(0.0, self.total_budget_usd - self.spent_usd - self.reserved_usd),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": self.calls,
        }

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.spent_nanos = to_nanos(float(data.get("spent_usd", 0.0)))
        self.input_tokens = int(data.get("input_tokens", 0))
        self.output_tokens = int(data.get("output_tokens", 0))
        self.calls = int(data.get("calls", 0))

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "spent_usd": self.spent_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": self.calls,
        }
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)


class RequestBudget:
    def __init__(self, cap_usd: float, ledger: BudgetLedger):
        self.cap_usd = cap_usd
        self.ledger = ledger
        self.spent_nanos = 0
        self.reserved_nanos = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls: list[CallRecord] = []
        self._lock = asyncio.Lock()

    @property
    def spent_usd(self) -> float:
        return to_usd(self.spent_nanos)

    @property
    def reserved_usd(self) -> float:
        return to_usd(self.reserved_nanos)

    @property
    def remaining_usd(self) -> float:
        return max(0.0, to_usd(to_nanos(self.cap_usd) - self.spent_nanos - self.reserved_nanos))

    async def reserve(self, amount_usd: float) -> Reservation:
        async with self._lock:
            if self.spent_nanos + self.reserved_nanos + to_nanos(amount_usd) > to_nanos(self.cap_usd):
                raise BudgetExceededError(
                    f"request cap ${self.cap_usd:.4f} would be exceeded: "
                    f"spent ${self.spent_usd:.4f}, reserved ${self.reserved_usd:.4f}, "
                    f"this call needs up to ${amount_usd:.4f}",
                    scope="request",
                )
            reservation = await self.ledger.reserve(amount_usd)
            self.reserved_nanos += reservation.amount_nanos
            return reservation

    async def settle(
        self,
        reservation: Reservation,
        *,
        step: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        latency_ms: int,
    ) -> None:
        async with self._lock:
            if not reservation.open:
                return
            await self.ledger.settle(reservation, cost_usd, input_tokens, output_tokens)
            self.reserved_nanos -= reservation.amount_nanos
            self.spent_nanos += to_nanos(cost_usd)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls.append(CallRecord(step, model_id, input_tokens, output_tokens, cost_usd, latency_ms))

    async def release(self, reservation: Reservation) -> None:
        async with self._lock:
            if not reservation.open:
                return
            await self.ledger.release(reservation)
            self.reserved_nanos -= reservation.amount_nanos

    def usage(self) -> dict[str, object]:
        return {
            "cost_usd": self.spent_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": [asdict(c) for c in self.calls],
        }
