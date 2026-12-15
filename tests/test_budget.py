from __future__ import annotations

import asyncio
import json

import pytest

from app.errors import BudgetExceededError
from app.llm.budget import BudgetLedger, RequestBudget


async def test_concurrent_reservations_never_overspend(tmp_path):
    ledger = BudgetLedger(total_budget_usd=1.0, path=tmp_path / "ledger.json")

    async def one_call(i: int) -> float | None:
        budget = RequestBudget(cap_usd=0.5, ledger=ledger)
        try:
            reservation = await budget.reserve(0.1)
        except BudgetExceededError as exc:
            assert exc.scope == "total"
            return None
        await asyncio.sleep(0)
        assert ledger.spent_usd + ledger.reserved_usd <= 1.0 + 1e-12
        actual = 0.01 * (i % 7)
        await budget.settle(
            reservation, step="draft", model_id="m", input_tokens=i, output_tokens=1, cost_usd=actual, latency_ms=1
        )
        return actual

    results = await asyncio.gather(*(one_call(i) for i in range(50)))
    settled = [r for r in results if r is not None]

    assert ledger.spent_usd == pytest.approx(sum(settled), abs=1e-12)
    assert ledger.spent_usd <= 1.0
    assert ledger.reserved_usd == pytest.approx(0.0, abs=1e-12)
    assert ledger.calls == len(settled)
    assert ledger.input_tokens == sum(i for i, r in enumerate(results) if r is not None)
    assert len(settled) < 50


async def test_reservations_are_exact_under_load():
    ledger = BudgetLedger(total_budget_usd=0.35)
    budgets = [RequestBudget(cap_usd=1.0, ledger=ledger) for _ in range(50)]

    results = await asyncio.gather(*(b.reserve(0.01) for b in budgets), return_exceptions=True)

    granted = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, BudgetExceededError)]
    assert len(granted) == 35
    assert len(refused) == 15
    assert ledger.reserved_usd == pytest.approx(0.35)

    for budget, reservation in zip(budgets, results):
        if not isinstance(reservation, Exception):
            await budget.release(reservation)
    assert ledger.reserved_usd == pytest.approx(0.0, abs=1e-12)
    assert ledger.spent_usd == 0.0


async def test_request_cap_raises_with_request_scope():
    ledger = BudgetLedger(total_budget_usd=10.0)
    budget = RequestBudget(cap_usd=0.05, ledger=ledger)

    await budget.reserve(0.03)
    with pytest.raises(BudgetExceededError) as info:
        await budget.reserve(0.03)

    assert info.value.scope == "request"
    assert "request cap" in info.value.message
    assert ledger.reserved_usd == pytest.approx(0.03)


async def test_settle_records_call_and_uses_actual_cost():
    ledger = BudgetLedger(total_budget_usd=10.0)
    budget = RequestBudget(cap_usd=1.0, ledger=ledger)

    reservation = await budget.reserve(0.2)
    await budget.settle(
        reservation, step="verify", model_id="m1", input_tokens=100, output_tokens=20, cost_usd=0.05, latency_ms=42
    )
    await budget.settle(
        reservation, step="verify", model_id="m1", input_tokens=100, output_tokens=20, cost_usd=0.05, latency_ms=42
    )

    assert budget.spent_usd == pytest.approx(0.05)
    assert budget.reserved_usd == 0.0
    assert budget.remaining_usd == pytest.approx(0.95)
    assert ledger.calls == 1
    usage = budget.usage()
    assert usage["calls"] == [
        {"step": "verify", "model_id": "m1", "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.05, "latency_ms": 42}
    ]


async def test_ledger_persists_and_reloads(tmp_path):
    path = tmp_path / "data" / "ledger.json"
    ledger = BudgetLedger(total_budget_usd=1.0, path=path)
    budget = RequestBudget(cap_usd=1.0, ledger=ledger)
    reservation = await budget.reserve(0.5)
    await budget.settle(
        reservation, step="draft", model_id="m", input_tokens=7, output_tokens=3, cost_usd=0.4, latency_ms=1
    )

    reloaded = BudgetLedger(total_budget_usd=1.0, path=path)

    assert json.loads(path.read_text(encoding="utf-8"))["spent_usd"] == pytest.approx(0.4)
    assert not (path.parent / "ledger.json.tmp").exists()
    assert (reloaded.spent_usd, reloaded.input_tokens, reloaded.output_tokens, reloaded.calls) == (0.4, 7, 3, 1)
    assert reloaded.reserved_usd == 0.0
    with pytest.raises(BudgetExceededError) as info:
        await reloaded.reserve(0.7)
    assert info.value.scope == "total"
