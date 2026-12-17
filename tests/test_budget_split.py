from __future__ import annotations

import pytest

from app.config import DEFAULT_MAX_COST_PER_REQUEST_USD, Settings
from app.evaluation.cli import parse_args as eval_parse_args
from app.llm.budget import BudgetLedger
from app.optimize.cli import parse_args as optimize_parse_args


def test_optimize_budget_of_five_is_accepted():
    args = optimize_parse_args(["--eval", "eval/scenarios.jsonl", "--min-quality", "0.8", "--budget-usd", "5"])
    assert args.budget_usd == 5.0


def test_total_budget_fifty_starts(monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET_USD", "50")
    assert Settings.from_env().total_budget_usd == 50.0


def test_default_per_request_cap_allows_paid_model(monkeypatch):
    monkeypatch.delenv("MAX_COST_PER_REQUEST_USD", raising=False)
    assert Settings.from_env().max_cost_per_request_usd == DEFAULT_MAX_COST_PER_REQUEST_USD == 1.00


async def test_optimize_ledger_is_separate_from_service_ledger(tmp_path):
    service = BudgetLedger(5.0, tmp_path / "ledger.db", stage="serve")
    optimizer = BudgetLedger(5.0, None, stage="optimize", stage_budget_usd=5.0)
    try:
        reservation = await optimizer.reserve(4.9, step="draft", configured_model_id="m")
        await optimizer.settle(reservation, 4.9, 100, 50)
        assert optimizer.spent_usd == pytest.approx(4.9)
        assert service.spent_usd == 0.0
        served = await service.reserve(4.0, step="draft", configured_model_id="m")
        await service.settle(served, 4.0, 100, 50)
    finally:
        service.close()
        optimizer.close()


async def test_optimizer_budget_is_enforced_hard():
    optimizer = BudgetLedger(5.0, None, stage="optimize", stage_budget_usd=5.0)
    try:
        reservation = await optimizer.reserve(4.9, step="draft", configured_model_id="m")
        await optimizer.settle(reservation, 4.9, 100, 50)
        with pytest.raises(Exception, match="budget|exceed"):
            await optimizer.reserve(0.2, step="draft", configured_model_id="m")
    finally:
        optimizer.close()
