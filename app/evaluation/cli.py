from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from app.bootstrap import build_offline_stack
from app.config import EVAL_MAX_BUDGET_USD, GLOBAL_HARD_CAP_USD, get_settings, load_selected
from app.evaluation.runner import EvalSummary, run_eval
from app.evaluation.scenarios import load_scenarios
from app.llm.budget import BudgetLedger


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="evaluate", description="Run the planner on the evaluation set and score it.")
    p.add_argument("--eval", type=Path, default=Path("eval/scenarios.jsonl"))
    p.add_argument("--models", type=Path, default=settings.models_config)
    p.add_argument("--selected", type=Path, default=settings.selected_config)
    p.add_argument("--budget-usd", type=float, default=EVAL_MAX_BUDGET_USD)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--only", nargs="*", default=None, help="scenario ids to run")
    p.add_argument("--out", type=Path, default=Path("reports/eval"))
    args = p.parse_args(argv)
    if args.budget_usd <= 0 or args.budget_usd > GLOBAL_HARD_CAP_USD:
        p.error(f"--budget-usd must be > 0 and <= {GLOBAL_HARD_CAP_USD:.2f}")
    return args


def markdown(summary: EvalSummary, assignment: dict[str, str]) -> str:
    lines = [
        "# Evaluation report", "",
        "Models: " + ", ".join(f"{k}={v}" for k, v in assignment.items()), "",
        "| metric | value |", "|---|---|",
        f"| scenarios | {summary.n} (failed {summary.failed}) |",
        f"| quality (composite) | {summary.quality:.3f} |",
        f"| accuracy (key-point coverage) | {summary.accuracy:.3f} |",
        f"| hallucination rate | {summary.hallucination_rate:.3f} |",
        f"| citation recall | {summary.citation_recall:.3f} |",
        f"| cost per answer | ${summary.cost_per_answer_usd:.5f} |",
        f"| latency p50 / p95 | {summary.p50_latency_ms} / {summary.p95_latency_ms} ms |",
        f"| judge cost (not in cost per answer) | ${summary.judge_cost_usd:.4f} |",
        "", "| id | category | quality | key points | expectations | citations | unsupported / claims | cost | error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.results:
        lines.append(
            f"| {r.id} | {r.category} | {r.quality:.2f} | {r.key_point_coverage:.2f} | {r.expectation_score:.2f} | "
            f"{r.citation_recall:.2f} | {r.unsupported_claims}/{r.claims} | ${r.cost_usd:.4f} | {r.error} |"
        )
    return "\n".join(lines) + "\n"


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    stack = build_offline_stack(settings, args.models)
    selected = load_selected(args.selected, stack.models)
    scenarios = load_scenarios(args.eval)
    if args.only:
        scenarios = [s for s in scenarios if s.id in set(args.only)]
    ledger = BudgetLedger(
        settings.total_budget_usd,
        settings.ledger_path,
        stage="evaluate",
        stage_budget_usd=args.budget_usd,
    )
    try:
        summary = await run_eval(
            stack.planner, stack.judge, scenarios, selected, ledger,
            settings.max_cost_per_request_usd, args.concurrency, keep_responses=True,
        )
    finally:
        await stack.gateway.aclose()
        ledger.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps({"summary": summary.row(), "assignment": selected.steps, "results": [asdict(r) for r in summary.results]}, indent=2),
        encoding="utf-8",
    )
    args.out.with_suffix(".md").write_text(markdown(summary, selected.steps), encoding="utf-8")
    print(markdown(summary, selected.steps))
    return 0


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
