from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

import yaml

from app.bootstrap import build_offline_stack
from app.config import GLOBAL_HARD_CAP_USD, OPTIMIZER_MAX_BUDGET_USD, PIPELINE_STEPS, get_settings, models_config_hash
from app.evaluation.judge import METRIC_VERSION
from app.evaluation.scenarios import load_scenarios
from app.llm.budget import BudgetLedger
from app.optimize.search import ModelSearch, best_effort, combo_label, write_csv
from app.pipeline.steps import prompt_version_hash


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="optimize", description="Pick the cheapest model per pipeline step that meets a quality bar.")
    p.add_argument("--eval", type=Path, default=Path("eval/scenarios.jsonl"))
    p.add_argument("--min-quality", type=float, default=0.82)
    p.add_argument("--budget-usd", type=float, default=OPTIMIZER_MAX_BUDGET_USD)
    p.add_argument("--models", type=Path, default=settings.models_config)
    p.add_argument("--selected-out", type=Path, default=Path("config/selected.yaml"))
    p.add_argument("--report", type=Path, default=Path("reports/optimize.csv"))
    p.add_argument("--screen-size", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--per-answer-cap-usd", type=float, default=settings.max_cost_per_request_usd)
    p.add_argument("--no-cache", action="store_true", help="disable persistent evaluation LLM cache")
    args = p.parse_args(argv)
    if args.budget_usd <= 0 or args.budget_usd > GLOBAL_HARD_CAP_USD:
        p.error(f"--budget-usd must be > 0 and <= {GLOBAL_HARD_CAP_USD:.2f}")
    if args.budget_usd > OPTIMIZER_MAX_BUDGET_USD:
        p.error(f"--budget-usd for optimize must be <= {OPTIMIZER_MAX_BUDGET_USD:.2f}")
    return args


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    stack = build_offline_stack(settings, args.models, cache_enabled=not getattr(args, "no_cache", False))
    scenarios = load_scenarios(args.eval)
    print(f"models available: {', '.join(m.id for m in stack.available)}; judge: {stack.judge.chain[0]}")
    print(f"scenarios: {len(scenarios)}; min quality {args.min_quality}; search budget ${args.budget_usd:.2f}")
    ledger = BudgetLedger(
        settings.total_budget_usd,
        settings.ledger_path,
        stage="optimize",
        stage_budget_usd=args.budget_usd,
    )
    search = ModelSearch(
        stack.planner, stack.judge, stack.models, stack.available, scenarios,
        args.min_quality, args.budget_usd, args.per_answer_cap_usd, args.screen_size, args.concurrency,
        ledger=ledger,
    )
    try:
        chosen, trials = await search.run()
        write_csv(args.report, trials, search.state.ledger)

        meets_bar = chosen is not None
        if chosen is None:
            best = best_effort(trials)
            if best is None:
                print("no combination could be evaluated within the budget; nothing written to selected config")
                return 2
            chosen = best.assignment
            print(f"WARNING: no combination met quality {args.min_quality}; writing the best one found")

        final = next((t for t in reversed(trials) if t.assignment == chosen and t.summary is not None), None)
        selected = {
            "steps": chosen,
            "fallbacks": search.fallbacks(chosen),
            "optimized": {
                "date": date.today().isoformat(),
                "min_quality": args.min_quality,
                "meets_quality_bar": meets_bar,
                "quality": final.summary.quality if final else None,
                "hallucination_rate": final.summary.hallucination_rate if final else None,
                "cost_per_answer_usd": final.summary.cost_per_answer_usd if final else None,
                "search_spend_usd": round(search.state.ledger.spent_usd, 6),
                "cache_hits": stack.gateway.hits,
                "cache_saved_usd": round(stack.gateway.saved_usd, 6),
                "metric_version": METRIC_VERSION,
                "models_hash": models_config_hash(stack.models),
                "prompt_hash": prompt_version_hash(),
            },
        }
        args.selected_out.parent.mkdir(parents=True, exist_ok=True)
        args.selected_out.write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        print(f"\nselected: {combo_label(chosen)}")
        print(f"wrote {args.selected_out} and {args.report}; search spent ${search.state.ledger.spent_usd:.4f} "
              f"(cache saved ${stack.gateway.saved_usd:.4f}); trials: {len(trials)}")
        if search.state.stopped:
            print(search.state.stopped)
        return 0 if meets_bar else 2
    finally:
        await stack.gateway.aclose()
        ledger.close()


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
