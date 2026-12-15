from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

import yaml

from app.bootstrap import build_offline_stack
from app.config import PIPELINE_STEPS, get_settings
from app.evaluation.scenarios import load_scenarios
from app.optimize.search import ModelSearch, best_effort, combo_label, write_csv


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="optimize", description="Pick the cheapest model per pipeline step that meets a quality bar.")
    p.add_argument("--eval", type=Path, default=Path("eval/scenarios.jsonl"))
    p.add_argument("--min-quality", type=float, default=0.8)
    p.add_argument("--budget-usd", type=float, default=5.0)
    p.add_argument("--models", type=Path, default=settings.models_config)
    p.add_argument("--selected-out", type=Path, default=Path("config/selected.yaml"))
    p.add_argument("--report", type=Path, default=Path("reports/optimize.csv"))
    p.add_argument("--screen-size", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--per-answer-cap-usd", type=float, default=settings.max_cost_per_request_usd)
    return p.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    stack = build_offline_stack(settings, args.models)
    scenarios = load_scenarios(args.eval)
    print(f"models available: {', '.join(m.id for m in stack.available)}; judge: {stack.judge.chain[0]}")
    print(f"scenarios: {len(scenarios)}; min quality {args.min_quality}; search budget ${args.budget_usd:.2f}")
    search = ModelSearch(
        stack.planner, stack.judge, stack.models, stack.available, scenarios,
        args.min_quality, args.budget_usd, args.per_answer_cap_usd, args.screen_size, args.concurrency,
    )
    try:
        chosen, trials = await search.run()
    finally:
        await stack.gateway.aclose()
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


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
