from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

import yaml

from app.bootstrap import build_offline_stack
from app.config import GLOBAL_HARD_CAP_USD, OPTIMIZER_MAX_BUDGET_USD, PIPELINE_STEPS, get_settings, models_config_hash
from app.evaluation.cli import dataset_hash, git_commit_sha
from app.evaluation.judge import METRIC_VERSION
from app.evaluation.scenarios import load_scenarios
from app.llm.budget import BudgetLedger
from app.optimize.search import (
    ModelSearch,
    best_effort,
    combo_label,
    probe_models_health,
    write_optimize_reports,
)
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
    p.add_argument("--beam-width", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--per-answer-cap-usd", type=float, default=settings.max_cost_per_request_usd)
    p.add_argument("--no-cache", action="store_true", help="disable persistent evaluation LLM cache")
    p.add_argument("--skip-health-check", action="store_true", help="skip low-token provider health check before search")
    args = p.parse_args(argv)
    if args.budget_usd <= 0 or args.budget_usd > GLOBAL_HARD_CAP_USD:
        p.error(f"--budget-usd must be > 0 and <= {GLOBAL_HARD_CAP_USD:.2f}")
    if args.budget_usd > OPTIMIZER_MAX_BUDGET_USD:
        p.error(f"--budget-usd for optimize must be <= {OPTIMIZER_MAX_BUDGET_USD:.2f}")
    if args.min_quality <= 0 or args.min_quality > 1.0:
        p.error("--min-quality must be in (0, 1.0]")
    return args


async def run(args: argparse.Namespace, transport=None) -> int:
    settings = get_settings()
    stack = build_offline_stack(
        settings,
        args.models,
        transport=transport,
        cache_enabled=not getattr(args, "no_cache", False),
    )
    scenarios = load_scenarios(args.eval)
    exploratory = args.min_quality < 0.80
    ledger = BudgetLedger(
        settings.total_budget_usd,
        settings.ledger_path,
        stage="optimize",
        stage_budget_usd=args.budget_usd,
    )
    try:
        health_report: list[dict] = []
        healthy_models = stack.available
        if not getattr(args, "skip_health_check", False):
            print("probing configured models (low-token health check)...")
            healthy_models, health_report = await probe_models_health(
                stack.gateway,
                stack.available,
                ledger,
                per_call_cap_usd=min(0.02, args.per_answer_cap_usd),
            )
            if not healthy_models:
                print("no healthy models available after health probe; aborting optimize without altering selected.yaml")
                write_optimize_reports(
                    args.report,
                    [],
                    ledger,
                    chosen=None,
                    best_effort_trial=None,
                    min_quality=args.min_quality,
                    metadata={
                        "eval_path": str(args.eval),
                        "dataset_hash": dataset_hash(args.eval),
                        "metric_version": METRIC_VERSION,
                        "models_hash": models_config_hash(stack.models),
                        "prompt_hash": prompt_version_hash(),
                        "git_commit": git_commit_sha(),
                        "exploratory": exploratory,
                        "health_checks": health_report,
                    },
                )
                return 2
            healthy_ids = {m.id for m in healthy_models}
            filtered_judge = [mid for mid in stack.judge.chain if mid in healthy_ids]
            if filtered_judge:
                stack.judge.chain = filtered_judge

        print(f"models healthy: {', '.join(m.id for m in healthy_models)}; judge: {stack.judge.chain[0]}")
        print(f"scenarios: {len(scenarios)}; min quality {args.min_quality}; search budget ${args.budget_usd:.2f}")
        if exploratory:
            print("WARNING: EXPLORATORY / NOT ACCEPTED (--min-quality < 0.80); will not overwrite selected.yaml")

        search = ModelSearch(
            stack.planner,
            stack.judge,
            stack.models,
            healthy_models,
            scenarios,
            args.min_quality,
            args.budget_usd,
            args.per_answer_cap_usd,
            args.screen_size,
            args.concurrency,
            ledger=ledger,
            beam_width=getattr(args, "beam_width", 2),
        )
        chosen, trials = await search.run()
        best = best_effort(trials)
        metadata = {
            "eval_path": str(args.eval),
            "dataset_hash": dataset_hash(args.eval),
            "metric_version": METRIC_VERSION,
            "models_hash": models_config_hash(stack.models),
            "prompt_hash": prompt_version_hash(),
            "index_hash": stack.planner.retriever.index_hash,
            "git_commit": git_commit_sha(),
            "exploratory": exploratory,
            "cache_hits": stack.gateway.hits,
            "cache_misses": stack.gateway.misses,
            "cache_saved_usd": round(stack.gateway.saved_usd, 6),
            "health_checks": health_report,
        }
        write_optimize_reports(
            args.report,
            trials,
            search.state.ledger,
            chosen=chosen,
            best_effort_trial=best,
            min_quality=args.min_quality,
            metadata=metadata,
        )

        meets_bar = chosen is not None and not exploratory
        candidate_assignment = chosen
        if chosen is None:
            if best is None:
                print("no combination could be evaluated within the budget; nothing written to selected config")
                return 2
            candidate_assignment = best.assignment
            print(f"WARNING: no combination met quality {args.min_quality}; writing selected_best_effort.yaml only")

        assert candidate_assignment is not None
        final = next(
            (t for t in reversed(trials) if t.assignment == candidate_assignment and t.summary is not None),
            None,
        )
        selected = {
            "steps": candidate_assignment,
            "fallbacks": search.fallbacks(candidate_assignment),
            "optimized": {
                "date": date.today().isoformat(),
                "min_quality": args.min_quality,
                "meets_quality_bar": meets_bar,
                "pass": meets_bar,
                "exploratory": exploratory,
                "quality": final.summary.quality if final else None,
                "hallucination_rate": final.summary.hallucination_rate if final else None,
                "cost_per_answer_usd": final.summary.cost_per_answer_usd if final else None,
                "search_spend_usd": round(search.state.ledger.spent_usd, 6),
                "cache_hits": stack.gateway.hits,
                "cache_saved_usd": round(stack.gateway.saved_usd, 6),
                "metric_version": METRIC_VERSION,
                "models_hash": models_config_hash(stack.models),
                "prompt_hash": prompt_version_hash(),
                "index_hash": stack.planner.retriever.index_hash,
                "dataset_hash": metadata["dataset_hash"],
                "git_commit": metadata["git_commit"],
            },
        }
        out_path = args.selected_out if meets_bar else args.selected_out.with_name("selected_best_effort.yaml")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        print(f"\n{'selected' if meets_bar else 'best_effort'}: {combo_label(candidate_assignment)}")
        print(
            f"wrote {out_path} and {args.report} (.json/.md); search spent ${search.state.ledger.spent_usd:.4f} "
            f"(cache saved ${stack.gateway.saved_usd:.4f}); trials: {len(trials)}"
        )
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
