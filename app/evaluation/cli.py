from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from app.bootstrap import build_offline_stack
from app.config import (
    EVAL_MAX_BUDGET_USD,
    GLOBAL_HARD_CAP_USD,
    PIPELINE_STEPS,
    ModelsFile,
    SelectedFile,
    get_settings,
    load_selected,
    models_config_hash,
)
from app.evaluation.judge import METRIC_VERSION, judge_prompt_version
from app.evaluation.runner import EvalSummary, run_eval
from app.evaluation.scenarios import load_scenarios
from app.llm.budget import BudgetLedger
from app.pipeline.steps import prompt_version_hash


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
    p.add_argument("--no-cache", action="store_true", help="disable persistent evaluation LLM cache")
    p.add_argument("--no-judge", action="store_true", help="use deterministic heuristic scorer instead of LLM judge")
    p.add_argument(
        "--frozen-selection",
        action="store_true",
        help="fail fast if selected.yaml is missing, uses unavailable models, or has stale prompt/models hashes",
    )
    args = p.parse_args(argv)
    if args.budget_usd <= 0 or args.budget_usd > GLOBAL_HARD_CAP_USD:
        p.error(f"--budget-usd must be > 0 and <= {GLOBAL_HARD_CAP_USD:.2f}")
    return args


def dataset_hash(path: Path) -> str:
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def load_frozen_selected(
    path: Path,
    models: ModelsFile,
    *,
    index_hash: str | None = None,
) -> SelectedFile:
    """Strictly validate a frozen selected.yaml assignment without silent fallback substitution."""
    if not path.exists():
        raise SystemExit(f"frozen selection failed: {path} does not exist")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), dict):
        raise SystemExit(f"frozen selection failed: {path} has no valid steps mapping")
    enabled = {m.id: m for m in models.enabled_models()}
    sel = SelectedFile.model_validate(raw)
    for step in PIPELINE_STEPS:
        chosen = sel.steps.get(step)
        if not chosen or chosen not in enabled:
            raise SystemExit(f"frozen selection failed: step '{step}' references unavailable/disabled model '{chosen}'")
        if not enabled[chosen].supports_role(step):
            raise SystemExit(f"frozen selection failed: model '{chosen}' does not support role '{step}'")
    meta = raw.get("optimized") if isinstance(raw.get("optimized"), dict) else {}
    cur_models_hash = models_config_hash(models)
    cur_prompt_hash = prompt_version_hash()
    if meta.get("models_hash") and meta["models_hash"] != cur_models_hash:
        raise SystemExit(
            f"frozen selection failed: stale models_hash ({meta['models_hash']} != {cur_models_hash})"
        )
    if meta.get("prompt_hash") and meta["prompt_hash"] != cur_prompt_hash:
        raise SystemExit(
            f"frozen selection failed: stale prompt_hash ({meta['prompt_hash']} != {cur_prompt_hash})"
        )
    if index_hash and meta.get("index_hash") and meta["index_hash"] != index_hash:
        raise SystemExit(
            f"frozen selection failed: stale index_hash ({meta['index_hash']} != {index_hash})"
        )
    return sel


def _sample_examples_markdown(summary: EvalSummary) -> list[str]:
    with_resp = [r for r in summary.results if isinstance(r.response, dict)]
    if not with_resp:
        return []
    samples: list[tuple[str, Any]] = []
    passing = [r for r in with_resp if r.ok and r.quality >= 0.8 and r.unsupported_claims == 0]
    if passing:
        samples.append(("Verified passing example", max(passing, key=lambda r: r.quality)))
    incomplete = [r for r in with_resp if (not r.ok) or r.key_point_coverage < 1.0 or r.unsupported_claims > 0]
    if incomplete:
        chosen = incomplete[0]
        if all(existing.id != chosen.id for _, existing in samples):
            samples.append(("Partial / flagged example", chosen))
    if not samples:
        return []
    lines = ["", "## Sample outputs", ""]
    for label, row in samples:
        resp = row.response or {}
        plan_steps = resp.get("plan", [])
        not_allowed = resp.get("not_allowed", [])
        open_q = resp.get("open_questions", [])
        first_step = plan_steps[0].get("step", "") if plan_steps else "(none)"
        lines.extend(
            [
                f"### {label}: `{row.id}` ({row.category}, quality={row.quality:.2f})",
                f"- First step: {first_step[:180]}",
                f"- Counts: plan={len(plan_steps)}, not_allowed={len(not_allowed)}, open_questions={len(open_q)}, dropped={row.dropped_by_pipeline}",
                "",
            ]
        )
    return lines


def markdown(summary: EvalSummary, assignment: dict[str, str], metadata: dict[str, Any] | None = None) -> str:
    gate_str = "PASS" if summary.gate_passed else "FAIL"
    lines = [
        "# Evaluation report", "",
        "Models: " + ", ".join(f"{k}={v}" for k, v in assignment.items()),
    ]
    if metadata:
        lines.extend(
            [
                f"Dataset: `{metadata.get('eval_path')}` (hash `{metadata.get('dataset_hash')}`) | "
                f"Metric `{metadata.get('metric_version', METRIC_VERSION)}` | Scorer `{metadata.get('scorer', summary.scorer)}` | "
                f"Gate `{gate_str}`",
                f"Provenance: commit `{metadata.get('git_commit')}`, prompts `{metadata.get('prompt_hash')}`, "
                f"models `{metadata.get('models_hash')}`, as_of `{metadata.get('as_of_date')}`, "
                f"cache hits={metadata.get('cache_hits', 0)} (saved ${metadata.get('cache_saved_usd', 0.0):.4f})",
            ]
        )
    if summary.gate_reasons:
        lines.append("Gate notes: " + "; ".join(summary.gate_reasons))
    lines.extend(
        [
            "",
            "| metric | value |", "|---|---|",
            f"| scenarios | {summary.n} (failed {summary.failed}) |",
            f"| scorer | {summary.scorer} (metric {summary.metric_version}) |",
            f"| quality (composite) | {summary.quality:.3f} |",
            f"| accuracy (key-point coverage) | {summary.accuracy:.3f} |",
            f"| hallucination rate | {summary.hallucination_rate:.3f} |",
            f"| citation recall | {summary.citation_recall:.3f} |",
            f"| citation precision | {summary.citation_precision:.3f} |",
            f"| cost per answer | ${summary.cost_per_answer_usd:.5f} |",
            f"| latency p50 / p95 | {summary.p50_latency_ms} / {summary.p95_latency_ms} ms |",
            f"| judge cost (not in cost per answer) | ${summary.judge_cost_usd:.4f} |",
        ]
    )
    if summary.by_category:
        lines.extend(
            [
                "",
                "## Breakdown by category",
                "",
                "| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for cat, row in summary.by_category.items():
            lines.append(
                f"| {cat} | {row['n']} | {row['failed']} | {row['quality']:.3f} | {row['accuracy']:.3f} | "
                f"{row['hallucination_rate']:.3f} | {row['citation_recall']:.3f} | {row['citation_precision']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Breakdown by scenario",
            "",
            "| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in summary.results:
        lines.append(
            f"| {r.id} | {r.category} | {r.quality:.2f} | {r.key_point_coverage:.2f} | {r.expectation_score:.2f} | "
            f"{r.citation_recall:.2f} | {r.citation_precision:.2f} | {r.unsupported_claims}/{r.claims} | ${r.cost_usd:.4f} | {r.error} |"
        )
    lines.extend(_sample_examples_markdown(summary))
    return "\n".join(lines).rstrip() + "\n"


async def run(args: argparse.Namespace, transport=None) -> int:
    settings = get_settings()
    stack = build_offline_stack(
        settings,
        args.models,
        transport=transport,
        cache_enabled=not args.no_cache,
    )
    if args.no_judge:
        stack.judge.use_llm = False
    selected = (
        load_frozen_selected(args.selected, stack.models, index_hash=stack.planner.retriever.index_hash)
        if args.frozen_selection
        else load_selected(args.selected, stack.models)
    )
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

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(),
        "eval_path": str(args.eval),
        "dataset_hash": dataset_hash(args.eval),
        "metric_version": summary.metric_version,
        "scorer": summary.scorer,
        "prompt_hash": prompt_version_hash(),
        "judge_prompt_hash": judge_prompt_version(),
        "models_hash": models_config_hash(stack.models),
        "index_hash": stack.planner.retriever.index_hash,
        "as_of_date": settings.as_of_date or "latest",
        "cache_enabled": not args.no_cache,
        "cache_hits": stack.gateway.hits,
        "cache_misses": stack.gateway.misses,
        "cache_saved_usd": round(stack.gateway.saved_usd, 6),
        "frozen_selection": args.frozen_selection,
        "judge_model": None if args.no_judge else (stack.judge.chain[0] if stack.judge.chain else None),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "summary": summary.row(),
                "assignment": selected.steps,
                "results": [asdict(r) for r in summary.results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_md = markdown(summary, selected.steps, metadata)
    args.out.with_suffix(".md").write_text(report_md, encoding="utf-8")
    print(report_md)
    return 0


def main(argv: list[str] | None = None) -> None:
    sys.exit(asyncio.run(run(parse_args(argv))))


if __name__ == "__main__":
    main()
