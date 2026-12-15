from __future__ import annotations

import csv
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import PIPELINE_STEPS, ModelConfig, ModelsFile, SelectedFile
from app.errors import BudgetExceededError
from app.evaluation.judge import Judge
from app.evaluation.runner import EvalSummary, run_eval
from app.evaluation.scenarios import Scenario, screening_subset
from app.llm.budget import BudgetLedger
from app.pipeline.planner import Planner

CSV_FIELDS = [
    "combo", *[f"model_{s}" for s in PIPELINE_STEPS], "phase", "n_scenarios", "quality", "accuracy",
    "hallucination_rate", "citation_recall", "cost_per_answer_usd", "p50_latency_ms", "p95_latency_ms",
    "failed", "passed", "search_spend_usd", "note",
]
MAX_FAILED_SHARE = 0.1
MAX_ANCHOR_FAILED_SHARE = 0.5
DEFAULT_STEP_TOKENS = {
    "decompose": (400, 300),
    "draft": (6000, 1500),
    "verify": (2500, 400),
    "judge": (4000, 500),
}


def blended_price(model: ModelConfig) -> float:
    return model.cost_usd(3_000, 1_000)


@dataclass
class Trial:
    assignment: dict[str, str]
    phase: str
    summary: EvalSummary | None
    passed: bool
    note: str = ""
    spend_after_usd: float = 0.0


@dataclass
class SearchState:
    min_quality: float
    ledger: BudgetLedger
    trials: list[Trial] = field(default_factory=list)
    step_tokens: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_STEP_TOKENS))
    stopped: str = ""


def failure_share(summary: EvalSummary) -> float:
    return summary.failed / summary.n if summary.n else 1.0


def best_effort(trials: list[Trial]) -> Trial | None:
    evaluated = [t for t in trials if t.summary is not None]
    if not evaluated:
        return None
    return max(
        evaluated,
        key=lambda t: (
            failure_share(t.summary) <= MAX_FAILED_SHARE,
            t.summary.quality,
            -t.summary.cost_per_answer_usd,
        ),
    )


def combo_label(assignment: dict[str, str]) -> str:
    return " | ".join(f"{s}={assignment[s]}" for s in PIPELINE_STEPS)


class ModelSearch:
    def __init__(
        self,
        planner: Planner,
        judge: Judge,
        models: ModelsFile,
        available: list[ModelConfig],
        scenarios: list[Scenario],
        min_quality: float,
        budget_usd: float,
        per_answer_cap_usd: float,
        screen_size: int = 8,
        concurrency: int = 4,
        log=print,
        ledger: BudgetLedger | None = None,
    ):
        self.planner = planner
        self.judge = judge
        self.models = models.by_id()
        self.available = sorted(available, key=blended_price)
        self.scenarios = scenarios
        self.screen = screening_subset(scenarios, screen_size)
        self.cap = per_answer_cap_usd
        self.concurrency = concurrency
        self.log = log
        self.state = SearchState(
            min_quality=min_quality,
            ledger=ledger if ledger is not None else BudgetLedger(budget_usd, stage="optimize"),
        )

    def predicted_cost_per_answer(self, assignment: dict[str, str]) -> float:
        total = 0.0
        for step in PIPELINE_STEPS:
            tin, tout = self.state.step_tokens[step]
            total += self.models[assignment[step]].cost_usd(int(tin), int(tout))
        judge_in, judge_out = self.state.step_tokens["judge"]
        judge_model = self.models[self.judge.chain[0]]
        return total + judge_model.cost_usd(int(judge_in), int(judge_out))

    def remaining(self) -> float:
        ledger = self.state.ledger
        global_rem = ledger.total_budget_usd - ledger.spent_usd - ledger.reserved_usd
        if ledger.stage_budget_usd is not None:
            s_spent_n, s_res_n = ledger.stage_usage_nanos("optimize")
            stage_rem = ledger.stage_budget_usd - (s_spent_n + s_res_n) / 1_000_000_000
            return max(0.0, min(global_rem, stage_rem))
        return max(0.0, global_rem)

    def find(self, assignment: dict[str, str], phase: str) -> Trial | None:
        for t in self.state.trials:
            if t.assignment == assignment and t.phase == phase and t.summary is not None:
                return t
        return None

    async def evaluate(self, assignment: dict[str, str], phase: str) -> Trial:
        existing = self.find(assignment, phase)
        if existing:
            return existing
        subset = self.screen if phase == "screen" else self.scenarios
        estimate = self.predicted_cost_per_answer(assignment) * len(subset)
        if estimate > self.remaining():
            trial = Trial(assignment, phase, None, False, f"skipped: predicted ${estimate:.4f} > remaining ${self.remaining():.4f}")
            self.state.trials.append(trial)
            self.log(f"  skip {combo_label(assignment)} ({trial.note})")
            return trial
        started = time.perf_counter()
        selected = SelectedFile(steps=dict(assignment), fallbacks={s: [] for s in PIPELINE_STEPS})
        try:
            summary = await run_eval(
                self.planner, self.judge, subset, selected, self.state.ledger, self.cap, self.concurrency
            )
        except BudgetExceededError as exc:
            self.state.stopped = f"search budget exhausted: {exc.message}"
            trial = Trial(assignment, phase, None, False, "stopped: search budget exhausted")
            self.state.trials.append(trial)
            self.log(f"  stop {combo_label(assignment)}: budget exhausted")
            return trial
        passed = summary.quality >= self.state.min_quality and failure_share(summary) <= MAX_FAILED_SHARE
        note = f"{time.perf_counter() - started:.0f}s"
        errors = Counter(" ".join(r.error.split())[:160] for r in summary.results if r.error)
        if errors:
            note += f"; {summary.failed} failed, top error: {errors.most_common(1)[0][0]}"
        trial = Trial(assignment, phase, summary, passed, note)
        trial.spend_after_usd = self.state.ledger.spent_usd
        self.state.trials.append(trial)
        self.learn_token_profile()
        self.log(
            f"  {phase:6} {combo_label(assignment)} quality={summary.quality:.3f} "
            f"halluc={summary.hallucination_rate:.3f} cost/answer=${summary.cost_per_answer_usd:.5f} "
            f"{'PASS' if passed else 'fail'} spent=${self.state.ledger.spent_usd:.4f}"
        )
        return trial

    def learn_token_profile(self) -> None:
        usage = getattr(self.planner.gateway, "step_tokens", {})
        for step, samples in usage.items():
            if samples:
                self.state.step_tokens[step] = (
                    sum(i for i, _ in samples) / len(samples),
                    sum(o for _, o in samples) / len(samples),
                )

    async def run(self) -> tuple[dict[str, str] | None, list[Trial]]:
        anchor_trial: Trial | None = None
        for model in reversed(self.available):
            anchor = {s: model.id for s in PIPELINE_STEPS}
            self.log(f"anchor: all steps on {model.id}; screening on {len(self.screen)} scenarios")
            anchor_trial = await self.evaluate(anchor, "screen")
            if self.state.stopped or (anchor_trial.summary and failure_share(anchor_trial.summary) <= MAX_ANCHOR_FAILED_SHARE):
                break
            self.log(f"  anchor {model.id} mostly failed; trying the next strongest model")
        if anchor_trial is None or anchor_trial.summary is None:
            return None, self.state.trials
        strongest = anchor_trial.assignment["draft"]
        current = dict(anchor_trial.assignment)

        step_order = sorted(
            PIPELINE_STEPS,
            key=lambda s: self.models[strongest].cost_usd(*map(int, self.state.step_tokens[s])),
            reverse=True,
        )
        for step in step_order:
            if self.state.stopped:
                break
            current_price = blended_price(self.models[current[step]])
            for candidate in self.available:
                if blended_price(candidate) >= current_price:
                    break
                trial_assignment = {**current, step: candidate.id}
                trial = await self.evaluate(trial_assignment, "screen")
                if self.state.stopped:
                    break
                if trial.passed:
                    current = trial_assignment
                    break

        screened = [t for t in self.state.trials if t.phase == "screen" and t.passed]
        if anchor_trial.passed and anchor_trial not in screened:
            screened.append(anchor_trial)
        finalists = sorted(screened, key=lambda t: self.predicted_cost_per_answer(t.assignment))
        if not finalists and anchor_trial.summary is not None:
            finalists = [anchor_trial]
        for finalist in finalists:
            if self.state.stopped:
                break
            full = await self.evaluate(finalist.assignment, "full")
            if full.passed:
                return full.assignment, self.state.trials
        return None, self.state.trials

    def fallbacks(self, chosen: dict[str, str]) -> dict[str, list[str]]:
        result = {}
        for step in PIPELINE_STEPS:
            passing = [
                t.assignment[step] for t in self.state.trials
                if t.passed and t.assignment[step] != chosen[step]
            ]
            ordered = list(dict.fromkeys(passing))
            stronger = [m.id for m in reversed(self.available) if m.id != chosen[step] and m.id not in ordered]
            result[step] = ordered + stronger
        return result


def write_csv(path: Path, trials: list[Trial], ledger: BudgetLedger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for t in trials:
            s = t.summary
            row: dict[str, Any] = {
                "combo": combo_label(t.assignment),
                **{f"model_{step}": t.assignment[step] for step in PIPELINE_STEPS},
                "phase": t.phase,
                "passed": t.passed,
                "note": t.note,
                "search_spend_usd": round(t.spend_after_usd, 6),
            }
            if s is not None:
                row.update(
                    n_scenarios=s.n, quality=s.quality, accuracy=s.accuracy,
                    hallucination_rate=s.hallucination_rate, citation_recall=s.citation_recall,
                    cost_per_answer_usd=s.cost_per_answer_usd, p50_latency_ms=s.p50_latency_ms,
                    p95_latency_ms=s.p95_latency_ms, failed=s.failed,
                )
            writer.writerow(row)

