from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.config import PIPELINE_STEPS, ModelConfig, ModelsFile, SelectedFile
from app.errors import BudgetExceededError, PlannerError
from app.evaluation.judge import Judge
from app.evaluation.runner import EvalSummary, run_eval
from app.evaluation.scenarios import Scenario, screening_subset
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.types import Message
from app.pipeline.planner import Planner
from app.pipeline.steps import parse_json_object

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
PROVIDER_ERROR_MARKERS = ("rate_limited", "timeout", "all_models_failed", "connection", "429", "502", "503", "504")


def blended_price(model: ModelConfig) -> float:
    return model.cost_usd(3_000, 1_000)


async def probe_models_health(
    gateway,
    models: list[ModelConfig],
    ledger: BudgetLedger,
    per_call_cap_usd: float = 0.02,
    log=print,
) -> tuple[list[ModelConfig], list[dict[str, Any]]]:
    """Run a tiny JSON probe against each model to exclude invalid/unreachable configs before screening."""
    healthy_models: list[ModelConfig] = []
    report: list[dict[str, Any]] = []
    probe_messages = [Message("user", 'Reply with JSON only: {"ok": true}')]
    for model in models:
        budget = RequestBudget(per_call_cap_usd, ledger)
        started = time.perf_counter()
        try:
            res = await gateway.complete(
                step="health",
                chain=[model.id],
                messages=probe_messages,
                budget=budget,
                max_output_tokens=128,
                json_mode=model.supports_json_mode,
                temperature=0.0,
            )
            try:
                parse_json_object(res.text)
                json_ok = True
            except PlannerError:
                json_ok = False
            latency_ms = int((time.perf_counter() - started) * 1000)
            healthy = json_ok
            err = "" if json_ok else f"unparseable JSON health response: {res.text[:80]}"
        except BudgetExceededError:
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            healthy = False
            err = str(exc)[:180]
        record = {
            "id": model.id,
            "model": model.model,
            "healthy": healthy,
            "latency_ms": latency_ms,
            "error": err,
        }
        report.append(record)
        if healthy:
            healthy_models.append(model)
            log(f"  health OK   {model.id:22s} ({model.model}) {latency_ms}ms")
        else:
            log(f"  health FAIL {model.id:22s} ({model.model}): {err}")
    return healthy_models, report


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
        beam_width: int = 2,
    ):
        self.planner = planner
        self.judge = judge
        self.models = models.by_id()
        self.available = sorted(available, key=blended_price)
        self.scenarios = scenarios
        self.screen = screening_subset(scenarios, screen_size)
        self.cap = per_answer_cap_usd
        self.concurrency = concurrency
        self.beam_width = max(1, beam_width)
        self.log = log
        self.state = SearchState(
            min_quality=min_quality,
            ledger=ledger if ledger is not None else BudgetLedger(budget_usd, stage="optimize"),
        )

    def _eligible(self, step: str) -> list[ModelConfig]:
        role_ok = [m for m in self.available if m.supports_role(step)]
        return role_ok or list(self.available)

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
        unavailable_verifies = sum(
            1 for r in summary.results if r.ok and getattr(r, "semantic_verification_status", "verified") == "unavailable"
        )
        verifier_degraded = bool(summary.results) and (unavailable_verifies / len(summary.results)) > 0.20
        passed = (
            summary.quality >= self.state.min_quality
            and failure_share(summary) <= MAX_FAILED_SHARE
            and not verifier_degraded
        )
        note = f"{time.perf_counter() - started:.0f}s"
        if verifier_degraded:
            note += f"; verifier_unavailable ({unavailable_verifies}/{len(summary.results)})"
        errors = Counter(" ".join(r.error.split())[:160] for r in summary.results if r.error)
        if errors:
            top_err = errors.most_common(1)[0][0]
            if any(marker in top_err.lower() for marker in PROVIDER_ERROR_MARKERS):
                note += f"; provider_error; {summary.failed} failed, top error: {top_err}"
            else:
                note += f"; {summary.failed} failed, top error: {top_err}"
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
        draft_pool = self._eligible("draft")
        anchor_trial: Trial | None = None
        for model in reversed(draft_pool):
            anchor = {
                s: (model.id if model.supports_role(s) else self._eligible(s)[-1].id)
                for s in PIPELINE_STEPS
            }
            self.log(f"anchor: draft on {model.id}; screening on {len(self.screen)} scenarios")
            anchor_trial = await self.evaluate(anchor, "screen")
            if self.state.stopped or (anchor_trial.summary and failure_share(anchor_trial.summary) <= MAX_ANCHOR_FAILED_SHARE):
                break
            self.log(f"  anchor {model.id} mostly failed; trying the next strongest model")
        if anchor_trial is None or anchor_trial.summary is None:
            return None, self.state.trials

        strongest = anchor_trial.assignment["draft"]
        anchor_draft_price = blended_price(self.models[strongest])

        # Screen candidate draft models first (highest quality lever), keeping up to beam_width passing beams.
        beams: list[dict[str, str]] = [dict(anchor_trial.assignment)]
        draft_candidates = [
            m for m in draft_pool if blended_price(m) < anchor_draft_price
        ]
        for candidate in draft_candidates:
            if self.state.stopped:
                break
            trial_assignment = {**anchor_trial.assignment, "draft": candidate.id}
            trial = await self.evaluate(trial_assignment, "screen")
            if self.state.stopped:
                break
            if trial.summary is not None and failure_share(trial.summary) <= MAX_FAILED_SHARE:
                beams.append(trial_assignment)

        def _beam_key(assignment: dict[str, str]) -> tuple[bool, float, float]:
            t = self.find(assignment, "screen")
            passed_flag = bool(t and t.passed)
            q = t.summary.quality if (t and t.summary) else 0.0
            return (not passed_flag, -round(q, 3), self.predicted_cost_per_answer(assignment))

        beams = sorted(beams, key=_beam_key)[: self.beam_width]

        other_steps = sorted(
            [s for s in PIPELINE_STEPS if s != "draft"],
            key=lambda s: self.models[strongest].cost_usd(*map(int, self.state.step_tokens[s])),
            reverse=True,
        )
        for beam in beams:
            current = dict(beam)
            for step in other_steps:
                if self.state.stopped:
                    break
                eligible_step = self._eligible(step)
                # Also evaluate strongest role specialist if draft anchor couldn't use it (e.g. TPM-constrained 120B).
                if eligible_step and eligible_step[-1].id != current[step] and blended_price(eligible_step[-1]) > blended_price(self.models[current[step]]):
                    specialist_assignment = {**current, step: eligible_step[-1].id}
                    spec_trial = await self.evaluate(specialist_assignment, "screen")
                    if self.state.stopped:
                        break
                    cur_trial = self.find(current, "screen")
                    cur_q = cur_trial.summary.quality if (cur_trial and cur_trial.summary) else 0.0
                    cur_passed = bool(cur_trial and cur_trial.passed)
                    if spec_trial.summary is not None and failure_share(spec_trial.summary) <= MAX_FAILED_SHARE and (
                        (spec_trial.passed and not cur_passed)
                        or (spec_trial.summary.quality > cur_q + 0.005)
                    ):
                        current = specialist_assignment
                current_price = blended_price(self.models[current[step]])
                for candidate in eligible_step:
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
        finalists = sorted(
            screened,
            key=lambda t: (
                self.predicted_cost_per_answer(t.assignment),
                -(t.summary.quality if t.summary else 0.0),
            ),
        )
        if not finalists:
            ok_screens = [
                t for t in self.state.trials
                if t.phase == "screen" and t.summary is not None and failure_share(t.summary) <= MAX_FAILED_SHARE
            ]
            finalists = sorted(
                ok_screens,
                key=lambda t: (-(t.summary.quality if t.summary else 0.0), self.predicted_cost_per_answer(t.assignment)),
            )[:2]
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
            eligible_ids = {m.id for m in self._eligible(step)}
            passing_scores: dict[str, tuple[float, float]] = {}
            failed_ids: set[str] = set()
            for t in self.state.trials:
                mid = t.assignment[step]
                if mid == chosen[step] or mid not in eligible_ids or t.summary is None:
                    continue
                if t.passed and t.summary.hallucination_rate <= 0.25:
                    prev = passing_scores.get(mid)
                    score_tuple = (t.summary.quality, -failure_share(t.summary))
                    if prev is None or score_tuple > prev:
                        passing_scores[mid] = score_tuple
                elif failure_share(t.summary) > MAX_FAILED_SHARE:
                    failed_ids.add(mid)
            ordered_passing = sorted(
                passing_scores.keys(),
                key=lambda mid: (-passing_scores[mid][0], -passing_scores[mid][1], blended_price(self.models[mid])),
            )
            unmeasured_stronger = [
                m.id
                for m in reversed(self._eligible(step))
                if m.id != chosen[step] and m.id not in ordered_passing and m.id not in failed_ids
            ]
            last_resort_failed = [
                m.id
                for m in reversed(self._eligible(step))
                if m.id != chosen[step] and m.id in failed_ids and m.id not in ordered_passing
            ]
            result[step] = ordered_passing + unmeasured_stronger + last_resort_failed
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


def write_optimize_reports(
    csv_path: Path,
    trials: list[Trial],
    ledger: BudgetLedger,
    *,
    chosen: dict[str, str] | None,
    best_effort_trial: Trial | None,
    min_quality: float,
    metadata: dict[str, Any],
) -> None:
    write_csv(csv_path, trials, ledger)
    trial_rows = []
    for t in trials:
        trial_rows.append(
            {
                "assignment": t.assignment,
                "phase": t.phase,
                "passed": t.passed,
                "note": t.note,
                "spend_after_usd": round(t.spend_after_usd, 6),
                "summary": t.summary.row() if t.summary is not None else None,
            }
        )
    json_payload = {
        "metadata": {**metadata, "min_quality": min_quality, "spent_usd": round(ledger.spent_usd, 6)},
        "chosen": chosen,
        "best_effort": {
            "assignment": best_effort_trial.assignment,
            "quality": best_effort_trial.summary.quality if best_effort_trial and best_effort_trial.summary else None,
            "cost_per_answer_usd": best_effort_trial.summary.cost_per_answer_usd if best_effort_trial and best_effort_trial.summary else None,
        } if best_effort_trial else None,
        "trials": trial_rows,
    }
    csv_path.with_suffix(".json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    status_banner = "PASS" if chosen is not None and not metadata.get("exploratory") else "FAILED / EXPLORATORY"
    lines = [
        "# Optimization report",
        "",
        f"Status: `{status_banner}` | Min quality `{min_quality:.2f}` | Spent `${ledger.spent_usd:.4f}` | Trials `{len(trials)}`",
        f"Dataset: `{metadata.get('eval_path')}` (hash `{metadata.get('dataset_hash')}`) | "
        f"Metric `{metadata.get('metric_version')}` | Cache hits `{metadata.get('cache_hits', 0)}` (saved `${metadata.get('cache_saved_usd', 0.0):.4f}`)",
        "",
    ]
    if chosen is not None:
        lines.append("Selected: " + combo_label(chosen))
    elif best_effort_trial is not None:
        lines.append("Best effort (DID NOT MEET BAR): " + combo_label(best_effort_trial.assignment))
    else:
        lines.append("No combination could be evaluated within budget.")
    lines.extend(
        [
            "",
            "| phase | decompose | draft | verify | n | quality | halluc | cite recall | cost/answer | passed | note |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for t in trials:
        s = t.summary
        if s is None:
            lines.append(
                f"| {t.phase} | {t.assignment['decompose']} | {t.assignment['draft']} | {t.assignment['verify']} | "
                f"0 | - | - | - | - | {t.passed} | {t.note} |"
            )
        else:
            lines.append(
                f"| {t.phase} | {t.assignment['decompose']} | {t.assignment['draft']} | {t.assignment['verify']} | "
                f"{s.n} | {s.quality:.3f} | {s.hallucination_rate:.3f} | {s.citation_recall:.3f} | "
                f"${s.cost_per_answer_usd:.5f} | {t.passed} | {t.note} |"
            )
    csv_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

