from __future__ import annotations

import asyncio
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

from app.config import SelectedFile
from app.errors import BudgetExceededError, PlannerError
from app.evaluation.judge import METRIC_VERSION, Judge, JudgeVerdict, answer_claims
from app.evaluation.scenarios import Scenario
from app.llm.budget import BudgetLedger, RequestBudget
from app.pipeline.planner import Planner, PlanTrace
from app.retrieval.index import Retriever
from app.schemas import PlanResponse

WEIGHTS = {"key_points": 0.5, "expectations": 0.2, "citations": 0.15, "faithfulness": 0.15}
PASS_GATE_QUALITY = 0.80
MAX_GATE_FAILED_SHARE = 0.10


class TrackedBudget(RequestBudget):
    def __init__(self, cap_usd: float, ledger: BudgetLedger):
        super().__init__(cap_usd, ledger)
        self.cached_cost_usd = 0.0
        self.cached_latency_ms = 0


@dataclass
class ScenarioResult:
    id: str
    category: str
    ok: bool
    error: str = ""
    key_point_coverage: float = 0.0
    expectation_score: float = 0.0
    citation_recall: float = 0.0
    citation_precision: float = 0.0
    amended_ok: bool | None = None
    claims: int = 0
    unsupported_claims: int = 0
    quality: float = 0.0
    cost_usd: float = 0.0
    latency_ms: int = 0
    dropped_by_pipeline: int = 0
    scorer: str = "llm_judge"
    semantic_verification_status: str = "verified"
    response: dict[str, Any] | None = None
    unsupported: list[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    n: int
    failed: int
    quality: float
    accuracy: float
    hallucination_rate: float
    citation_recall: float
    cost_per_answer_usd: float
    p50_latency_ms: int
    p95_latency_ms: int
    judge_cost_usd: float
    results: list[ScenarioResult]
    citation_precision: float = 0.0
    metric_version: str = METRIC_VERSION
    scorer: str = "llm_judge"
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    gate_passed: bool = False
    gate_reasons: list[str] = field(default_factory=list)

    def row(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("results")
        return data


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def cited_pages(response: PlanResponse) -> set[tuple[str, int]]:
    pages = set()
    for item in [*response.plan, *response.not_allowed]:
        for c in item.citations:
            pages.add((c.document, c.page))
    return pages


def citation_recall(scenario: Scenario, response: PlanResponse) -> float:
    if not response.plan and not response.not_allowed and not response.open_questions:
        return 0.0
    if not scenario.expected_citations:
        return 1.0
    pages = cited_pages(response)
    hits = sum(
        any(doc == e.document and abs(page - e.page) <= 1 for doc, page in pages) for e in scenario.expected_citations
    )
    return hits / len(scenario.expected_citations)


def citation_precision(response: PlanResponse, retriever: Retriever) -> float:
    all_cites = [c for item in (*response.plan, *response.not_allowed) for c in item.citations]
    if not all_cites:
        return 0.0
    valid = sum(1 for c in all_cites if retriever.quote_on_page(c.document, c.page, c.quote))
    return valid / len(all_cites)


def amended_ok(scenario: Scenario, response: PlanResponse, retriever: Retriever) -> bool | None:
    if not scenario.must_not_cite_as_current:
        return None
    cited_docs = {doc for doc, _ in cited_pages(response)}
    for old in scenario.must_not_cite_as_current:
        if old not in cited_docs:
            continue
        meta = retriever.registry.get(old)
        newer = set(meta.newer_versions()) if meta else set()
        if not (newer & cited_docs):
            return False
    return True


def score(scenario: Scenario, response: PlanResponse, verdict: JudgeVerdict, retriever: Retriever) -> ScenarioResult:
    empty_answer = not response.plan and not response.not_allowed and not response.open_questions
    amended = amended_ok(scenario, response, retriever)
    claims = answer_claims(response)

    if empty_answer:
        return ScenarioResult(
            id=scenario.id,
            category=scenario.category,
            ok=True,
            key_point_coverage=0.0,
            expectation_score=0.0,
            citation_recall=0.0,
            citation_precision=0.0,
            amended_ok=amended,
            claims=0,
            unsupported_claims=0,
            quality=0.0,
            scorer=verdict.scorer,
            unsupported=[],
        )

    coverage = sum(verdict.key_points) / len(verdict.key_points) if verdict.key_points else 1.0
    expectation_parts: list[float] = []
    if verdict.not_allowed:
        expectation_parts.append(sum(verdict.not_allowed) / len(verdict.not_allowed))
    if verdict.open_questions:
        expectation_parts.append(sum(verdict.open_questions) / len(verdict.open_questions))
    if amended is not None:
        expectation_parts.append(1.0 if amended else 0.0)
    expectations = (
        sum(expectation_parts) / len(expectation_parts)
        if expectation_parts
        else (1.0 if claims else 0.0)
    )

    unsupported = []
    for cid, text, cites in claims:
        quotes_ok = bool(cites) and all(retriever.quote_on_page(c.document, c.page, c.quote) for c in cites)
        if not quotes_ok or not verdict.claims.get(cid, False):
            unsupported.append(text)
    faithfulness = 1 - len(unsupported) / len(claims) if claims else 0.0
    recall = citation_recall(scenario, response)
    precision = citation_precision(response, retriever)
    quality = (
        WEIGHTS["key_points"] * coverage
        + WEIGHTS["expectations"] * expectations
        + WEIGHTS["citations"] * recall
        + WEIGHTS["faithfulness"] * faithfulness
    )
    return ScenarioResult(
        id=scenario.id,
        category=scenario.category,
        ok=True,
        key_point_coverage=coverage,
        expectation_score=expectations,
        citation_recall=recall,
        citation_precision=precision,
        amended_ok=amended,
        claims=len(claims),
        unsupported_claims=len(unsupported),
        quality=round(quality, 4),
        scorer=verdict.scorer,
        unsupported=unsupported,
    )


async def run_one(
    planner: Planner, judge: Judge, scenario: Scenario, assignment: SelectedFile,
    ledger: BudgetLedger, cap_usd: float, keep_response: bool,
) -> tuple[ScenarioResult, float]:
    budget = TrackedBudget(cap_usd, ledger)
    trace = PlanTrace()
    try:
        response = await planner.plan(scenario.scenario, assignment, budget, trace)
    except BudgetExceededError as exc:
        if exc.scope == "total":
            raise
        return ScenarioResult(id=scenario.id, category=scenario.category, ok=False, error=f"budget_exceeded: {exc.message}"), 0.0
    except PlannerError as exc:
        return ScenarioResult(id=scenario.id, category=scenario.category, ok=False, error=f"{exc.error_type}: {exc.message}"), 0.0

    judge_budget = RequestBudget(cap_usd, ledger)
    try:
        verdict = await judge.grade(scenario, response, judge_budget)
    except BudgetExceededError as exc:
        if exc.scope == "total":
            raise
        return ScenarioResult(id=scenario.id, category=scenario.category, ok=False, error=f"judge: {exc.message}"), judge_budget.spent_usd
    except PlannerError as exc:
        return ScenarioResult(id=scenario.id, category=scenario.category, ok=False, error=f"judge: {exc.message}"), judge_budget.spent_usd

    result = score(scenario, response, verdict, judge.retriever)
    result.cost_usd = response.usage.cost_usd + budget.cached_cost_usd
    result.latency_ms = response.usage.latency_ms + budget.cached_latency_ms
    result.dropped_by_pipeline = len(trace.dropped_claims)
    result.semantic_verification_status = trace.semantic_verification_status
    if keep_response:
        result.response = response.model_dump()
    return result, judge_budget.spent_usd


async def run_eval(
    planner: Planner,
    judge: Judge,
    scenarios: list[Scenario],
    assignment: SelectedFile,
    ledger: BudgetLedger,
    cap_usd: float,
    concurrency: int = 4,
    keep_responses: bool = False,
) -> EvalSummary:
    semaphore = asyncio.Semaphore(concurrency)

    async def guarded(s: Scenario):
        async with semaphore:
            return await run_one(planner, judge, s, assignment, ledger, cap_usd, keep_responses)

    outcomes = await asyncio.gather(*(guarded(s) for s in scenarios))
    results = [r for r, _ in outcomes]
    judge_cost = sum(c for _, c in outcomes)
    ok = [r for r in results if r.ok]
    claims = sum(r.claims for r in ok)
    quality = round(sum(r.quality for r in results) / len(results), 4) if results else 0.0
    accuracy = round(sum(r.key_point_coverage for r in results) / len(results), 4) if results else 0.0
    hallucination_rate = round(sum(r.unsupported_claims for r in ok) / claims, 4) if claims else 0.0
    recall_mean = round(statistics.fmean(r.citation_recall for r in ok), 4) if ok else 0.0
    precision_mean = round(statistics.fmean(r.citation_precision for r in ok), 4) if ok else 0.0

    scorers = {r.scorer for r in ok}
    if not scorers:
        scorer_label = "llm_judge" if getattr(judge, "use_llm", True) else "deterministic_fallback"
    elif len(scorers) == 1:
        scorer_label = next(iter(scorers))
    else:
        scorer_label = "mixed"

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in results}):
        cat_rows = [r for r in results if r.category == cat]
        cat_ok = [r for r in cat_rows if r.ok]
        cat_claims = sum(r.claims for r in cat_ok)
        by_category[cat] = {
            "n": len(cat_rows),
            "failed": len(cat_rows) - len(cat_ok),
            "quality": round(sum(r.quality for r in cat_rows) / len(cat_rows), 4) if cat_rows else 0.0,
            "accuracy": round(sum(r.key_point_coverage for r in cat_rows) / len(cat_rows), 4) if cat_rows else 0.0,
            "hallucination_rate": round(sum(r.unsupported_claims for r in cat_ok) / cat_claims, 4) if cat_claims else 0.0,
            "citation_recall": round(statistics.fmean(r.citation_recall for r in cat_ok), 4) if cat_ok else 0.0,
            "citation_precision": round(statistics.fmean(r.citation_precision for r in cat_ok), 4) if cat_ok else 0.0,
        }

    failed = len(results) - len(ok)
    gate_reasons: list[str] = []
    if not results:
        gate_reasons.append("no scenarios evaluated")
    if results and quality < PASS_GATE_QUALITY:
        gate_reasons.append(f"quality {quality:.4f} < {PASS_GATE_QUALITY:.2f}")
    if results and (failed / len(results)) > MAX_GATE_FAILED_SHARE:
        gate_reasons.append(f"failed {failed}/{len(results)} exceeds {MAX_GATE_FAILED_SHARE:.0%}")
    if scorer_label != "llm_judge":
        gate_reasons.append(f"scorer '{scorer_label}' is advisory only; LLM judge required for gate")

    return EvalSummary(
        n=len(results),
        failed=failed,
        quality=quality,
        accuracy=accuracy,
        hallucination_rate=hallucination_rate,
        citation_recall=recall_mean,
        citation_precision=precision_mean,
        cost_per_answer_usd=round(statistics.fmean(r.cost_usd for r in ok), 6) if ok else 0.0,
        p50_latency_ms=percentile([r.latency_ms for r in ok], 0.5),
        p95_latency_ms=percentile([r.latency_ms for r in ok], 0.95),
        judge_cost_usd=round(judge_cost, 6),
        results=results,
        metric_version=METRIC_VERSION,
        scorer=scorer_label,
        by_category=by_category,
        gate_passed=(len(gate_reasons) == 0),
        gate_reasons=gate_reasons,
    )
