from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.config import SelectedFile, Settings
from app.errors import AllModelsFailedError, OutputParseError, ProviderError
from app.llm.budget import RequestBudget
from app.llm.gateway import LLMGateway
from app.llm.types import LLMResult, Message
from app.pipeline import steps
from app.retrieval.index import Chunk, Retriever, tokenize
from app.schemas import Citation, ModelUse, NotAllowed, OpenQuestion, PlanResponse, PlanStep, Usage

MAX_PASSAGE_CHARS = 1800
QUESTION_PASSAGES = 3
MAX_REFINE_PASSAGES = 6
SUFFICIENCY_MAX_EXTRA = 6
SUFFICIENCY_MAX_QUERIES = 3


def prefer(assignment: SelectedFile, step: str, model: str) -> SelectedFile:
    rest = [m for m in assignment.chain(step) if m != model]
    return SelectedFile(steps={**assignment.steps, step: model}, fallbacks={**assignment.fallbacks, step: rest})


def rotate(assignment: SelectedFile, step: str, failed_model: str) -> SelectedFile:
    others = [m for m in assignment.chain(step) if m != failed_model]
    chain = [*others, failed_model]
    return SelectedFile(
        steps={**assignment.steps, step: chain[0]},
        fallbacks={**assignment.fallbacks, step: chain[1:]},
    )


@dataclass
class PlanTrace:
    queries: list[str] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    dropped_citations: list[dict[str, Any]] = field(default_factory=list)
    dropped_claims: list[dict[str, Any]] = field(default_factory=list)
    repaired_pages: int = 0
    repaired_quotes: int = 0
    semantic_verification_status: str = "verified"
    warnings: list[str] = field(default_factory=list)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


class Planner:
    def __init__(self, gateway: LLMGateway, retriever: Retriever, settings: Settings):
        self.gateway = gateway
        self.retriever = retriever
        self.settings = settings

    async def plan(
        self,
        scenario: str,
        assignment: SelectedFile,
        budget: RequestBudget,
        trace: PlanTrace | None = None,
        deadline: float | None = None,
    ) -> PlanResponse:
        trace = trace or PlanTrace()
        started = time.perf_counter()
        models_used: list[ModelUse] = []

        t0 = time.perf_counter()
        decomposition = await self._decompose(scenario, assignment, budget, models_used, trace, deadline=deadline)
        trace.stage_timings_ms["decompose_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        det_queries = steps.deterministic_decompose(scenario).queries
        merged_queries = list(dict.fromkeys([scenario, *decomposition.queries, *det_queries]))
        trace.queries = merged_queries[:14]

        t0 = time.perf_counter()
        passages = self._retrieve(trace.queries, trace=trace)
        passages = self._ensure_evidence_sufficiency(decomposition, passages, det_queries=det_queries)
        trace.stage_timings_ms["retrieve_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        trace.passages = [c.id for c in passages]
        by_id = {c.id: c for c in passages}

        t0 = time.perf_counter()
        draft = await self._draft(scenario, decomposition, passages, assignment, budget, models_used, deadline=deadline)
        t1 = time.perf_counter()
        trace.stage_timings_ms["draft_ms"] = round((t1 - t0) * 1000, 2)
        plan, not_allowed = self._check_citations(draft, by_id, trace)
        trace.stage_timings_ms["quote_check_ms"] = round((time.perf_counter() - t1) * 1000, 2)
        claims_dropped = bool(draft["plan"] or draft["not_allowed"])
        if not plan and not not_allowed and (claims_dropped or not draft["open_questions"]):
            trace.warnings.append(f"draft by {models_used[-1].model} had no grounded claims; retrying with next model")
            retry_assignment = rotate(assignment, "draft", models_used[-1].model)
            t_rd = time.perf_counter()
            draft = await self._draft(scenario, decomposition, passages, retry_assignment, budget, models_used, deadline=deadline)
            t_rq = time.perf_counter()
            trace.stage_timings_ms["draft_ms"] = round(trace.stage_timings_ms["draft_ms"] + (t_rq - t_rd) * 1000, 2)
            plan, not_allowed = self._check_citations(draft, by_id, trace)
            trace.stage_timings_ms["quote_check_ms"] = round(trace.stage_timings_ms["quote_check_ms"] + (time.perf_counter() - t_rq) * 1000, 2)
        if self.settings.refine_open_questions and draft["open_questions"]:
            extra = self._passages_for_questions(draft["open_questions"], by_id)
            if extra:
                passages = [*passages, *extra]
                by_id.update({c.id: c for c in extra})
                trace.passages += [c.id for c in extra]
                draft_model = next(m.model for m in reversed(models_used) if m.step == "draft")
                refine_assignment = prefer(assignment, "draft", draft_model)
                refined = await self._draft(scenario, decomposition, passages, refine_assignment, budget, models_used, deadline=deadline)
                refined_trace = PlanTrace()
                refined_plan, refined_na = self._check_citations(refined, by_id, refined_trace)
                if refined_plan or refined_na:
                    draft, plan, not_allowed = refined, refined_plan, refined_na
                    trace.dropped_citations = refined_trace.dropped_citations
                    trace.dropped_claims = refined_trace.dropped_claims
                    trace.repaired_pages = refined_trace.repaired_pages
                    trace.repaired_quotes = refined_trace.repaired_quotes

        t0 = time.perf_counter()
        plan, not_allowed = await self._verify(
            plan, not_allowed, by_id, assignment, budget, models_used, trace, deadline=deadline
        )
        trace.stage_timings_ms["verify_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        relied_on = sorted({c.document for item in [*plan, *not_allowed] for c in item.citations})
        open_questions = self._open_questions(draft)
        if trace.semantic_verification_status == "unavailable" and (plan or not_allowed):
            open_questions.append(
                OpenQuestion(
                    question="Semantic claim-support verification was unavailable; confirm cited quotes match your facts.",
                    why_unclear="All retained claims passed deterministic document/page/quote verification, "
                    "but the semantic verifier step could not complete.",
                )
            )
        if not plan and not not_allowed and not open_questions:
            open_questions.append(
                OpenQuestion(
                    question="The documents found do not support a confident plan for this scenario.",
                    why_unclear=f"{len(trace.dropped_claims)} drafted claims were removed because their citations "
                    "could not be verified on the cited pages of the provided documents.",
                )
            )
        return PlanResponse(
            plan=plan,
            not_allowed=not_allowed,
            open_questions=open_questions,
            documents_relied_on=relied_on,
            usage=Usage(
                cost_usd=round(budget.spent_usd, 8),
                input_tokens=budget.input_tokens,
                output_tokens=budget.output_tokens,
                latency_ms=int((time.perf_counter() - started) * 1000),
                models=models_used,
            ),
        )

    async def _call(
        self,
        step: str,
        messages: list[Message],
        assignment: SelectedFile,
        budget: RequestBudget,
        max_tokens: int,
        models_used: list[ModelUse],
        deadline: float | None = None,
    ) -> LLMResult:
        result = await self.gateway.complete(
            step=step,
            chain=assignment.chain(step),
            messages=messages,
            budget=budget,
            max_output_tokens=max_tokens,
            json_mode=True,
            deadline=deadline,
        )
        models_used.append(ModelUse(step=step, model=result.model_id))
        return result

    async def _call_parsed(self, step, messages, assignment, budget, max_tokens, models_used, parse, deadline=None):
        result = await self._call(step, messages, assignment, budget, max_tokens, models_used, deadline=deadline)
        try:
            return parse(result.text)
        except OutputParseError:
            retry_assignment = rotate(assignment, step, result.model_id)
            retry = await self._call(step, messages, retry_assignment, budget, max_tokens, models_used, deadline=deadline)
            return parse(retry.text)

    async def _decompose(
        self, scenario: str, assignment: SelectedFile, budget: RequestBudget, models_used: list[ModelUse],
        trace: PlanTrace, deadline: float | None = None,
    ) -> steps.Decomposition:
        try:
            return await self._call_parsed(
                "decompose",
                steps.decompose_messages(scenario),
                assignment,
                budget,
                steps.DECOMPOSE_MAX_TOKENS,
                models_used,
                steps.parse_decomposition,
                deadline=deadline,
            )
        except (AllModelsFailedError, ProviderError, OutputParseError) as exc:
            trace.warnings.append(f"analyzer fallback used: {exc}")
            return steps.deterministic_decompose(scenario)

    def _retrieve(self, queries: list[str], trace: PlanTrace | None = None) -> list[Chunk]:
        if hasattr(self.retriever, "search_with_trace"):
            rtrace = self.retriever.search_with_trace(queries, k=self.settings.retrieval_k)
            found = rtrace.chunks
            if trace is not None:
                trace.stage_timings_ms["bm25_ms"] = rtrace.bm25_ms
                trace.stage_timings_ms["dense_ms"] = rtrace.dense_ms
                trace.stage_timings_ms["rerank_ms"] = rtrace.rerank_ms
        else:
            found = self.retriever.search(queries, k=self.settings.retrieval_k)
        expanded = self.retriever.expand_with_amendments(found)
        known = {c.id for c in expanded}
        # Include page 1 header chunks for active circulars that explicitly supersede earlier docs
        seen_docs = list(dict.fromkeys(c.document for c in expanded))
        extra_headers: list[Chunk] = []
        for doc in seen_docs:
            meta = self.retriever.registry.get(doc)
            if meta is not None and meta.supersedes and self.retriever.effective_status(doc) != "superseded":
                for c in self.retriever.chunks:
                    if c.document == doc and c.page == 1 and c.id not in known:
                        extra_headers.append(c)
                        known.add(c.id)
                        if len(extra_headers) >= 2:
                            break
            if len(extra_headers) >= 2:
                break
        return [*expanded, *extra_headers]

    def _ensure_evidence_sufficiency(
        self,
        decomposition: steps.Decomposition,
        passages: list[Chunk],
        det_queries: list[str] | None = None,
    ) -> list[Chunk]:
        if not passages:
            return passages
        covered_tokens = {tok for c in passages for tok in tokenize(c.text)}
        missing_concepts: list[str] = []
        for q in (det_queries or []):
            qtoks = set(tokenize(q))
            if qtoks and (len(qtoks & covered_tokens) / len(qtoks)) < 0.55 and q not in missing_concepts:
                missing_concepts.append(q)
        for concept in [*decomposition.concerns, *decomposition.activities]:
            ctoks = set(tokenize(concept))
            if not ctoks:
                continue
            overlap = len(ctoks & covered_tokens) / len(ctoks)
            if overlap < 0.4 and concept not in missing_concepts:
                missing_concepts.append(concept)
        if not missing_concepts:
            return passages

        known = {c.id for c in passages}
        extra: list[Chunk] = []
        for concept in missing_concepts[:SUFFICIENCY_MAX_QUERIES]:
            for chunk in self.retriever.search([concept], k=6):
                if chunk.id not in known:
                    known.add(chunk.id)
                    extra.append(chunk)
                    if len(extra) >= SUFFICIENCY_MAX_EXTRA:
                        break
            if len(extra) >= SUFFICIENCY_MAX_EXTRA:
                break
        if not extra:
            return passages
        return [*passages, *self.retriever.expand_with_amendments(extra)]

    def _passages_for_questions(self, questions: list[dict[str, Any]], known: dict[str, Chunk]) -> list[Chunk]:
        found: dict[str, Chunk] = {}
        for item in questions:
            text = str(item.get("question", "")).strip()
            if not text:
                continue
            for chunk in self.retriever.search([text], k=QUESTION_PASSAGES):
                if chunk.id not in known and chunk.id not in found:
                    found[chunk.id] = chunk
        return list(found.values())[:MAX_REFINE_PASSAGES]

    def _evidence_block(self, passages: list[Chunk]) -> str:
        registry = self.retriever.registry
        blocks = []
        for chunk in passages:
            meta = registry.get(chunk.document)
            eff_status = self.retriever.effective_status(chunk.document)
            relation = ""
            if meta is not None:
                parts: list[str] = []
                newer = [n for n in meta.newer_versions() if self.retriever.effective_status(n) != "future"]
                if newer:
                    parts.append(f"amended/replaced by {', '.join(newer)}")
                if meta.supersedes:
                    parts.append(f"supersedes {', '.join(meta.supersedes)}")
                if meta.amends:
                    parts.append(f"amends {', '.join(meta.amends)}")
                if parts:
                    relation = "; " + "; ".join(parts)
            page_note = f"page {chunk.page} (estimated)" if chunk.page_estimated else f"page {chunk.page}"
            loc_note = f" | {chunk.section_locator}" if chunk.section_locator else ""
            header = (
                f"[{chunk.id}] {chunk.document} | {page_note}{loc_note} | "
                f"{chunk.issuer} {chunk.date} | status: {eff_status}{relation}"
            )
            blocks.append(f"{header}\n{chunk.text[:MAX_PASSAGE_CHARS]}")
        return "\n\n".join(blocks)

    async def _draft(
        self, scenario, decomposition, passages, assignment, budget, models_used, deadline=None
    ) -> dict[str, Any]:
        messages = steps.draft_messages(scenario, decomposition, self._evidence_block(passages))
        return await self._call_parsed(
            "draft", messages, assignment, budget, steps.DRAFT_MAX_TOKENS, models_used, steps.parse_draft, deadline=deadline
        )

    def _resolve_citation(self, raw: dict[str, Any], by_id: dict[str, Chunk], trace: PlanTrace) -> Citation | None:
        chunk = by_id.get(str(raw.get("passage_id", "")).strip("[] "))
        quote = str(raw.get("quote", "")).strip().strip('"“”')
        if chunk is None or not quote:
            trace.dropped_citations.append({"reason": "unknown passage or empty quote", **raw})
            return None
        eff_status = self.retriever.effective_status(chunk.document)
        if eff_status in {"superseded", "future"}:
            trace.dropped_citations.append({"reason": f"{chunk.document} is {eff_status}", **raw})
            return None
        exact = self.retriever.extract_exact_quote(chunk.document, chunk.page, quote)
        if exact is not None:
            if exact != quote:
                trace.repaired_quotes += 1
            return Citation(document=chunk.document, page=chunk.page, quote=exact)
        pages = self.retriever.find_quote_pages(chunk.document, quote)
        if pages:
            best_page = min(pages, key=lambda p: abs(p - chunk.page))
            repaired = self.retriever.extract_exact_quote(chunk.document, best_page, quote) or quote
            trace.repaired_pages += 1
            return Citation(document=chunk.document, page=best_page, quote=repaired)
        # Recover exact page-verified clause if the quote bridged a page boundary or included an ellipsis.
        for piece in [p.strip() for p in re.split(r"\.\.\.|…|[.;\n]", quote) if len(p.split()) >= 5]:
            exact = self.retriever.extract_exact_quote(chunk.document, chunk.page, piece)
            if exact is not None:
                trace.repaired_quotes += 1
                return Citation(document=chunk.document, page=chunk.page, quote=exact)
        words = quote.split()
        if len(words) > 8:
            for sub in (" ".join(words[:8]), " ".join(words[-8:])):
                exact = self.retriever.extract_exact_quote(chunk.document, chunk.page, sub)
                if exact is not None:
                    trace.repaired_quotes += 1
                    return Citation(document=chunk.document, page=chunk.page, quote=exact)
        trace.dropped_citations.append({"reason": "quote not found in document", **raw})
        return None

    def _citations(self, item: dict[str, Any], by_id: dict[str, Chunk], trace: PlanTrace) -> list[Citation]:
        raw = item.get("citations") or []
        resolved = [self._resolve_citation(c, by_id, trace) for c in raw if isinstance(c, dict)]
        unique: dict[tuple[str, int, str], Citation] = {}
        for c in resolved:
            if c is not None:
                unique.setdefault((c.document, c.page, c.quote), c)
        return list(unique.values())

    def _check_citations(self, draft, by_id, trace) -> tuple[list[PlanStep], list[NotAllowed]]:
        plan: list[PlanStep] = []
        for item in draft["plan"]:
            cites = self._citations(item, by_id, trace)
            if cites and item.get("step"):
                plan.append(PlanStep(step=str(item["step"]), why=str(item.get("why", "")), citations=cites))
            else:
                trace.dropped_claims.append({"kind": "plan", "text": item.get("step"), "reason": "no valid citation"})
        not_allowed: list[NotAllowed] = []
        for item in draft["not_allowed"]:
            cites = self._citations(item, by_id, trace)
            if cites and item.get("what"):
                not_allowed.append(
                    NotAllowed(what=str(item["what"]), alternative=str(item.get("alternative", "")), citations=cites)
                )
            else:
                trace.dropped_claims.append({"kind": "not_allowed", "text": item.get("what"), "reason": "no valid citation"})
        return plan, not_allowed

    def _context_for(self, citation: Citation) -> str:
        page = self.retriever.page_text(citation.document, citation.page)
        lowered, needle = page.lower(), citation.quote.lower()[:40]
        at = lowered.find(needle)
        if at == -1:
            return citation.quote
        return page[max(0, at - 450) : at + len(citation.quote) + 450]

    async def _verify(self, plan, not_allowed, by_id, assignment, budget, models_used, trace, deadline=None):
        claims = []
        for i, item in enumerate(plan):
            claims.append({"id": f"p{i}", "claim": f"{item.step}. {item.why}", "evidence": [self._context_for(c) for c in item.citations]})
        for i, item in enumerate(not_allowed):
            claims.append({"id": f"n{i}", "claim": f"Not allowed: {item.what}. Alternative: {item.alternative}", "evidence": [self._context_for(c) for c in item.citations]})
        if not claims:
            return plan, not_allowed
        try:
            verdicts = await self._call_parsed(
                "verify",
                steps.verify_messages(claims),
                assignment,
                budget,
                steps.VERIFY_MAX_TOKENS,
                models_used,
                steps.parse_verdicts,
                deadline=deadline,
            )
        except (AllModelsFailedError, ProviderError, OutputParseError) as exc:
            trace.semantic_verification_status = "unavailable"
            trace.warnings.append(f"semantic verification unavailable: {exc}")
            return plan, not_allowed

        kept_plan = [p for i, p in enumerate(plan) if verdicts.get(f"p{i}", False)]
        kept_na = [n for i, n in enumerate(not_allowed) if verdicts.get(f"n{i}", False)]
        for i, p in enumerate(plan):
            if not verdicts.get(f"p{i}", False):
                reason = "verifier: unsupported" if f"p{i}" in verdicts else "verifier: missing verdict (fail-closed)"
                trace.dropped_claims.append({"kind": "plan", "text": p.step, "reason": reason})
        for i, n in enumerate(not_allowed):
            if not verdicts.get(f"n{i}", False):
                reason = "verifier: unsupported" if f"n{i}" in verdicts else "verifier: missing verdict (fail-closed)"
                trace.dropped_claims.append({"kind": "not_allowed", "text": n.what, "reason": reason})
        return kept_plan, kept_na

    def _open_questions(self, draft) -> list[OpenQuestion]:
        questions = []
        for item in draft["open_questions"]:
            if item.get("question"):
                questions.append(OpenQuestion(question=str(item["question"]), why_unclear=str(item.get("why_unclear", ""))))
        return questions