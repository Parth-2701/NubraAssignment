from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from app.errors import OutputParseError, PlannerError
from app.evaluation.scenarios import Scenario
from app.llm.budget import RequestBudget
from app.llm.types import Message
from app.pipeline.steps import parse_json_object
from app.retrieval.index import Retriever
from app.schemas import Citation, PlanResponse

METRIC_VERSION = "v1"
JUDGE_MAX_TOKENS = 4096

# Blinded judge prompt: never embed candidate model IDs or providers in messages.
JUDGE_SYSTEM = """You grade an answer from a compliance planner against a reference. Be strict and literal.
1. key_points: for each reference key point, is it clearly present in the answer (same meaning, any wording)? Partial or vaguer statements are not present.
2. not_allowed: for each expected forbidden item, does the answer's not_allowed list (or an explicit statement in the plan) say it is not allowed?
3. open_questions: for each expected unsettled point, does the answer flag it as unclear / open rather than giving a definite rule?
4. claims: for each numbered claim, is it supported by its own quoted evidence? Unsupported if the evidence is about something else or the claim adds obligations, numbers, deadlines or permissions not in the evidence.
Return only JSON:
{"key_points": [true|false, ...], "not_allowed": [true|false, ...], "open_questions": [true|false, ...],
 "claims": [{"id": str, "supported": true|false}]}
Each list must have exactly one entry per reference item, in order."""


def judge_prompt_version() -> str:
    return hashlib.sha256(JUDGE_SYSTEM.encode("utf-8")).hexdigest()[:16]


@dataclass
class JudgeVerdict:
    key_points: list[bool] = field(default_factory=list)
    not_allowed: list[bool] = field(default_factory=list)
    open_questions: list[bool] = field(default_factory=list)
    claims: dict[str, bool] = field(default_factory=dict)
    scorer: str = "llm_judge"
    reasons: list[str] = field(default_factory=list)


def answer_claims(response: PlanResponse) -> list[tuple[str, str, list[Citation]]]:
    claims = [(f"p{i}", f"{s.step}. {s.why}", s.citations) for i, s in enumerate(response.plan)]
    claims += [(f"n{i}", f"Not allowed: {n.what}. Alternative: {n.alternative}", n.citations) for i, n in enumerate(response.not_allowed)]
    return claims


def evidence_context(retriever: Retriever, citation: Citation, width: int = 250) -> str:
    page = retriever.page_text(citation.document, citation.page)
    at = page.lower().find(citation.quote.lower()[:40])
    if at == -1:
        return f"(quote not found on {citation.document} p.{citation.page}) {citation.quote}"
    return page[max(0, at - width) : at + len(citation.quote) + width]


def judge_messages(scenario: Scenario, response: PlanResponse, retriever: Retriever) -> list[Message]:
    reference = {
        "key_points": scenario.key_points,
        "not_allowed": scenario.expected_not_allowed,
        "open_questions": scenario.expected_open_questions,
    }
    answer = {
        "plan": [s.step + " — " + s.why for s in response.plan],
        "not_allowed": [n.what + " — alternative: " + n.alternative for n in response.not_allowed],
        "open_questions": [q.question for q in response.open_questions],
    }
    claims = [
        {"id": cid, "claim": text, "evidence": [evidence_context(retriever, c) for c in cites]}
        for cid, text, cites in answer_claims(response)
    ]
    user = (
        f"Scenario:\n{scenario.scenario}\n\nReference:\n{json.dumps(reference, ensure_ascii=False, indent=1)}"
        f"\n\nAnswer:\n{json.dumps(answer, ensure_ascii=False, indent=1)}"
        f"\n\nClaims with evidence:\n{json.dumps(claims, ensure_ascii=False, indent=1)}"
    )
    return [Message("system", JUDGE_SYSTEM), Message("user", user)]


def _bools(value: object, length: int) -> list[bool]:
    items = value if isinstance(value, list) else []
    flags = [item is True for item in items[:length]]
    return flags + [False] * (length - len(flags))


def parse_judge(text: str, scenario: Scenario) -> JudgeVerdict:
    data = parse_json_object(text)
    claims = {}
    for item in data.get("claims", []):
        if isinstance(item, dict) and "id" in item:
            claims[str(item["id"])] = item.get("supported") is True
    return JudgeVerdict(
        key_points=_bools(data.get("key_points"), len(scenario.key_points)),
        not_allowed=_bools(data.get("not_allowed"), len(scenario.expected_not_allowed)),
        open_questions=_bools(data.get("open_questions"), len(scenario.expected_open_questions)),
        claims=claims,
    )


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "will", "shall",
        "must", "may", "can", "not", "all", "any", "into", "onto", "only", "under", "over", "per",
        "use", "using", "their", "them", "they", "have", "has", "had", "been", "being", "also",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", text.lower())
        if tok not in _STOPWORDS
    }


def _token_match(target: str, candidate_tokens: set[str], threshold: float = 0.45) -> bool:
    t_tokens = _content_tokens(target)
    if not t_tokens or not candidate_tokens:
        return False
    overlap = len(t_tokens & candidate_tokens) / len(t_tokens)
    needed = 1.0 if len(t_tokens) <= 2 else threshold
    return overlap >= needed


def deterministic_verdict(scenario: Scenario, response: PlanResponse, retriever: Retriever) -> JudgeVerdict:
    """Offline heuristic scorer used only when explicitly requested via --no-judge or judge outage fallback."""
    if not response.plan and not response.not_allowed and not response.open_questions:
        return JudgeVerdict(
            key_points=[False] * len(scenario.key_points),
            not_allowed=[False] * len(scenario.expected_not_allowed),
            open_questions=[False] * len(scenario.expected_open_questions),
            claims={},
            scorer="deterministic_fallback",
            reasons=["empty response"],
        )

    plan_text = " ".join(f"{s.step} {s.why}" for s in response.plan)
    not_allowed_text = " ".join(f"{n.what} {n.alternative}" for n in response.not_allowed)
    open_q_text = " ".join(f"{q.question} {q.why_unclear}" for q in response.open_questions)

    full_tokens = _content_tokens(f"{plan_text} {not_allowed_text} {open_q_text}")
    not_allowed_tokens = _content_tokens(f"{not_allowed_text} {plan_text}")
    open_q_tokens = _content_tokens(f"{open_q_text} {plan_text}")

    kp_flags = [_token_match(kp, full_tokens, threshold=0.45) for kp in scenario.key_points]
    na_flags = [_token_match(na, not_allowed_tokens, threshold=0.45) for na in scenario.expected_not_allowed]
    oq_flags = [_token_match(oq, open_q_tokens, threshold=0.40) for oq in scenario.expected_open_questions]

    claims: dict[str, bool] = {}
    for cid, text, cites in answer_claims(response):
        if not cites or not all(retriever.quote_on_page(c.document, c.page, c.quote) for c in cites):
            claims[cid] = False
            continue
        ev_text = " ".join(evidence_context(retriever, c) for c in cites)
        claims[cid] = _token_match(text, _content_tokens(ev_text), threshold=0.20)

    return JudgeVerdict(
        key_points=kp_flags,
        not_allowed=na_flags,
        open_questions=oq_flags,
        claims=claims,
        scorer="deterministic_fallback",
    )


class Judge:
    def __init__(
        self,
        gateway,
        retriever: Retriever,
        chain: list[str],
        *,
        use_llm: bool = True,
        allow_fallback: bool = False,
    ):
        self.gateway = gateway
        self.retriever = retriever
        self.chain = chain
        self.use_llm = use_llm
        self.allow_fallback = allow_fallback

    async def grade(self, scenario: Scenario, response: PlanResponse, budget: RequestBudget) -> JudgeVerdict:
        if not self.use_llm:
            return deterministic_verdict(scenario, response, self.retriever)
        if not self.chain:
            if self.allow_fallback:
                return deterministic_verdict(scenario, response, self.retriever)
            raise OutputParseError("no judge model configured")
        messages = judge_messages(scenario, response, self.retriever)
        chain = list(self.chain)
        for _ in range(2):
            result = None
            try:
                result = await self.gateway.complete(
                    step="judge", chain=chain, messages=messages, budget=budget,
                    max_output_tokens=JUDGE_MAX_TOKENS, json_mode=True,
                )
                verdict = parse_judge(result.text, scenario)
                verdict.scorer = "llm_judge"
                return verdict
            except OutputParseError:
                if result is not None:
                    chain = [m for m in chain if m != result.model_id] or chain
            except PlannerError:
                if self.allow_fallback:
                    return deterministic_verdict(scenario, response, self.retriever)
                raise
        if self.allow_fallback:
            return deterministic_verdict(scenario, response, self.retriever)
        raise OutputParseError("judge returned unparseable output twice")
