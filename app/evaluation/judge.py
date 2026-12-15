from __future__ import annotations

import json
from dataclasses import dataclass, field

from app.errors import OutputParseError
from app.evaluation.scenarios import Scenario
from app.llm.budget import RequestBudget
from app.llm.types import Message
from app.pipeline.steps import parse_json_object
from app.retrieval.index import Retriever
from app.schemas import Citation, PlanResponse

JUDGE_MAX_TOKENS = 4096

JUDGE_SYSTEM = """You grade an answer from a compliance planner against a reference. Be strict and literal.
1. key_points: for each reference key point, is it clearly present in the answer (same meaning, any wording)? Partial or vaguer statements are not present.
2. not_allowed: for each expected forbidden item, does the answer's not_allowed list (or an explicit statement in the plan) say it is not allowed?
3. open_questions: for each expected unsettled point, does the answer flag it as unclear / open rather than giving a definite rule?
4. claims: for each numbered claim, is it supported by its own quoted evidence? Unsupported if the evidence is about something else or the claim adds obligations, numbers, deadlines or permissions not in the evidence.
Return only JSON:
{"key_points": [true|false, ...], "not_allowed": [true|false, ...], "open_questions": [true|false, ...],
 "claims": [{"id": str, "supported": true|false}]}
Each list must have exactly one entry per reference item, in order."""


@dataclass
class JudgeVerdict:
    key_points: list[bool] = field(default_factory=list)
    not_allowed: list[bool] = field(default_factory=list)
    open_questions: list[bool] = field(default_factory=list)
    claims: dict[str, bool] = field(default_factory=dict)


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


class Judge:
    def __init__(self, gateway, retriever: Retriever, chain: list[str]):
        self.gateway = gateway
        self.retriever = retriever
        self.chain = chain

    async def grade(self, scenario: Scenario, response: PlanResponse, budget: RequestBudget) -> JudgeVerdict:
        messages = judge_messages(scenario, response, self.retriever)
        chain = list(self.chain)
        for _ in range(2):
            result = await self.gateway.complete(
                step="judge", chain=chain, messages=messages, budget=budget,
                max_output_tokens=JUDGE_MAX_TOKENS, json_mode=True,
            )
            try:
                return parse_judge(result.text, scenario)
            except OutputParseError:
                chain = [m for m in chain if m != result.model_id] or chain
        raise OutputParseError("judge returned unparseable output twice")
