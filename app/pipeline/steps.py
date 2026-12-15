from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.errors import OutputParseError
from app.llm.types import Message

DECOMPOSE_MAX_TOKENS = 1500
DRAFT_MAX_TOKENS = 4096
VERIFY_MAX_TOKENS = 3000

DECOMPOSE_SYSTEM = """You analyse business scenarios about Indian securities-market rules on algorithmic trading (SEBI and NSE).
Return only a JSON object with these keys:
"actors": the regulated or unregulated parties involved (e.g. stock broker / trading member, research analyst, algo provider / vendor, retail client, tech-savvy client, fintech, family members),
"activities": what each party wants to do, as short phrases,
"concerns": every regulatory topic the scenario touches, including ones implied but not named,
"queries": 6 to 10 search queries specific to THIS scenario. Each query combines the scenario's own facts (who, doing what, how) with the regulatory topic, e.g. "research analyst black box algo offered through multiple brokers" rather than a generic topic. Cover each actor, each activity and each explicit question in the scenario.
Write queries in the regulators' vocabulary: broker = "stock broker" / "trading member"; app, fintech or vendor = "algo provider"; customer or user = "client" / "investor"; automated strategy = "algo"; hidden logic = "black box", visible logic = "white box"; orders per second = "OPS threshold".
Do not answer the question. Do not invent rules."""

DRAFT_SYSTEM = """You are a senior compliance analyst. You write a complete, compliant plan for a business scenario using ONLY the evidence passages provided.

Completeness (most important):
- Read every passage. Turn every obligation, condition, prerequisite, approval, registration or empanelment, eligibility criterion (experience, net worth, certifications), numeric threshold, identifier or tagging rule, security control (API key, static IP, 2FA, session logout), risk-management control, testing requirement, record-keeping or audit rule, client-facing duty (consent, disclosure, grievance, fees) and deadline that applies to this scenario into its own plan step.
- Answer what the scenario actually asks first. Include an obligation only if it applies to the scenario's facts; do not pad the plan with generic rules that do not touch the question.
- Prefer several specific steps over a few general ones. One obligation per step.
- Keep exact figures, names and identifiers from the passages (e.g. "10 orders per second", "Rs 1 crore", "T+30 working days", specific algo IDs, named document types).
- Say who must act in each step (broker, algo provider, research analyst, client, exchange).

Grounding:
1. Every plan step and every not-allowed item must cite at least one passage by its id, with a quote copied character-for-character from that passage (8 to 40 words). Never cite a passage you were not given. Never paraphrase inside "quote".
2. If the evidence does not support a step, leave it out. Do not use outside knowledge.
3. Where passages conflict, follow the document currently in force (status in_force, later date). In "why", say when an older rule was amended or replaced and name the document relied on.
   Status "superseded" means the document was replaced: never rely on it as the current rule. Status "uncertain" marks a tracked-changes draft whose text may mix deleted and new wording: never rely on it alone when another passage covers the point; if it is the only source, say so in "why".

Other sections:
4. "not_allowed": everything in the scenario the rules forbid or that cannot be done the way described (missing registration, shared keys, open APIs, unapproved algos, prohibited claims, etc.), each with the nearest compliant alternative the evidence supports. Use an empty list only if nothing in the scenario is forbidden.
   For each party, check the registration, empanelment or approval the passages require for what it wants to do. If the scenario says or implies the party lacks it, list that as not allowed and give the route to obtain it as the alternative.
5. "open_questions": points the documents do not settle for this scenario (ambiguous wording, conflicting figures, missing definitions or dates). Say what is unclear; never guess an answer.
6. Order plan steps as they would be done.

Return only a JSON object:
{"plan": [{"step": str, "why": str, "citations": [{"passage_id": str, "quote": str}]}],
 "not_allowed": [{"what": str, "alternative": str, "citations": [{"passage_id": str, "quote": str}]}],
 "open_questions": [{"question": str, "why_unclear": str}],
 "documents_relied_on": [file names]}"""

VERIFY_SYSTEM = """You check whether quoted evidence supports claims made in a compliance plan.
For each claim, look only at its quoted evidence. A claim is supported if the quotes, read in their passage context, state or directly imply it.
A claim is not supported if it adds obligations, numbers, deadlines, parties or permissions that the quotes do not contain, or if the quote is about a different matter.
Return only a JSON object: {"verdicts": [{"id": str, "supported": true|false, "reason": str}]} with one verdict per claim id."""


@dataclass
class Decomposition:
    actors: list[str] = field(default_factory=list)
    activities: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise OutputParseError("model output contained no JSON object")
    try:
        value = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise OutputParseError(f"model output was not valid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise OutputParseError("model output JSON was not an object")
    return value


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def decompose_messages(scenario: str) -> list[Message]:
    return [Message("system", DECOMPOSE_SYSTEM), Message("user", f"Scenario:\n{scenario}")]


def parse_decomposition(text: str) -> Decomposition:
    data = parse_json_object(text)
    return Decomposition(
        actors=_strings(data.get("actors")),
        activities=_strings(data.get("activities")),
        concerns=_strings(data.get("concerns")),
        queries=_strings(data.get("queries"))[:12],
    )


def draft_messages(scenario: str, decomposition: Decomposition, evidence: str) -> list[Message]:
    analysis = json.dumps(
        {"actors": decomposition.actors, "activities": decomposition.activities, "concerns": decomposition.concerns},
        ensure_ascii=False,
    )
    user = f"Scenario:\n{scenario}\n\nAnalysis of the scenario:\n{analysis}\n\nEvidence passages:\n{evidence}"
    return [Message("system", DRAFT_SYSTEM), Message("user", user)]


def parse_draft(text: str) -> dict[str, Any]:
    data = parse_json_object(text)
    return {
        "plan": [i for i in data.get("plan", []) if isinstance(i, dict)],
        "not_allowed": [i for i in data.get("not_allowed", []) if isinstance(i, dict)],
        "open_questions": [i for i in data.get("open_questions", []) if isinstance(i, dict)],
        "documents_relied_on": _strings(data.get("documents_relied_on")),
    }


def verify_messages(claims: list[dict[str, Any]]) -> list[Message]:
    body = json.dumps(claims, ensure_ascii=False, indent=1)
    return [Message("system", VERIFY_SYSTEM), Message("user", f"Claims to check:\n{body}")]


def parse_verdicts(text: str) -> dict[str, bool]:
    data = parse_json_object(text)
    verdicts: dict[str, bool] = {}
    for item in data.get("verdicts", []):
        if isinstance(item, dict) and "id" in item:
            verdicts[str(item["id"])] = item.get("supported") is True
    return verdicts
