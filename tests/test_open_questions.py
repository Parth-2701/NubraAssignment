from __future__ import annotations

import pytest

from app.config import SelectedFile
from app.errors import ProviderError
from app.llm.types import LLMResult
from app.pipeline.planner import Planner, PlanTrace
from app.retrieval.index import Retriever
from app.schemas import Citation, PlanStep

DOC = "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"
PAGE = "The threshold is 10 orders per second per exchange for every registered algo of a client."
OTHER = "Applications for empanelment are processed with a turnaround time of thirty working days."
ASSIGNMENT = SelectedFile(steps={"decompose": "m", "draft": "m", "verify": "m"}, fallbacks={})


def build_planner(monkeypatch: pytest.MonkeyPatch, make_settings, reply: str | Exception) -> Planner:
    chunks = [
        {"id": "05-p1-c1", "document": DOC, "page": 1, "text": PAGE},
        {"id": "05-p2-c1", "document": DOC, "page": 2, "text": OTHER},
    ]
    pages = {DOC: {"1": PAGE, "2": OTHER}}
    for number in range(1, 6):
        name = f"0{number}_SEBI_2025-01-01_Background{number}.pdf"
        text = f"Unrelated background rule number {number}"
        pages[name] = {"1": text}
        chunks.append({"id": f"bg{number}", "document": name, "page": 1, "text": text})
    retriever = Retriever({"pages": pages, "chunks": chunks, "registry": {}})
    planner = Planner(None, retriever, make_settings())

    async def fake_call(step, messages, assignment, budget, max_tokens, models_used, deadline=None):
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(text=reply, model_id="m", input_tokens=1, output_tokens=1, cost_usd=0.0, latency_ms=1)

    monkeypatch.setattr(planner, "_call", fake_call)
    return planner


async def run_guard(planner: Planner, questions: list[str]):
    draft = {"open_questions": [{"question": q, "why_unclear": "unclear"} for q in questions]}
    trace = PlanTrace()
    existing = [PlanStep(step="Existing", why="w", citations=[Citation(document=DOC, page=2, quote="x" * 20)])]
    plan = await planner._check_open_questions("scenario", draft, existing, {}, ASSIGNMENT, None, [], trace)
    return plan, draft["open_questions"], trace


async def test_answered_question_becomes_cited_plan_step(monkeypatch, make_settings):
    reply = (
        '{"checks": [{"id": "q0", "relevant": true, "answered": true, "answer_passage_id": "05-p1-c1", '
        '"quote": "10 orders per second per exchange", "answer": "The threshold is 10 orders per second."}]}'
    )
    planner = build_planner(monkeypatch, make_settings, reply)
    plan, questions, _ = await run_guard(planner, ["What is the orders per second threshold?"])
    assert questions == []
    assert len(plan) == 2
    assert plan[1].citations[0].page == 1
    assert planner.retriever.quote_on_page(DOC, 1, plan[1].citations[0].quote)


async def test_answer_with_unverifiable_quote_keeps_question(monkeypatch, make_settings):
    reply = (
        '{"checks": [{"id": "q0", "relevant": true, "answered": true, "answer_passage_id": "05-p1-c1", '
        '"quote": "a sentence that is nowhere in the document", "answer": "x"}]}'
    )
    plan, questions, _ = await run_guard(build_planner(monkeypatch, make_settings, reply), ["What is the threshold?"])
    assert len(questions) == 1
    assert len(plan) == 1


async def test_genuine_gap_stays(monkeypatch, make_settings):
    reply = '{"checks": [{"id": "q0", "relevant": true, "answered": false, "answer_passage_id": "", "quote": "", "answer": ""}]}'
    plan, questions, _ = await run_guard(build_planner(monkeypatch, make_settings, reply), ["Is a cooling-off period required?"])
    assert [q["question"] for q in questions] == ["Is a cooling-off period required?"]
    assert len(plan) == 1


async def test_generic_filler_question_is_dropped(monkeypatch, make_settings):
    reply = '{"checks": [{"id": "q0", "relevant": false, "answered": false, "answer_passage_id": "", "quote": "", "answer": ""}]}'
    _, questions, trace = await run_guard(build_planner(monkeypatch, make_settings, reply), ["What is the format of the annexure?"])
    assert questions == []
    assert trace.dropped_claims[0]["reason"] == "not about the scenario"


async def test_call_failure_skips_guard_without_failing(monkeypatch, make_settings):
    error = ProviderError("down", "m", retryable=False)
    plan, questions, trace = await run_guard(build_planner(monkeypatch, make_settings, error), ["What is the threshold?"])
    assert len(questions) == 1
    assert len(plan) == 1
    assert any("skipped" in w for w in trace.warnings)


async def test_garbled_reply_skips_guard_without_failing(monkeypatch, make_settings):
    planner = build_planner(monkeypatch, make_settings, "not json")
    plan, questions, trace = await run_guard(planner, ["What is the threshold?"])
    assert len(questions) == 1 and len(plan) == 1
    assert any("skipped" in w for w in trace.warnings)
