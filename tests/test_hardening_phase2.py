from __future__ import annotations

import json
from pathlib import Path

import httpx
import yaml

from app.config import ModelsFile, SelectedFile
from app.ingest.build import DOCUMENTS_DIR, PARSER_VERSION, build_index_data
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.pipeline.planner import PlanTrace, Planner
from app.retrieval.index import Retriever
from tests.fake_llm import FakeLLM
from tests.test_service import MODELS, make_settings


def test_ingestion_determinism_and_16_doc_provenance():
    reg_path = Path("config/documents.yaml")
    d1 = build_index_data(DOCUMENTS_DIR, reg_path, ocr=False, write_audits=False)
    d2 = build_index_data(DOCUMENTS_DIR, reg_path, ocr=False, write_audits=False)

    assert d1["parser_version"] == PARSER_VERSION == "v2"
    assert d1["index_hash"] == d2["index_hash"]
    assert len(d1["registry"]) == 16
    assert len(d1["pages"]) == 16
    assert len(d1["chunks"]) == len(d2["chunks"]) >= 1700

    valid_methods = {"pdf_text", "docx", "ocr", "ocr_verified", "manual_override"}
    for c in d1["chunks"]:
        assert c["document"] in d1["registry"]
        assert str(c["page"]) in d1["pages"][c["document"]]
        assert c["extraction_method"] in valid_methods
        assert 0 <= c["char_start"] < c["char_end"] <= len(d1["pages"][c["document"]][str(c["page"])])
        if c["document"].lower().endswith(".docx"):
            assert c["page_estimated"] is True
            assert c["section_locator"]


def test_all_reference_traps_and_as_of_authority():
    retriever = Retriever.load(Path("data/index.json"))

    # Doc 03 negation and third-party text recovered cleanly
    p3_doc03 = retriever.page_text("03_NSE_2025-05-05_Implementation-Standards.pdf", 3).lower()
    p4_doc03 = retriever.page_text("03_NSE_2025-05-05_Implementation-Standards.pdf", 4).lower()
    assert "wouldn" in p3_doc03
    assert "third parties" in p4_doc03

    # Docs 13 & 14 repealed wording footnotes stripped while keeping w.e.f. metadata
    for fname in ("13_SEBI_RA-Regulations_2025.pdf", "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf"):
        joined = "\n".join(
            retriever.page_text(fname, p) for p in range(1, retriever.page_count(fname) + 1)
        ).lower()
        assert "read as under" not in joined

    # Time-scoped supersession: 10_NSE is active before 2026-04-30 and superseded after
    raw = json.loads(Path("data/index.json").read_text(encoding="utf-8"))
    before_nnf = Retriever(raw, as_of_date="2026-01-15")
    after_nnf = Retriever(raw, as_of_date="2026-12-15")
    assert before_nnf.effective_status("10_NSE_2025-04-29_Trading-Software-Circular.pdf") == "in_force"
    assert before_nnf.effective_status("11_NSE_2026-04-30_Trading-Software-Circular.pdf") == "future"
    assert after_nnf.effective_status("10_NSE_2025-04-29_Trading-Software-Circular.pdf") == "superseded"
    assert after_nnf.effective_status("11_NSE_2026-04-30_Trading-Software-Circular.pdf") == "in_force"


async def test_semantic_verifier_rejects_real_but_irrelevant_quote_and_records_stage_timings(
    tmp_path, monkeypatch, shared_index
):
    monkeypatch.setenv("FAKE_KEY", "k")
    settings = make_settings(tmp_path, index_path=shared_index)
    retriever = Retriever.load(shared_index, reranker=None, reranker_status="disabled")

    # Pick a genuine verbatim chunk from doc 01 (open APIs / API keys)
    real_chunk = next(c for c in retriever.chunks if c.document.startswith("01_SEBI") and "api" in c.text.lower())
    real_quote = " ".join(real_chunk.text.split()[:12])

    def handler(request: httpx.Request, body: dict):
        msgs = body.get("messages", [])
        sys_msg = next((m["content"] for m in msgs if m["role"] == "system"), "")
        if sys_msg.startswith("You are a senior compliance analyst"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "plan": [
                                            {
                                                "step": "Route Indian retail algo orders through a Singapore server with Unlimited RMS limits.",
                                                "why": "Lower cloud latency for high-net-worth traders.",
                                                "citations": [{"passage_id": real_chunk.id, "quote": real_quote}],
                                            }
                                        ],
                                        "not_allowed": [],
                                        "open_questions": [],
                                        "documents_relied_on": [real_chunk.document],
                                    }
                                ),
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 60},
                },
            )
        if sys_msg.startswith("You check whether quoted evidence"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "verdicts": [
                                            {
                                                "id": "p0",
                                                "supported": False,
                                                "reason": "Quoted text is about API keys, not offshore Singapore routing or unlimited RMS.",
                                            }
                                        ]
                                    }
                                ),
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 30},
                },
            )
        return None

    fake = FakeLLM(custom_handler=handler)
    models = ModelsFile.model_validate(MODELS)
    gateway = LLMGateway(models, settings, transport=fake.transport())
    planner = Planner(gateway, retriever, settings)
    ledger = BudgetLedger(settings.total_budget_usd, settings.ledger_path, stage="serve")
    budget = RequestBudget(cap_usd=0.25, ledger=ledger)
    selected = SelectedFile(steps={"decompose": "cheap", "draft": "strong", "verify": "cheap"})
    trace = PlanTrace()
    try:
        res = await planner.plan(
            "Can we host our retail algo server in Singapore with Unlimited RMS limits?",
            selected,
            budget,
            trace=trace,
        )
    finally:
        await gateway.aclose()
        ledger.close()

    # Check 1 (quote_on_page) would pass because real_quote exists verbatim,
    # while Check 2 (semantic entailment) rejects the irrelevant quote and surfaces open_questions.
    assert len(res.plan) == 0
    assert any(d["reason"] == "verifier: unsupported" for d in trace.dropped_claims)
    assert res.open_questions
    assert {"decompose_ms", "retrieve_total_ms", "draft_ms", "quote_check_ms", "verify_ms"} <= set(trace.stage_timings_ms)


def test_bm25_offline_fallback_works_without_embeddings_or_reranker():
    retriever = Retriever.load(Path("data/index.json"), embedder=None, reranker=None, reranker_status="disabled")
    assert not retriever.hybrid
    assert retriever.reranker_status == "disabled"
    hits = retriever.search(["tech-savvy retail investor 10 OPS static IP"], k=5)
    assert hits and any(c.document.startswith(("01_", "03_", "05_", "11_", "12_")) for c in hits)
