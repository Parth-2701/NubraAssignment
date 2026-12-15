from __future__ import annotations

from app.retrieval.index import Retriever, tokenize
from app.retrieval.registry import DocMeta
from app.retrieval.rerank import make_reranker
from tests.test_hybrid import ConceptEmbedder


class FakeReranker:
    name = "fake-reranker"

    def __init__(self, prefer_substring: str, *, fail: bool = False):
        self.prefer_substring = prefer_substring.lower()
        self.fail = fail
        self.calls = 0

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("reranker unavailable")
        return [5.0 if self.prefer_substring in p.lower() else -5.0 for p in passages]


def test_tokenize_preserves_literal_circular_and_clause_ids():
    tokens = tokenize("Refer circular NSE/INVG/67858 clause 8.3.2 and Algo ID 99999")
    assert "nse/invg/67858" in tokens
    assert "8.3.2" in tokens
    assert "99999" in tokens


def test_reranker_reorders_and_degrades_gracefully():
    doc_a = "05_NSE_2025-07-22_A.pdf"
    doc_b = "11_NSE_2026-04-30_B.pdf"
    pages = {
        doc_a: {"1": "API key registration requirements for algo provider.", "2": "Unrelated settlement rule."},
        doc_b: {"1": "API key access uses unique vendor client key and broker server static IP."},
    }
    chunks = [
        {"id": "05-p1-c1", "document": doc_a, "page": 1, "text": pages[doc_a]["1"]},
        {"id": "11-p1-c1", "document": doc_b, "page": 1, "text": pages[doc_b]["1"]},
    ]
    embedder = ConceptEmbedder()
    vectors = embedder.passages([c["text"] for c in chunks])
    reranker = FakeReranker("unique vendor client key")
    retriever = Retriever({"pages": pages, "chunks": chunks, "registry": {}}, embedder=embedder, vectors=vectors, reranker=reranker, reranker_status="enabled")

    trace = retriever.search_with_trace(["API key access"], k=2, use_reranker=True)
    assert trace.reranker_used is True
    assert reranker.calls == 1
    assert trace.chunks[0].id == "11-p1-c1"

    broken = FakeReranker("anything", fail=True)
    retriever.attach_reranker(broken, "enabled")
    fallback_trace = retriever.search_with_trace(["API key access"], k=2, use_reranker=True)
    assert fallback_trace.reranker_used is False
    assert "reranker unavailable" in fallback_trace.reranker_error
    assert len(fallback_trace.chunks) == 2


def test_authority_constraints_prevent_superseded_promotion_after_reranker():
    old = "10_NSE_2025-04-29_Old.pdf"
    new = "11_NSE_2026-04-30_New.pdf"
    reg = {
        old: DocMeta(file=old, number="10", title="Old", issuer="NSE", date="2025-04-29", kind="circular",
                     status="superseded", superseded_by=[new], authority_tier=3),
        new: DocMeta(file=new, number="11", title="New", issuer="NSE", date="2026-04-30", kind="circular",
                     status="in_force", supersedes=[old], authority_tier=3),
    }
    pages = {
        old: {"1": "Market order rules under old circular promoted by semantic match."},
        new: {"1": "Market order rules under current circular."},
    }
    chunks = [
        {"id": "10-p1-c1", "document": old, "page": 1, "text": pages[old]["1"]},
        {"id": "11-p1-c1", "document": new, "page": 1, "text": pages[new]["1"]},
    ] + [
        {"id": f"bg{i}", "document": f"0{i}_SEBI_2025-01-01_Bg{i}.pdf", "page": 1, "text": f"Unrelated KYC {i}"}
        for i in range(1, 6)
    ]
    for c in chunks[2:]:
        pages[c["document"]] = {"1": c["text"]}

    reranker = FakeReranker("promoted by semantic match")
    retriever = Retriever({"pages": pages, "chunks": chunks}, reg, reranker=reranker, reranker_status="enabled")
    trace = retriever.search_with_trace(["market order rules"], k=5, use_reranker=True, use_authority=True)
    docs = [c.document for c in trace.chunks]
    assert docs.index(new) < docs.index(old)


def test_make_reranker_handles_disabled_and_missing_gracefully(make_settings):
    r_off, status_off = make_reranker(make_settings(reranker_enabled=False))
    assert r_off is None and status_off == "disabled"

    r_bad, status_bad = make_reranker(make_settings(reranker_enabled=True, reranker_model="nonexistent/invalid-model-xyz"))
    assert r_bad is None and status_bad.startswith("unavailable:")
