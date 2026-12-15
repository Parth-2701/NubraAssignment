from __future__ import annotations

from pathlib import Path

import docx
import pytest

from app.config import ROOT
from app.retrieval.index import MAX_PER_DOCUMENT, Retriever, normalize_for_match, tokenize
from app.retrieval.registry import DocMeta

OLD = "01_SEBI_2025-01-01_Old.pdf"
NEW = "02_SEBI_2025-06-01_New.pdf"
OTHER = "03_NSE_2025-02-01_Other.pdf"
AMENDED = "04_NSE_2025-03-01_Amended.pdf"

PAGES = {
    OLD: {
        "1": "Brokers shall obtain a static IP address for every retail algo client.",
        "2": "The client shall “not” share API keys — with any third-party vendor.\n\nAccess requires two-factor authen-\ntication.",
    },
    NEW: {"1": "Brokers shall obtain a static IP address for tech savvy clients only, replacing the old rule."},
    OTHER: {"1": "Research analysts may build black box algos after registration as algo providers."},
    AMENDED: {"1": "Static IP whitelisting applies to the broker API gateway for algos."},
}


def make_retriever() -> Retriever:
    registry = {
        OLD: DocMeta(file=OLD, number="01", title="Old", issuer="SEBI", date="2025-01-01", kind="circular",
                     status="superseded", superseded_by=[NEW]),
        NEW: DocMeta(file=NEW, number="02", title="New", issuer="SEBI", date="2025-06-01", kind="circular",
                     supersedes=[OLD]),
        OTHER: DocMeta(file=OTHER, number="03", title="Other", issuer="NSE", date="2025-02-01", kind="faq"),
        AMENDED: DocMeta(file=AMENDED, number="04", title="Amended", issuer="NSE", date="2025-03-01",
                         kind="circular", status="amended", amended_by=[NEW]),
    }
    chunks = [
        {"id": f"{file[:2]}-p{page}-c1", "document": file, "page": int(page), "text": text}
        for file, pages in PAGES.items()
        for page, text in pages.items()
    ]
    return Retriever({"pages": PAGES, "chunks": chunks}, registry)


@pytest.fixture
def retriever() -> Retriever:
    return make_retriever()


def test_tokenize_normalises_domain_terms() -> None:
    assert tokenize("Algos using 2FA and API keys") == ["algo", "using", "two", "factor", "authentication", "api", "key"]
    assert tokenize("empanelled empaneled") == ["empanel", "empanel"]
    assert "ra" in tokenize("RA registration")


def test_search_downweights_superseded(retriever: Retriever) -> None:
    results = retriever.search(["static IP address brokers"], k=4)
    ids = [chunk.id for chunk in results]
    assert ids.index("02-p1-c1") < ids.index("01-p1-c1")
    assert "01-p1-c1" in ids
    assert results[0].status == "in_force"
    assert results[0].date == "2025-06-01"


def test_search_fuses_multiple_queries(retriever: Retriever) -> None:
    ids = [chunk.id for chunk in retriever.search(["research analyst black box", "static IP"], k=10)]
    assert ids[0] in {"03-p1-c1", "02-p1-c1"}
    assert "03-p1-c1" in ids and "02-p1-c1" in ids
    assert len(ids) == len(set(ids))


def test_search_limits_chunks_per_document() -> None:
    pages = {OTHER: {str(n): f"static IP rule number {n}" for n in range(1, 9)}}
    chunks = [{"id": f"03-p{n}-c1", "document": OTHER, "page": n, "text": f"static IP rule number {n}"} for n in range(1, 9)]
    retriever = Retriever({"pages": pages, "chunks": chunks, "registry": {}})
    assert len(retriever.search(["static IP"], k=8)) == MAX_PER_DOCUMENT


def test_search_ignores_empty_queries(retriever: Retriever) -> None:
    assert retriever.search(["", "the of"], k=5) == []


def test_quote_on_page_normalises(retriever: Retriever) -> None:
    assert retriever.quote_on_page(OLD, 2, 'the client shall "not" share API keys - with any third party vendor')
    assert retriever.quote_on_page(OLD, 2, "Access requires two-factor authentication.")
    assert retriever.quote_on_page(OLD, 2, "ACCESS   REQUIRES\nTWO FACTOR authen- tication")


def test_quote_on_page_rejects(retriever: Retriever) -> None:
    assert not retriever.quote_on_page(OLD, 1, "Access requires two-factor authentication.")
    assert not retriever.quote_on_page(OLD, 2, "Access requires three-factor authentication.")
    assert not retriever.quote_on_page(OLD, 2, "API keys")
    assert not retriever.quote_on_page(OLD, 9, "Access requires two-factor authentication.")
    assert not retriever.quote_on_page("missing.pdf", 1, "Access requires two-factor authentication.")


def test_find_quote_page(retriever: Retriever) -> None:
    assert retriever.find_quote_page(OLD, "share API keys with any third-party vendor") == 2
    assert retriever.find_quote_page(OLD, "this sentence is not anywhere") is None


def test_normalize_for_match() -> None:
    assert normalize_for_match("‘Static’ IP – Rule") == normalize_for_match("'static' ip - rule")


def test_expand_with_amendments(retriever: Retriever) -> None:
    old = retriever.chunk("01-p1-c1")
    amended = retriever.chunk("04-p1-c1")
    other = retriever.chunk("03-p1-c1")
    assert old and amended and other
    expanded = [chunk.id for chunk in retriever.expand_with_amendments([old, other, amended])]
    assert expanded == ["01-p1-c1", "02-p1-c1", "03-p1-c1", "04-p1-c1"]


def test_accessors(retriever: Retriever) -> None:
    assert retriever.page_text(NEW, 1).startswith("Brokers shall")
    assert retriever.page_text(NEW, 5) == ""
    assert retriever.registry[OLD].status == "superseded"
    assert retriever.chunk("nope") is None


def test_load_builds_in_memory_when_index_missing(tmp_path: Path) -> None:
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    for name, text in (
        ("06_NSE_2025-07-22_Criteria.docx", "Every algo order must carry the exchange provided algo ID tag."),
        ("07_NSE_2025-07-22_Terms.docx", "Clients must keep their login credentials confidential."),
        ("08_NSE_2025-09-19_Corrigendum.docx", "The undertaking format is replaced by a revised format."),
    ):
        document = docx.Document()
        document.add_paragraph(text)
        document.save(str(documents_dir / name))
    retriever = Retriever.load(tmp_path / "missing.json", tmp_path / "none.yaml", documents_dir)
    assert [chunk.id for chunk in retriever.search(["algo ID"], k=3)] == ["06-p1-c1"]
    assert retriever.registry["06_NSE_2025-07-22_Criteria.docx"].issuer == "NSE"


def test_real_documents_search() -> None:
    from app.ingest.build import build_index_data

    retriever = Retriever(build_index_data(ROOT / "documents", None))
    static_ip = retriever.search(["static IP"], k=5)
    assert any("static ip" in chunk.text.lower() for chunk in static_ip)
    black_box = retriever.search(["research analyst black box algo"], k=8)
    assert any(chunk.document.startswith("09_") for chunk in black_box)
    assert retriever.quote_on_page(
        "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf", 1, "Algo orders are orders generated using automated execution logic"
    )
