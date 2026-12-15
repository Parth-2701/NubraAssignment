from __future__ import annotations

import pytest

from app.config import ROOT
from app.ingest.ocr import tesseract_available
from app.ingest.parse import EARLIER_WORDING_MARK, drop_earlier_wording, parse_pdf
from app.pipeline.planner import Planner, PlanTrace
from app.retrieval.index import Retriever
from app.retrieval.registry import meta_from_filename

OLD = "10_NSE_2025-04-29_Trading-Software-Circular.pdf"
NEW = "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
TEXT = "Trading members shall not permit open APIs and shall give access only through a unique client specific API key."


@pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
def test_ocr_recovers_text_drawn_as_shapes_in_doc_03():
    path = ROOT / "documents" / "03_NSE_2025-05-05_Implementation-Standards.pdf"
    plain = dict(parse_pdf(path))
    with_ocr = dict(parse_pdf(path, ocr=True))
    assert "developed through third parties" not in plain[4]
    assert "developed through third parties" in with_ocr[4]
    assert "brokers’ cloud servers" in with_ocr[6] or "brokers' cloud servers" in with_ocr[6]


def test_earlier_wording_footnotes_are_dropped():
    quoted = 'w.e.f. 16-12-2024. Prior to its substitution, clause (u) read as under; “(u) old definition;” 8 Inserted by the Regulations.'
    unquoted = "w.e.f. 25-11-2025. Prior to its omission, sub-regulation (2) read as under; Persons shall have a degree."
    assert drop_earlier_wording(quoted) == f"w.e.f. 16-12-2024. {EARLIER_WORDING_MARK} 8 Inserted by the Regulations."
    assert drop_earlier_wording(unquoted) == f"w.e.f. 25-11-2025. {EARLIER_WORDING_MARK}"
    assert drop_earlier_wording("Current rule text.") == "Current rule text."


def test_citation_to_superseded_document_is_dropped(make_settings):
    old_meta, new_meta = meta_from_filename(OLD), meta_from_filename(NEW)
    old_meta.status, old_meta.superseded_by = "superseded", [NEW]
    data = {
        "pages": {OLD: {"5": TEXT}, NEW: {"7": TEXT}},
        "chunks": [
            {"id": "10-p5-c1", "document": OLD, "page": 5, "text": TEXT},
            {"id": "11-p7-c1", "document": NEW, "page": 7, "text": TEXT},
        ],
    }
    retriever = Retriever(data, {OLD: old_meta, NEW: new_meta})
    planner = Planner(None, retriever, make_settings())
    by_id = {c.id: c for c in retriever.chunks}
    trace = PlanTrace()
    quote = "shall not permit open APIs and shall give access only through a unique client specific API key"
    assert planner._resolve_citation({"passage_id": "10-p5-c1", "quote": quote}, by_id, trace) is None
    assert "superseded" in trace.dropped_citations[0]["reason"]
    kept = planner._resolve_citation({"passage_id": "11-p7-c1", "quote": quote}, by_id, trace)
    assert kept is not None and kept.document == NEW
