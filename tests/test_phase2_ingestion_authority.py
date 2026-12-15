from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.config import ROOT
from app.ingest.build import build_index_data
from app.ingest.parse import drop_earlier_wording, parse_pdf_detailed
from app.retrieval.index import Retriever
from app.retrieval.registry import DocMeta, load_registry, validate_registry_links


def test_config_documents_registry_links_are_valid():
    registry = load_registry(ROOT / "config" / "documents.yaml", ROOT / "documents")
    assert len(registry) == 16
    assert validate_registry_links(registry) == []
    assert registry["14_SEBI_RA-Regulations_as-of-2026-10-10.pdf"].authority_tier == 1
    assert registry["01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"].authority_tier == 2
    assert registry["05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"].authority_tier == 3
    assert registry["09_NSE_2025-11-03_Retail-Algo-FAQ.pdf"].authority_tier == 4


def test_doc16_strikethrough_deleted_text_excluded_and_insertions_kept():
    redlines = []
    pages = {
        p.page: p.text
        for p in parse_pdf_detailed(
            ROOT / "documents" / "16_SEBI_2026-06_Trading-Software-and-2FA.pdf",
            redline_audit=redlines,
        )
    }
    assert len(redlines) > 100
    assert "Session login details should not be stored on the devices used for" not in pages[12]
    assert "Sensitive personal/investor authentication information" in pages[12]
    assert "all approved algorithms and related application servers" in pages[31]
    assert "Quantity Limit check - The quantity quoted in the order shall not violate" not in pages[48]
    assert "identify dysfunctional algos" in pages[48]


def test_doc14_all_prior_substitution_footnotes_stripped_but_dates_preserved():
    pages = {
        p.page: p.text
        for p in parse_pdf_detailed(ROOT / "documents" / "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf")
    }
    for pno, text in pages.items():
        assert "read as under" not in text.lower(), f"residual repealed wording on Doc 14 p.{pno}"
    assert "09-11-2026" in pages[21]
    assert "institutional investors shall not be mandatory" in pages[21]
    assert "Applicants who are engaged in providing proxy advisory services" not in pages[35]
    sample = "w.e.f. 06-08-2025. Prior to substitution, sub-regulation (2) read as under: \"Old text.\" 12 Substituted by Regs."
    assert "Old text" not in drop_earlier_wording(sample)


def test_doc03_ocr_overrides_recover_missing_clauses_and_docx_provenance():
    data = build_index_data(ROOT / "documents", ROOT / "config" / "documents.yaml")
    doc03_pages = data["pages"]["03_NSE_2025-05-05_Implementation-Standards.pdf"]
    assert "wouldn't require registration with the Exchange" in doc03_pages["3"]
    assert "developed through third parties" in doc03_pages["4"]
    assert "on brokers' cloud servers" in doc03_pages["6"]

    doc03_chunks = [c for c in data["chunks"] if c["document"].startswith("03_") and c["page"] in (3, 4, 6)]
    assert all(c["extraction_method"] in {"ocr", "ocr_verified"} for c in doc03_chunks)

    docx_chunks = [c for c in data["chunks"] if c["document"].endswith(".docx")]
    assert docx_chunks
    assert all(c["page_estimated"] is True and c["extraction_method"] == "docx" and c["section_locator"] for c in docx_chunks)


def test_as_of_date_and_authority_order_enforcement():
    old = "10_NSE_2025-04-29_Trading-Software-Circular.pdf"
    new = "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
    faq = "09_NSE_2025-11-03_Retail-Algo-FAQ.pdf"
    sebi_reg = "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf"

    registry = {
        old: DocMeta(file=old, number="10", title="Old NNF", issuer="NSE", date="2025-04-29", kind="circular",
                     status="superseded", superseded_by=[new], authority_tier=3),
        new: DocMeta(file=new, number="11", title="New NNF", issuer="NSE", date="2026-04-30", kind="circular",
                     status="in_force", supersedes=[old], effective_from="2026-04-30", authority_tier=3),
        faq: DocMeta(file=faq, number="09", title="FAQ", issuer="NSE", date="2025-11-03", kind="faq",
                     status="in_force", authority_tier=4),
        sebi_reg: DocMeta(file=sebi_reg, number="14", title="RA Regs", issuer="SEBI", date="2026-10-10", kind="regulations",
                          status="in_force", effective_from="2026-11-09", authority_tier=1),
    }
    pages = {
        old: {"1": "Algo orders with market order type restriction under NNF."},
        new: {"1": "Algo orders with market order type restriction under NNF."},
        faq: {"1": "Algo orders with market order type restriction under NNF."},
        sebi_reg: {"1": "Algo orders with market order type restriction under NNF."},
    }
    bg = [
        {"id": f"bg{i}", "document": f"0{i}_SEBI_2025-01-01_Bg{i}.pdf", "page": 1, "text": f"Unrelated clause {i} about KYC onboarding."}
        for i in range(1, 7)
    ]
    chunks = [
        {"id": f"{doc[:2]}-p1-c1", "document": doc, "page": 1, "text": txt["1"]}
        for doc, txt in pages.items()
    ] + bg
    for b in bg:
        pages[b["document"]] = {"1": b["text"]}

    before_new = Retriever({"pages": pages, "chunks": chunks}, registry, as_of_date="2026-01-15")
    res_before = before_new.search(["algo orders market order restriction"], k=4)
    docs_before = [c.document for c in res_before]
    assert old in docs_before
    assert new not in docs_before
    assert sebi_reg not in docs_before
    assert before_new.effective_status(old) == "in_force"
    assert before_new.effective_status(new) == "future"

    current = Retriever({"pages": pages, "chunks": chunks}, registry, as_of_date="2026-12-15")
    res_current = current.search(["algo orders market order restriction"], k=4)
    docs_current = [c.document for c in res_current]
    assert docs_current[0] == sebi_reg
    assert docs_current.index(new) < docs_current.index(faq) < docs_current.index(old)
