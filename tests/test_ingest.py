from __future__ import annotations

import re
from pathlib import Path

import docx
import pytest

from app.config import ROOT
from app.ingest.build import build_index_data
from app.ingest.chunk import chunk_document, chunk_page_text
from app.ingest.parse import find_repeated_edges, lines_to_text, parse_docx, strip_edges
from app.retrieval.registry import load_registry, meta_from_filename

DOCUMENTS_DIR = ROOT / "documents"


def long_text(sentences: int) -> str:
    return " ".join(f"Sentence number {i} explains a rule about algo orders." for i in range(sentences))


def test_chunks_respect_size_and_overlap() -> None:
    text = long_text(60)
    chunks = chunk_page_text(text, size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(chunk) <= 300 + 60 for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.split("\n")[0] in previous


def test_chunk_ids_and_pages_never_cross() -> None:
    pages = [(1, long_text(30)), (2, "Short page two."), (3, "")]
    chunks = chunk_document("05_NSE_2025-07-22_Test.pdf", pages)
    ids = [chunk.id for chunk in chunks]
    assert ids[0] == "05-p1-c1"
    assert "05-p2-c1" in ids
    assert len(ids) == len(set(ids))
    assert not any(chunk.page == 3 for chunk in chunks)
    for chunk in chunks:
        assert re.fullmatch(rf"05-p{chunk.page}-c\d+", chunk.id)
        if chunk.page == 2:
            assert chunk.text == "Short page two."


def test_paragraph_boundaries_preferred() -> None:
    paragraph_a = "A" * 500 + "."
    paragraph_b = "B" * 500 + "."
    chunks = chunk_page_text(f"{paragraph_a}\n\n{paragraph_b}", size=900, overlap=0)
    assert chunks == [paragraph_a, paragraph_b]


def test_lines_to_text_dehyphenates_and_breaks_paragraphs() -> None:
    lines = ["The broker shall be empan-", "elled with the exchange.", "", "1.2. Next clause", "continues here."]
    assert lines_to_text(lines) == "The broker shall be empanelled with the exchange.\n\n1.2. Next clause continues here."


def test_repeated_headers_stripped() -> None:
    pages = [["Page 1 of 4", "body one", "Footer Ltd"], ["Page 2 of 4", "body two", "Footer Ltd"],
             ["Page 3 of 4", "body three", "Footer Ltd"], ["Page 4 of 4", "body four", "Footer Ltd"]]
    repeated = find_repeated_edges(pages)
    assert strip_edges(pages[1], repeated) == ["body two"]


def test_parse_docx_with_table(tmp_path: Path) -> None:
    path = tmp_path / "07_NSE_2025-07-22_Terms.docx"
    document = docx.Document()
    document.add_paragraph("Terms and conditions")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Static IP"
    table.cell(1, 1).text = "Required"
    document.add_paragraph("Closing paragraph")
    document.save(str(path))
    pages = parse_docx(path)
    assert len(pages) == 1
    number, text = pages[0]
    assert number == 1
    assert text.split("\n\n") == ["Terms and conditions", "Item | Value", "Static IP | Required", "Closing paragraph"]


def test_meta_from_filename() -> None:
    meta = meta_from_filename("05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf")
    assert (meta.number, meta.issuer, meta.date, meta.kind, meta.status) == ("05", "NSE", "2025-07-22", "annexure", "in_force")
    regulations = meta_from_filename("13_SEBI_RA-Regulations_as-of-2025-11-25.pdf")
    assert (regulations.date, regulations.kind) == ("2025-11-25", "regulations")


def test_registry_merges_yaml_and_defaults(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    for name in ("01_SEBI_2025-02-04_A.pdf", "02_NSE_2025-03-01_B.pdf"):
        (tmp_path / "docs" / name).write_bytes(b"")
    registry_path = tmp_path / "documents.yaml"
    registry_path.write_text(
        "documents:\n"
        "  - file: 01_SEBI_2025-02-04_A.pdf\n"
        "    title: Framework\n"
        "    date: 2025-02-04\n"
        "    status: superseded\n"
        "    superseded_by: [02_NSE_2025-03-01_B.pdf]\n",
        encoding="utf-8",
    )
    registry = load_registry(registry_path, tmp_path / "docs")
    assert registry["01_SEBI_2025-02-04_A.pdf"].status == "superseded"
    assert registry["01_SEBI_2025-02-04_A.pdf"].title == "Framework"
    assert registry["01_SEBI_2025-02-04_A.pdf"].date == "2025-02-04"
    assert registry["02_NSE_2025-03-01_B.pdf"].status == "in_force"
    assert load_registry(tmp_path / "missing.yaml", tmp_path / "docs").keys() == registry.keys()


def test_registry_tolerates_bad_yaml(tmp_path: Path) -> None:
    registry_path = tmp_path / "documents.yaml"
    registry_path.write_text("documents: [unclosed", encoding="utf-8")
    assert load_registry(registry_path, tmp_path) == {}


@pytest.fixture(scope="module")
def real_index() -> dict:
    return build_index_data(DOCUMENTS_DIR, None)


def test_real_index_page_counts(real_index: dict) -> None:
    pages = real_index["pages"]
    assert len(pages) == 16
    assert len(pages["05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"]) == 16
    assert len(pages["01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"]) == 6
    assert len(pages["06_NSE_2025-07-22_Annexure-2_Empanelment-Criteria.docx"]) == 1
    assert len(real_index["registry"]) == 16
    chunk_ids = [chunk["id"] for chunk in real_index["chunks"]]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert "05-p7-c1" in chunk_ids
    assert "Static IP" in pages["12_NSE_2026-11-20_Static-IP-Undertaking.pdf"]["1"]
