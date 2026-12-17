from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.config import ROOT
from app.evaluation.cli import dataset_hash


def test_writeup_pdf_two_pages_and_final_docs_synced():
    if not (ROOT / "Dockerfile").exists():
        pytest.skip("docs/ and README.md excluded from standalone container image")

    pdf_path = ROOT / "docs" / "writeup.pdf"
    assert pdf_path.exists()
    doc = pymupdf.open(pdf_path)
    try:
        assert 1 <= len(doc) <= 2, f"writeup.pdf must be <= 2 pages, got {len(doc)}"
        full_text = "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()

    assert "0.835" in full_text
    assert "0.873" in full_text
    assert "quota_group" in full_text
    assert "$5.00" in full_text

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docker compose up --build" in readme
    assert "scripts/docker_smoke.py" in readme
    assert "scripts/ci_check.py" in readme
    assert "0.835" in readme and "0.873" in readme

    scorecard = (ROOT / "reports" / "final_scorecard.md").read_text(encoding="utf-8")
    assert "3591b5e86ebfed6a" in scorecard
    assert "0.835" in scorecard and "0.873" in scorecard


def test_heldout_dataset_frozen_and_16_docs_intact():
    assert dataset_hash(ROOT / "eval" / "heldout.jsonl") == "07bde55bce2774ca"
    docs = [p for p in (ROOT / "documents").iterdir() if p.is_file()]
    assert len(docs) == 16
