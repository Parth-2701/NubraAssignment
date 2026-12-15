from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.config import ROOT, get_settings
from app.ingest.chunk import chunk_document
from app.ingest.ocr import tesseract_available
from app.ingest.parse import parse_document
from app.retrieval.registry import list_document_files, load_registry

DOCUMENTS_DIR = ROOT / "documents"


def build_index_data(
    documents_dir: Path, registry_path: Path | None, ocr: bool = False, ocr_log: list[str] | None = None
) -> dict[str, Any]:
    registry = load_registry(registry_path, documents_dir)
    pages: dict[str, dict[str, str]] = {}
    chunks: list[dict[str, Any]] = []
    for file in list_document_files(documents_dir):
        parsed = parse_document(documents_dir / file, ocr, ocr_log)
        pages[file] = {str(number): text for number, text in parsed}
        chunks.extend(asdict(chunk) for chunk in chunk_document(file, parsed))
    return {
        "registry": {file: meta.to_dict() for file, meta in registry.items()},
        "pages": pages,
        "chunks": chunks,
    }


def write_index(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def main() -> None:
    settings = get_settings()
    started = time.perf_counter()
    ocr = tesseract_available()
    if not ocr:
        print("tesseract not found (or OCR=0): building without OCR; text drawn as shapes will be missed")
    ocr_log: list[str] = []
    data = build_index_data(DOCUMENTS_DIR, settings.documents_config, ocr, ocr_log)
    if ocr:
        print(f"OCR recovered text on {len(ocr_log)} pages: {', '.join(ocr_log)}")
    if not data["chunks"]:
        raise SystemExit(f"no documents found in {DOCUMENTS_DIR}")
    write_index(data, settings.index_path)
    page_count = sum(len(pages) for pages in data["pages"].values())
    seconds = time.perf_counter() - started
    print(
        f"indexed {len(data['pages'])} documents, {page_count} pages, {len(data['chunks'])} chunks "
        f"in {seconds:.1f}s -> {settings.index_path}"
    )
    from app.retrieval.embeddings import make_embedder
    from app.retrieval.index import Retriever

    embedder = make_embedder(settings)
    if embedder is not None:
        started = time.perf_counter()
        Retriever.load(settings.index_path, settings.documents_config, embedder=embedder)
        print(f"embedded chunks with {embedder.name} in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
