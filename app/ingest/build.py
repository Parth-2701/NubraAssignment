from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ROOT, get_settings
from app.ingest.chunk import chunk_parsed_document
from app.ingest.ocr import OcrPageRecord, load_ocr_overrides, tesseract_available, tesseract_version
from app.ingest.parse import RedlineSpan, parse_document_detailed
from app.retrieval.registry import list_document_files, load_registry, validate_registry_links

DOCUMENTS_DIR = ROOT / "documents"
OCR_OVERRIDES_PATH = ROOT / "config" / "ocr_overrides.yaml"
REPORTS_DIR = ROOT / "reports"
PARSER_VERSION = "v2"


def compute_index_hash(source_hashes: dict[str, str], chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic hash over parser version, source SHA-256s, and chunk contents."""
    chunk_digest = hashlib.sha256(
        json.dumps(
            [[c.get("id"), c.get("document"), c.get("page"), c.get("text")] for c in chunks],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    payload = {
        "parser_version": PARSER_VERSION,
        "source_hashes": dict(sorted(source_hashes.items())),
        "chunks_sha256": chunk_digest,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def build_index_data(
    documents_dir: Path,
    registry_path: Path | None,
    ocr: bool = False,
    ocr_log: list[str] | None = None,
    *,
    overrides_path: Path | None = OCR_OVERRIDES_PATH,
    write_audits: bool = False,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    registry = load_registry(registry_path, documents_dir)
    if registry_path and registry_path.exists():
        link_errors = validate_registry_links(registry)
        if link_errors:
            raise ValueError("Invalid document registry links: " + "; ".join(link_errors))

    files = list_document_files(documents_dir)
    if registry_path and registry_path.exists():
        missing = [f for f in registry if f not in files]
        if missing:
            raise FileNotFoundError(f"Mandatory documents missing from {documents_dir}: {missing}")

    overrides = load_ocr_overrides(overrides_path)
    pages: dict[str, dict[str, str]] = {}
    chunks: list[dict[str, Any]] = []
    ocr_audit: list[OcrPageRecord] = []
    redline_audit: list[RedlineSpan] = []
    manifest: list[dict[str, Any]] = []
    doc_audits: list[dict[str, Any]] = []

    for file in files:
        fpath = documents_dir / file
        file_hash = sha256_file(fpath)
        doc_ocr_records: list[OcrPageRecord] = []
        doc_redlines: list[RedlineSpan] = []
        parsed = parse_document_detailed(
            fpath,
            ocr=ocr,
            ocr_log=ocr_log,
            ocr_audit=doc_ocr_records,
            redline_audit=doc_redlines,
            ocr_overrides=overrides.get(file),
        )
        ocr_audit.extend(doc_ocr_records)
        redline_audit.extend(doc_redlines)
        pages[file] = {str(p.page): p.text for p in parsed}
        doc_chunks = chunk_parsed_document(file, parsed)
        if not doc_chunks:
            raise ValueError(f"Document produced zero chunks (empty extraction): {file}")
        chunks.extend(asdict(c) for c in doc_chunks)

        meta = registry.get(file)
        total_chars = sum(len(p.text) for p in parsed)
        raw_chars = sum(len(p.raw_text) for p in parsed)
        stripped_footnotes = sum(p.stripped_earlier_wording for p in parsed)
        methods = sorted({p.extraction_method for p in parsed})
        warnings: list[str] = []
        if total_chars == 0:
            warnings.append("empty_extraction")
        if meta and meta.status == "uncertain":
            warnings.append("tracked_changes_uncertain")

        manifest.append(
            {
                "file": file,
                "sha256": file_hash,
                "pages": len(parsed),
                "page_estimated": any(p.page_estimated for p in parsed),
                "status": meta.status if meta else "in_force",
                "authority_tier": meta.authority_tier if meta else 3,
                "effective_from": meta.effective_from if meta else "",
                "date": meta.date if meta else "",
                "chunks": len(doc_chunks),
                "extraction_methods": methods,
            }
        )
        doc_audits.append(
            {
                "file": file,
                "sha256": file_hash,
                "pages": len(parsed),
                "raw_chars": raw_chars,
                "clean_chars": total_chars,
                "chunks": len(doc_chunks),
                "ocr_pages": [r.page for r in doc_ocr_records],
                "redline_spans_removed": len(doc_redlines),
                "earlier_wording_blocks_omitted": stripped_footnotes,
                "extraction_methods": methods,
                "warnings": warnings,
            }
        )

    if write_audits:
        _write_audit_reports(reports_dir, doc_audits, manifest, redline_audit, ocr_audit)

    source_hashes = {item["file"]: item["sha256"] for item in manifest}
    index_hash = compute_index_hash(source_hashes, chunks)
    return {
        "parser_version": PARSER_VERSION,
        "index_hash": index_hash,
        "source_hashes": source_hashes,
        "registry": {file: meta.to_dict() for file, meta in registry.items()},
        "pages": pages,
        "chunks": chunks,
    }


def _write_audit_reports(
    reports_dir: Path,
    doc_audits: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    redline_audit: list[RedlineSpan],
    ocr_audit: list[OcrPageRecord],
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    (reports_dir / "document_manifest.json").write_text(
        json.dumps({"generated_at": generated_at, "documents": manifest}, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "ingestion_audit.json").write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "tesseract_version": tesseract_version(),
                "documents": doc_audits,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    redline_lines = [
        "# Redline & Strikethrough Removal Audit",
        "",
        f"Generated: {generated_at}",
        f"Total struck-through spans excluded from current text: **{len(redline_audit)}**",
        "",
        "| Document | Page | Reason | Confidence | Deleted Text (sample) |",
        "|---|---:|---|---:|---|",
    ]
    for span in redline_audit[:250]:
        sample = " ".join(span.deleted_text.split())[:100].replace("|", "\\|")
        redline_lines.append(f"| {span.document} | {span.page} | {span.reason} | {span.confidence:.2f} | {sample} |")
    if len(redline_audit) > 250:
        redline_lines.append(f"\n*Truncated after 250 rows (total {len(redline_audit)} spans).*")
    (reports_dir / "redline_audit.md").write_text("\n".join(redline_lines) + "\n", encoding="utf-8")

    ocr_lines = [
        "# OCR & Audited Recovery Report",
        "",
        f"Generated: {generated_at}",
        f"Tesseract: `{tesseract_version()}`",
        f"Recovered page records: **{len(ocr_audit)}**",
        "",
        "| Document | Page | Method | Engine | Confidence | Lines | Notes |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for rec in ocr_audit:
        ocr_lines.append(
            f"| {rec.document} | {rec.page} | {rec.method} | {rec.engine} | {rec.confidence:.1f} | {rec.lines_recovered} | {rec.notes} |"
        )
    (reports_dir / "ocr_audit.md").write_text("\n".join(ocr_lines) + "\n", encoding="utf-8")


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
        print("tesseract not found (or OCR=0): applying audited OCR overrides where configured")
    ocr_log: list[str] = []
    data = build_index_data(
        DOCUMENTS_DIR,
        settings.documents_config,
        ocr=ocr,
        ocr_log=ocr_log,
        write_audits=True,
    )
    if ocr_log:
        print(f"OCR / verified recovery on {len(ocr_log)} pages: {', '.join(ocr_log)}")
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