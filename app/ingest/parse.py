from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingest.ocr import (
    OcrPageRecord,
    apply_ocr_page_override,
    load_ocr_overrides,
    merged_page_lines,
    ocr_pages,
)

Page = tuple[int, str]

LIST_MARKER = re.compile(r"^(\d+(\.\d+)+\.?|\d+[.)]|\([a-z]{1,4}\)|[a-z]\)|[ivx]{1,5}\.)(\s|$)", re.IGNORECASE)
EDGE_LINES = 2
EARLIER_WORDING = re.compile(
    r"Prior to (?:(?:its|the)\s+)?(?:substitution|omission|amendment),?.{0,120}?read as under\s*[;:,]?.*?"
    r"(?=\s\d{1,3}\s+(?:Substituted|Inserted|Omitted|Words|Amended)\b|\Z)",
    re.DOTALL,
)
EARLIER_WORDING_MARK = "[earlier wording omitted]"


@dataclass
class RedlineSpan:
    document: str
    page: int
    deleted_text: str
    reason: str = "strikethrough_geometry"
    confidence: float = 1.0


@dataclass
class ParsedPage:
    page: int
    text: str
    raw_text: str
    extraction_method: str = "pdf_text"
    page_estimated: bool = False
    section_locator: str = ""
    stripped_earlier_wording: int = 0


def collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def edge_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def find_repeated_edges(pages_lines: list[list[str]]) -> set[str]:
    if len(pages_lines) < 3:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        edges = [line for line in lines if line]
        counts.update({edge_key(line) for line in edges[:EDGE_LINES] + edges[-EDGE_LINES:]})
    threshold = max(3, len(pages_lines) // 2)
    return {key for key, count in counts.items() if count >= threshold}


def strip_edges(lines: list[str], repeated: set[str]) -> list[str]:
    kept = list(lines)
    for _ in range(EDGE_LINES):
        while kept and not kept[0]:
            kept.pop(0)
        if kept and edge_key(kept[0]) in repeated:
            kept.pop(0)
    for _ in range(EDGE_LINES):
        while kept and not kept[-1]:
            kept.pop()
        if kept and edge_key(kept[-1]) in repeated:
            kept.pop()
    return kept


def join_line(paragraph: str, line: str) -> str:
    if not paragraph:
        return line
    if re.search(r"[A-Za-z]-$", paragraph) and line[:1].islower():
        return paragraph[:-1] + line
    return f"{paragraph} {line}"


def lines_to_text(lines: list[str]) -> str:
    paragraphs: list[str] = []
    current = ""
    for line in lines:
        if not line or LIST_MARKER.match(line):
            if current:
                paragraphs.append(current)
            current = line
            continue
        current = join_line(current, line)
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


def drop_earlier_wording(text: str) -> str:
    return EARLIER_WORDING.sub(EARLIER_WORDING_MARK, text)


def count_earlier_wording(text: str) -> int:
    return len(EARLIER_WORDING.findall(text))


def _horizontal_segments(page: pymupdf.Page) -> list[tuple[float, float, float]]:
    segments: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect and rect.height <= 2.5 and rect.width >= 3.0:
            segments.append((0.5 * (rect.y0 + rect.y1), rect.x0, rect.x1))
    return segments


def strip_strikethrough_lines(
    page: pymupdf.Page,
    *,
    document_name: str = "",
    page_number: int = 0,
) -> tuple[list[str], list[RedlineSpan]]:
    segments = _horizontal_segments(page)
    if not segments:
        return page.get_text().splitlines(), []

    kept_lines: list[str] = []
    redlines: list[RedlineSpan] = []
    rawdict = page.get_text("rawdict")
    for block in rawdict.get("blocks", []):
        for line in block.get("lines", []):
            kept_chars: list[str] = []
            deleted_chars: list[str] = []
            for span in line.get("spans", []):
                sy0, sy1 = span["bbox"][1], span["bbox"][3]
                sh = max(1.0, sy1 - sy0)
                mid_segs = [seg for seg in segments if 0.35 <= (seg[0] - sy0) / sh <= 0.68]
                for ch in span.get("chars", []):
                    cx = 0.5 * (ch["bbox"][0] + ch["bbox"][2])
                    if mid_segs and any(seg[1] - 0.5 <= cx <= seg[2] + 0.5 for seg in mid_segs):
                        deleted_chars.append(ch["c"])
                    else:
                        kept_chars.append(ch["c"])
            kept_str = "".join(kept_chars).strip()
            deleted_str = "".join(deleted_chars).strip()
            if deleted_str:
                redlines.append(RedlineSpan(document=document_name, page=page_number, deleted_text=deleted_str))
            if kept_str:
                kept_lines.append(kept_str)
    if not redlines:
        return page.get_text().splitlines(), []
    return kept_lines, redlines


def parse_pdf_detailed(
    path: Path,
    ocr: bool = False,
    ocr_log: list[str] | None = None,
    *,
    ocr_audit: list[OcrPageRecord] | None = None,
    redline_audit: list[RedlineSpan] | None = None,
    ocr_overrides: dict[int, list[dict[str, str]]] | None = None,
) -> list[ParsedPage]:
    with pymupdf.open(path) as document:
        with_images = [i for i, page in enumerate(document) if page.get_images()] if ocr else []
        ocr_lines = ocr_pages(document, with_images)
        pages_lines: list[list[str]] = []
        raw_texts: list[str] = []
        methods: list[str] = []

        for index, page in enumerate(document):
            pno = index + 1
            raw_text = page.get_text()
            raw_texts.append(raw_text)
            merged = (
                merged_page_lines(page, ocr_lines[index], document_name=path.name, page_number=pno, audit=ocr_audit)
                if index in ocr_lines
                else None
            )
            method = "pdf_text"
            if merged is not None:
                method = "ocr"
                if ocr_log is not None:
                    ocr_log.append(f"{path.name} p{pno}")
                raw_lines = merged
            else:
                stripped_lines, redlines = strip_strikethrough_lines(page, document_name=path.name, page_number=pno)
                if redlines and redline_audit is not None:
                    redline_audit.extend(redlines)
                raw_lines = stripped_lines

            if ocr_overrides and pno in ocr_overrides:
                joined_before = "\n".join(raw_lines)
                patched, applied_clauses = apply_ocr_page_override(joined_before, ocr_overrides[pno])
                if applied_clauses:
                    raw_lines = patched.splitlines()
                    method = "ocr_verified"
                    if ocr_log is not None and f"{path.name} p{pno}" not in ocr_log:
                        ocr_log.append(f"{path.name} p{pno} (verified)")
                    if ocr_audit is not None:
                        ocr_audit.append(
                            OcrPageRecord(
                                document=path.name,
                                page=pno,
                                method="ocr_verified",
                                engine="audited_override",
                                confidence=100.0,
                                lines_recovered=len(applied_clauses),
                                notes=f"clauses: {', '.join(applied_clauses)}",
                            )
                        )

            pages_lines.append([collapse_spaces(line) for line in raw_lines])
            methods.append(method)

    repeated = find_repeated_edges(pages_lines)
    parsed: list[ParsedPage] = []
    for number, (lines, raw_text, method) in enumerate(zip(pages_lines, raw_texts, methods), start=1):
        joined = lines_to_text(strip_edges(lines, repeated))
        stripped_count = count_earlier_wording(joined)
        clean = drop_earlier_wording(joined)
        parsed.append(
            ParsedPage(
                page=number,
                text=clean,
                raw_text=raw_text,
                extraction_method=method,
                page_estimated=False,
                stripped_earlier_wording=stripped_count,
            )
        )
    return parsed


def parse_pdf(path: Path, ocr: bool = False, ocr_log: list[str] | None = None) -> list[Page]:
    return [(p.page, p.text) for p in parse_pdf_detailed(path, ocr=ocr, ocr_log=ocr_log)]


def table_rows(table: Table) -> list[str]:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = collapse_spaces(cell.text)
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def parse_docx_detailed(path: Path) -> list[ParsedPage]:
    document = docx.Document(str(path))
    blocks: list[str] = []
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = collapse_spaces(Paragraph(element, document).text)
            if text:
                blocks.append(text)
        elif tag == "tbl":
            blocks.extend(table_rows(Table(element, document)))
    full = "\n\n".join(blocks)
    return [
        ParsedPage(
            page=1,
            text=full,
            raw_text=full,
            extraction_method="docx",
            page_estimated=True,
            section_locator=f"blocks 1-{len(blocks)}",
        )
    ]


def parse_docx(path: Path) -> list[Page]:
    return [(p.page, p.text) for p in parse_docx_detailed(path)]


def parse_document_detailed(
    path: Path,
    ocr: bool = False,
    ocr_log: list[str] | None = None,
    *,
    ocr_audit: list[OcrPageRecord] | None = None,
    redline_audit: list[RedlineSpan] | None = None,
    ocr_overrides: dict[int, list[dict[str, str]]] | None = None,
) -> list[ParsedPage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf_detailed(
            path,
            ocr=ocr,
            ocr_log=ocr_log,
            ocr_audit=ocr_audit,
            redline_audit=redline_audit,
            ocr_overrides=ocr_overrides,
        )
    if suffix == ".docx":
        return parse_docx_detailed(path)
    raise ValueError(f"unsupported document type: {path.name}")


def parse_document(path: Path, ocr: bool = False, ocr_log: list[str] | None = None) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr, ocr_log)
    if suffix == ".docx":
        return parse_docx(path)
    raise ValueError(f"unsupported document type: {path.name}")