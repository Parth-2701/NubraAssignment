from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import docx
import pymupdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingest.ocr import merged_page_lines, ocr_pages

Page = tuple[int, str]

LIST_MARKER = re.compile(r"^(\d+(\.\d+)+\.?|\d+[.)]|\([a-z]{1,4}\)|[a-z]\)|[ivx]{1,5}\.)(\s|$)", re.IGNORECASE)
EDGE_LINES = 2
EARLIER_WORDING = re.compile(
    r"Prior to (?:its|the) (?:substitution|omission|amendment),?.{0,120}?read as under\s*[;:,]?.*?"
    r"(?=\s\d{1,3}\s+(?:Substituted|Inserted|Omitted|Words|Amended)\b|\Z)",
    re.DOTALL,
)
EARLIER_WORDING_MARK = "[earlier wording omitted]"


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


def parse_pdf(path: Path, ocr: bool = False, ocr_log: list[str] | None = None) -> list[Page]:
    with pymupdf.open(path) as document:
        with_images = [i for i, page in enumerate(document) if page.get_images()] if ocr else []
        ocr_lines = ocr_pages(document, with_images)
        pages_lines = []
        for index, page in enumerate(document):
            merged = merged_page_lines(page, ocr_lines[index]) if index in ocr_lines else None
            if merged is not None and ocr_log is not None:
                ocr_log.append(f"{path.name} p{index + 1}")
            raw = merged if merged is not None else page.get_text().splitlines()
            pages_lines.append([collapse_spaces(line) for line in raw])
    repeated = find_repeated_edges(pages_lines)
    return [
        (number, drop_earlier_wording(lines_to_text(strip_edges(lines, repeated))))
        for number, lines in enumerate(pages_lines, start=1)
    ]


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


def parse_docx(path: Path) -> list[Page]:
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
    return [(1, "\n\n".join(blocks))]


def parse_document(path: Path, ocr: bool = False, ocr_log: list[str] | None = None) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, ocr, ocr_log)
    if suffix == ".docx":
        return parse_docx(path)
    raise ValueError(f"unsupported document type: {path.name}")
