from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.ingest.parse import ParsedPage

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
SENTENCE_END = re.compile(r"(?<=[.;:?!])\s+")
CLAUSE_HEAD = re.compile(r"^(\d+(?:\.\d+)+\.?|[A-Z]\.\d+)")


@dataclass
class RawChunk:
    id: str
    document: str
    page: int
    text: str
    extraction_method: str = "pdf_text"
    page_estimated: bool = False
    section_locator: str = ""
    page_hash: str = ""
    char_start: int = 0
    char_end: int = 0


def split_long(text: str, size: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > size:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_units(text: str, size: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        for sentence in SENTENCE_END.split(paragraph):
            units.extend(split_long(sentence, size) if len(sentence) > size else [sentence])
    return units


def overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space >= 0 else tail


def chunk_page_text_with_offsets(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[tuple[str, int, int]]:
    chunks: list[tuple[str, int, int]] = []
    current = ""
    fresh = False
    cursor = 0
    chunk_start = 0

    def _locate(snippet: str, from_pos: int) -> int:
        if not text:
            return 0
        key = snippet.strip().splitlines()[0][:30] if snippet.strip() else ""
        if key:
            found = text.find(key, max(0, from_pos))
            if found != -1:
                return found
            found = text.find(key)
            if found != -1:
                return found
        return min(max(0, from_pos), max(0, len(text) - 1))

    for unit in split_units(text, size):
        if current and fresh and len(current) + 1 + len(unit) > size:
            end = min(len(text), max(chunk_start + 1, chunk_start + len(current))) if text else 0
            chunks.append((current, chunk_start, end))
            cursor = end
            tail = overlap_tail(current, overlap)
            current = tail
            fresh = False
            chunk_start = max(0, end - len(tail)) if tail else _locate(unit, cursor)
        if not current and not fresh:
            chunk_start = _locate(unit, cursor)
        current = f"{current}\n{unit}".strip()
        fresh = True
    if current and fresh:
        if chunk_start >= len(text) and text:
            chunk_start = max(0, len(text) - len(current))
        end = min(len(text), max(chunk_start + 1, chunk_start + len(current))) if text else 0
        chunks.append((current, chunk_start, end))
    return chunks


def chunk_page_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    return [chunk_text for chunk_text, _, _ in chunk_page_text_with_offsets(text, size=size, overlap=overlap)]


def doc_number(file: str) -> str:
    return file[:2]


def _locator_for(chunk_text: str, fallback: str) -> str:
    m = CLAUSE_HEAD.match(chunk_text.strip())
    if m:
        return f"clause {m.group(1)}"
    return fallback


def chunk_document(file: str, pages: list[tuple[int, str]]) -> list[RawChunk]:
    chunks: list[RawChunk] = []
    number = doc_number(file)
    default_method = "docx" if file.lower().endswith(".docx") else "pdf_text"
    default_est = file.lower().endswith(".docx")
    for page, text in pages:
        p_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        for n, (chunk_text, c_start, c_end) in enumerate(chunk_page_text_with_offsets(text), start=1):
            chunks.append(
                RawChunk(
                    id=f"{number}-p{page}-c{n}",
                    document=file,
                    page=page,
                    text=chunk_text,
                    extraction_method=default_method,
                    page_estimated=default_est,
                    section_locator=_locator_for(chunk_text, f"page {page}"),
                    page_hash=p_hash,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
    return chunks


def chunk_parsed_document(file: str, pages: list[ParsedPage]) -> list[RawChunk]:
    chunks: list[RawChunk] = []
    number = doc_number(file)
    for page_obj in pages:
        p_hash = hashlib.sha256(page_obj.text.encode("utf-8")).hexdigest()[:12]
        fallback_loc = page_obj.section_locator or f"page {page_obj.page}"
        for n, (chunk_text, c_start, c_end) in enumerate(chunk_page_text_with_offsets(page_obj.text), start=1):
            chunks.append(
                RawChunk(
                    id=f"{number}-p{page_obj.page}-c{n}",
                    document=file,
                    page=page_obj.page,
                    text=chunk_text,
                    extraction_method=page_obj.extraction_method,
                    page_estimated=page_obj.page_estimated,
                    section_locator=_locator_for(chunk_text, fallback_loc),
                    page_hash=p_hash,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
    return chunks