from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
SENTENCE_END = re.compile(r"(?<=[.;:?!])\s+")


@dataclass
class RawChunk:
    id: str
    document: str
    page: int
    text: str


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


def chunk_page_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks: list[str] = []
    current = ""
    fresh = False
    for unit in split_units(text, size):
        if current and fresh and len(current) + 1 + len(unit) > size:
            chunks.append(current)
            current = overlap_tail(current, overlap)
            fresh = False
        current = f"{current}\n{unit}".strip()
        fresh = True
    if current and fresh:
        chunks.append(current)
    return chunks


def doc_number(file: str) -> str:
    return file[:2]


def chunk_document(file: str, pages: list[tuple[int, str]]) -> list[RawChunk]:
    chunks: list[RawChunk] = []
    number = doc_number(file)
    for page, text in pages:
        for n, chunk_text in enumerate(chunk_page_text(text), start=1):
            chunks.append(RawChunk(id=f"{number}-p{page}-c{n}", document=file, page=page, text=chunk_text))
    return chunks
