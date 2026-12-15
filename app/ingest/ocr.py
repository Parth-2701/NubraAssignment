from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pymupdf

OCR_DPI = 200
MIN_CONFIDENCE = 60.0
MIN_RASTER_PIXELS = 16
TEXT_MATCH_SHARE = 0.34
SCANNED_TEXT_WORDS = 20
SCANNED_OCR_WORDS = 40


@dataclass
class OcrLine:
    rect: pymupdf.Rect
    words: list[tuple[pymupdf.Rect, str]]
    confidence: float

    @property
    def text(self) -> str:
        return " ".join(word for _, word in self.words)


def tesseract_available() -> bool:
    return os.environ.get("OCR", "1") != "0" and shutil.which("tesseract") is not None


def run_tesseract(png: bytes) -> str:
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "tsv"],
        input=png,
        capture_output=True,
        check=False,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    return result.stdout.decode("utf-8", "ignore")


def ocr_pages(document: pymupdf.Document, page_indexes: list[int]) -> dict[int, list[OcrLine]]:
    images = {i: document[i].get_pixmap(dpi=OCR_DPI).tobytes("png") for i in page_indexes}
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        outputs = dict(zip(images, pool.map(run_tesseract, images.values())))
    return {i: parse_tsv(tsv) for i, tsv in outputs.items()}


def parse_tsv(tsv: str) -> list[OcrLine]:
    scale = 72 / OCR_DPI
    grouped: dict[tuple[str, str, str], list[tuple[pymupdf.Rect, str, float]]] = {}
    for row in tsv.splitlines()[1:]:
        cells = row.split("\t")
        if len(cells) < 12 or not cells[11].strip():
            continue
        left, top, width, height = (float(v) * scale for v in cells[6:10])
        rect = pymupdf.Rect(left, top, left + width, top + height)
        grouped.setdefault((cells[2], cells[3], cells[4]), []).append((rect, cells[11].strip(), float(cells[10])))
    lines = []
    for words in grouped.values():
        rect = pymupdf.Rect(words[0][0])
        for word_rect, _, _ in words[1:]:
            rect |= word_rect
        confidence = sum(conf for _, _, conf in words) / len(words)
        lines.append(OcrLine(rect, [(r, w) for r, w, _ in words], confidence))
    return lines


def raster_areas(page: pymupdf.Page) -> list[pymupdf.Rect]:
    return [
        pymupdf.Rect(info["bbox"])
        for info in page.get_image_info()
        if info["width"] >= MIN_RASTER_PIXELS and info["height"] >= MIN_RASTER_PIXELS
    ]


def inside_any(rect: pymupdf.Rect, areas: list[pymupdf.Rect]) -> bool:
    return any(abs(rect & area) > 0.5 * abs(rect) for area in areas)


def hidden_lines(page: pymupdf.Page, lines: list[OcrLine]) -> list[OcrLine]:
    text_words = [pymupdf.Rect(w[:4]) + (-2, -2, 2, 2) for w in page.get_text("words")]
    rasters = raster_areas(page)
    found = []
    for line in lines:
        alphabetic = [w for _, w in line.words if any(c.isalpha() for c in w)]
        if len(alphabetic) < 2 or line.confidence < MIN_CONFIDENCE or inside_any(line.rect, rasters):
            continue
        matched = sum(any(r.contains((rect.tl + rect.br) / 2) for r in text_words) for rect, _ in line.words)
        if matched / len(line.words) < TEXT_MATCH_SHARE:
            found.append(line)
    return found


def text_layer_lines(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((pymupdf.Rect(line["bbox"]), text))
    return lines


def merged_page_lines(page: pymupdf.Page, ocr: list[OcrLine]) -> list[str] | None:
    text_words = len(page.get_text().split())
    ocr_words = sum(len(line.words) for line in ocr)
    if text_words < SCANNED_TEXT_WORDS and ocr_words >= SCANNED_OCR_WORDS:
        return [line.text for line in sorted(ocr, key=lambda l: (l.rect.y0, l.rect.x0))]
    recovered = hidden_lines(page, ocr)
    if not recovered:
        return None
    combined = text_layer_lines(page) + [(line.rect, line.text) for line in recovered]
    combined.sort(key=lambda item: (round(item[0].y0 / 4), item[0].x0))
    return [text for _, text in combined]
