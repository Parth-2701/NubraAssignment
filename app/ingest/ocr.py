from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
import yaml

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


@dataclass
class OcrPageRecord:
    document: str
    page: int
    method: str
    engine: str
    confidence: float
    lines_recovered: int
    regions: list[list[float]] = field(default_factory=list)
    notes: str = ""


def tesseract_available() -> bool:
    return os.environ.get("OCR", "1") != "0" and shutil.which("tesseract") is not None


def tesseract_version() -> str:
    if not tesseract_available():
        return "unavailable"
    res = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=False)
    first = (res.stdout or res.stderr or "").splitlines()
    return first[0].strip() if first else "unknown"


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
    if not page_indexes:
        return {}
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


def merged_page_lines(
    page: pymupdf.Page,
    ocr: list[OcrLine],
    *,
    document_name: str = "",
    page_number: int = 0,
    audit: list[OcrPageRecord] | None = None,
) -> list[str] | None:
    text_words = len(page.get_text().split())
    ocr_words = sum(len(line.words) for line in ocr)
    if text_words < SCANNED_TEXT_WORDS and ocr_words >= SCANNED_OCR_WORDS:
        ordered = sorted(ocr, key=lambda l: (l.rect.y0, l.rect.x0))
        if audit is not None and ordered:
            mean_conf = sum(l.confidence for l in ordered) / len(ordered)
            audit.append(
                OcrPageRecord(
                    document=document_name,
                    page=page_number,
                    method="ocr",
                    engine="tesseract",
                    confidence=round(mean_conf, 2),
                    lines_recovered=len(ordered),
                    regions=[[round(l.rect.x0, 1), round(l.rect.y0, 1), round(l.rect.x1, 1), round(l.rect.y1, 1)] for l in ordered[:10]],
                    notes="full scanned page OCR replacement",
                )
            )
        return [line.text for line in ordered]
    recovered = hidden_lines(page, ocr)
    if not recovered:
        return None
    if audit is not None:
        mean_conf = sum(l.confidence for l in recovered) / len(recovered)
        audit.append(
            OcrPageRecord(
                document=document_name,
                page=page_number,
                method="ocr",
                engine="tesseract",
                confidence=round(mean_conf, 2),
                lines_recovered=len(recovered),
                regions=[[round(l.rect.x0, 1), round(l.rect.y0, 1), round(l.rect.x1, 1), round(l.rect.y1, 1)] for l in recovered],
                notes="shape-drawn line recovery",
            )
        )
    combined = text_layer_lines(page) + [(line.rect, line.text) for line in recovered]
    combined.sort(key=lambda item: (round(item[0].y0 / 4), item[0].x0))
    return [text for _, text in combined]


def load_ocr_overrides(path: Path | None) -> dict[str, dict[int, list[dict[str, str]]]]:
    if path is None or not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    docs = raw.get("documents", {}) if isinstance(raw, dict) else {}
    parsed: dict[str, dict[int, list[dict[str, str]]]] = {}
    for filename, entry in docs.items():
        pages = entry.get("pages", {}) if isinstance(entry, dict) else {}
        parsed[filename] = {
            int(p): [dict(item) for item in items if isinstance(item, dict)]
            for p, items in pages.items()
        }
    return parsed


def apply_ocr_page_override(
    raw_text: str,
    overrides: list[dict[str, str]],
) -> tuple[str, list[str]]:
    updated = raw_text
    applied_clauses: list[str] = []
    norm_raw = " ".join(raw_text.split())
    for item in overrides:
        find = item.get("find", "")
        replace = item.get("replace", "")
        clause = item.get("clause", "")
        if not find or not replace:
            continue
        if find in updated:
            updated = updated.replace(find, replace, 1)
            applied_clauses.append(clause)
        else:
            norm_find = " ".join(find.split())
            if norm_find and norm_find in norm_raw:
                import re
                pattern = r"\s+".join(re.escape(part) for part in find.split())
                new_text, count = re.subn(pattern, replace, updated, count=1)
                if count:
                    updated = new_text
                    applied_clauses.append(clause)
    return updated, applied_clauses