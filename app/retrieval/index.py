from __future__ import annotations

import json
import logging
import math
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.ingest.build import DOCUMENTS_DIR, PARSER_VERSION, build_index_data, compute_index_hash
from app.retrieval.embeddings import Embedder, load_or_build_vectors, passage_text
from app.retrieval.registry import DocMeta, load_registry, registry_from_dict
from app.retrieval.rerank import Reranker

log = logging.getLogger("compliance_planner.retrieval")

RRF_K = 60
RESULTS_PER_QUERY = 50
RERANK_CANDIDATES = 50
MAX_PER_DOCUMENT = 6
DENSE_SCENARIO_WEIGHT = 1.0
DENSE_QUERY_WEIGHT = 0.5
MIN_QUOTE_CHARS = 15
RECENT_MIN_RATIO = 0.45
STATUS_WEIGHTS = {"in_force": 1.0, "amended": 0.95, "uncertain": 0.6, "superseded": 0.45, "future": 0.0}
AUTHORITY_WEIGHTS = {1: 1.06, 2: 1.0, 3: 0.96, 4: 0.85}
COMPOUND_ID_RE = re.compile(r"[a-z0-9]+(?:[./][a-z0-9]+)+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with"
    " shall may any such which who whom".split()
)
TOKEN_EXPANSIONS = {
    "blackbox": ["black", "box"],
    "whitebox": ["white", "box"],
    "2fa": ["two", "factor", "authentication"],
    "mfa": ["two", "factor", "authentication"],
    "ops": ["ops", "order", "per", "second"],
    "tops": ["tops", "threshold", "order", "per", "second"],
    "ra": ["ra", "research", "analyst"],
    "ras": ["ra", "research", "analyst"],
    "tm": ["tm", "trading", "member", "broker"],
    "fintech": ["fintech", "algo", "provider", "vendor"],
    "startup": ["startup", "algo", "provider", "vendor"],
    "platform": ["platform", "algo", "provider", "vendor"],
    "vendor": ["vendor", "algo", "provider"],
    "bot": ["bot", "algo", "algorithm"],
    "bots": ["bot", "algo", "algorithm"],
    "automated": ["automated", "algo", "algorithm"],
    "automatic": ["automatic", "algo", "algorithm"],
    "automatically": ["automatically", "algo", "algorithm"],
    "strategy": ["strategy", "algo"],
    "strategies": ["strategy", "algo"],
    "user": ["user", "client", "investor"],
    "users": ["user", "client", "investor"],
    "customer": ["customer", "client", "investor"],
    "customers": ["customer", "client", "investor"],
    "subscriber": ["subscriber", "client", "investor"],
    "subscribers": ["subscriber", "client", "investor"],
    "broker": ["broker", "trading", "member"],
    "brokers": ["broker", "trading", "member"],
    "stockbroker": ["stockbroker", "broker", "trading", "member"],
    "python": ["python", "api", "algo"],
    "code": ["code", "algo", "logic"],
    "logout": ["logout", "log", "out"],
    "whitelist": ["whitelist", "whitelisted"],
    "ip": ["ip", "static"],
}


@dataclass
class Chunk:
    id: str
    document: str
    page: int
    text: str
    date: str = ""
    status: str = "in_force"
    issuer: str = ""
    title: str = ""
    extraction_method: str = "pdf_text"
    page_estimated: bool = False
    authority_tier: int = 3
    section_locator: str = ""
    char_start: int = 0
    char_end: int = 0


@dataclass
class RetrievalTrace:
    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    authority_ms: float = 0.0
    total_ms: float = 0.0
    candidates_considered: int = 0
    reranker_used: bool = False
    reranker_error: str = ""
    chunks: list[Chunk] = field(default_factory=list)


def stem(token: str) -> str:
    if token.isdigit():
        return token
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) >= 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 4 and token[-1] == token[-2] and token[-1] not in "aeiou":
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []
    for word in re.findall(r"[a-z0-9]+", lowered):
        if word in STOPWORDS:
            continue
        tokens.extend(stem(part) for part in TOKEN_EXPANSIONS.get(word, [word]))
    for compound in COMPOUND_ID_RE.findall(lowered):
        if len(compound) >= 3 and compound not in tokens:
            tokens.append(compound)
    return tokens


def normalize_for_match(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def add_ranking(fused: dict[int, float], ranked: list[int], weight: float, rrf_k: int = RRF_K) -> None:
    for rank, position in enumerate(ranked):
        fused[position] += weight / (rrf_k + rank + 1)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class Retriever:
    def __init__(
        self,
        data: dict[str, Any],
        registry: dict[str, DocMeta] | None = None,
        embedder: Embedder | None = None,
        vectors: np.ndarray | None = None,
        *,
        as_of_date: str = "",
        reranker: Reranker | None = None,
        reranker_status: str = "disabled",
        rrf_k: int = RRF_K,
        rerank_candidates: int = RERANK_CANDIDATES,
    ) -> None:
        self._registry = registry if registry is not None else registry_from_dict(data.get("registry", {}))
        self._as_of_date = as_of_date
        self._pages: dict[str, dict[int, str]] = {
            file: {int(number): text for number, text in pages.items()} for file, pages in data["pages"].items()
        }
        self._normalized_pages: dict[tuple[str, int], str] = {}
        self._chunks = [self._make_chunk(raw) for raw in data["chunks"]]
        self._by_id = {chunk.id: chunk for chunk in self._chunks}
        self._positions_by_document: dict[str, list[int]] = defaultdict(list)
        for position, chunk in enumerate(self._chunks):
            self._positions_by_document[chunk.document].append(position)
        self._bm25 = BM25Okapi([tokenize(chunk.text) or ["_"] for chunk in self._chunks]) if self._chunks else None
        self._embedder = embedder
        self._vectors = vectors
        self._reranker = reranker
        self._reranker_status = reranker_status
        self._rrf_k = rrf_k
        self._rerank_candidates = rerank_candidates
        self._parser_version = str(data.get("parser_version", PARSER_VERSION))
        raw_hashes = data.get("source_hashes") if isinstance(data.get("source_hashes"), dict) else {}
        self._index_hash = str(
            data.get("index_hash") or compute_index_hash(raw_hashes, data.get("chunks", []))
        )

    @classmethod
    def load(
        cls,
        path: Path,
        registry_path: Path | None = None,
        documents_dir: Path = DOCUMENTS_DIR,
        embedder: Embedder | None = None,
        as_of_date: str | None = None,
        reranker: Reranker | None = None,
        reranker_status: str = "disabled",
        rrf_k: int | None = None,
        rerank_candidates: int | None = None,
    ) -> "Retriever":
        settings = get_settings()
        if registry_path is None:
            registry_path = settings.documents_config
        effective_date = settings.as_of_date if as_of_date is None else as_of_date
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = build_index_data(documents_dir, registry_path)
        registry = load_registry(registry_path, documents_dir) if registry_path.exists() else None
        retriever = cls(
            data,
            registry,
            as_of_date=effective_date,
            reranker=reranker,
            reranker_status=reranker_status,
            rrf_k=settings.rrf_k if rrf_k is None else rrf_k,
            rerank_candidates=settings.rerank_candidates if rerank_candidates is None else rerank_candidates,
        )
        if embedder is not None:
            texts = [passage_text(c.title, c.text) for c in retriever.chunks]
            retriever.attach_dense(embedder, load_or_build_vectors(embedder, texts, path))
        return retriever

    def attach_dense(self, embedder: Embedder, vectors: np.ndarray) -> None:
        self._embedder = embedder
        self._vectors = vectors

    def attach_reranker(self, reranker: Reranker | None, status: str = "enabled") -> None:
        self._reranker = reranker
        self._reranker_status = status if reranker is not None else "disabled"

    @property
    def hybrid(self) -> bool:
        return self._embedder is not None and self._vectors is not None

    @property
    def reranker_status(self) -> str:
        return self._reranker_status

    @property
    def as_of_date(self) -> str:
        return self._as_of_date

    @property
    def index_hash(self) -> str:
        return self._index_hash

    @property
    def parser_version(self) -> str:
        return self._parser_version

    def effective_status(self, document: str) -> str:
        meta = self._registry.get(document)
        if meta is None:
            return "in_force"
        return meta.effective_status(self._as_of_date, self._registry)

    def _make_chunk(self, raw: dict[str, Any]) -> Chunk:
        meta = self._registry.get(raw["document"])
        eff_status = meta.effective_status(self._as_of_date, self._registry) if meta else "in_force"
        return Chunk(
            id=raw["id"],
            document=raw["document"],
            page=int(raw["page"]),
            text=raw["text"],
            date=meta.date if meta else "",
            status=eff_status,
            issuer=meta.issuer if meta else "",
            title=meta.title if meta else "",
            extraction_method=str(raw.get("extraction_method", "pdf_text")),
            page_estimated=bool(raw.get("page_estimated", False)),
            authority_tier=meta.authority_tier if meta else 3,
            section_locator=str(raw.get("section_locator", "")),
            char_start=int(raw.get("char_start", 0)),
            char_end=int(raw.get("char_end", 0)),
        )

    @property
    def registry(self) -> dict[str, DocMeta]:
        return self._registry

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def page_count(self, document: str) -> int:
        return len(self._pages.get(document, {}))

    def page_text(self, document: str, page: int) -> str:
        return self._pages.get(document, {}).get(page, "")

    def _scores(self, query: str) -> list[float]:
        tokens = list(dict.fromkeys(tokenize(query)))
        if not tokens or self._bm25 is None:
            return [0.0] * len(self._chunks)
        return list(self._bm25.get_scores(tokens))

    def search(self, queries: list[str], k: int) -> list[Chunk]:
        return self.search_with_trace(queries, k).chunks

    def search_with_trace(
        self,
        queries: list[str],
        k: int,
        *,
        mode: Literal["auto", "bm25", "dense", "hybrid"] = "auto",
        use_reranker: bool = True,
        use_authority: bool = True,
        rerank_pool: int | None = None,
        rrf_k: int | None = None,
    ) -> RetrievalTrace:
        t_start = time.perf_counter()
        trace = RetrievalTrace()
        clean_queries = [q for q in queries if q.strip()]
        if not clean_queries or not self._chunks:
            return trace

        effective_mode = ("hybrid" if self.hybrid else "bm25") if mode == "auto" else mode
        if effective_mode in ("dense", "hybrid") and not self.hybrid:
            effective_mode = "bm25"

        k_rrf = self._rrf_k if rrf_k is None else rrf_k
        pool_limit = max(k, self._rerank_candidates if rerank_pool is None else rerank_pool)
        fused: dict[int, float] = defaultdict(float)

        if effective_mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            for query in clean_queries:
                scores = self._scores(query)
                ranked = sorted((p for p, s in enumerate(scores) if s > 0), key=lambda p: -scores[p])
                add_ranking(fused, ranked[:RESULTS_PER_QUERY], 1.0, rrf_k=k_rrf)
            trace.bm25_ms = round((time.perf_counter() - t0) * 1000, 3)

        if effective_mode in ("dense", "hybrid") and self.hybrid:
            t0 = time.perf_counter()
            for index, ranked in enumerate(self._dense_rankings(clean_queries)):
                weight = 1.0 if effective_mode == "dense" else (DENSE_SCENARIO_WEIGHT if index == 0 else DENSE_QUERY_WEIGHT)
                add_ranking(fused, ranked, weight, rrf_k=k_rrf)
            trace.dense_ms = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        eligible_scores: dict[int, float] = {}
        for position, score in fused.items():
            eff_status = self.effective_status(self._chunks[position].document)
            if use_authority and eff_status == "future":
                continue
            eligible_scores[position] = score
        candidates = sorted(eligible_scores, key=lambda p: -eligible_scores[p])[:pool_limit]
        trace.candidates_considered = len(candidates)
        trace.rrf_ms = round((time.perf_counter() - t0) * 1000, 3)

        candidate_scores: dict[int, float] = {p: eligible_scores[p] for p in candidates}
        if use_reranker and self._reranker is not None and candidates:
            t0 = time.perf_counter()
            try:
                passages = [passage_text(self._chunks[p].title, self._chunks[p].text) for p in candidates]
                raw_scores = self._reranker.score(clean_queries[0], passages)
                max_rrf = max(candidate_scores.values()) or 1.0
                for pos, r_score in zip(candidates, raw_scores):
                    norm_rrf = candidate_scores[pos] / max_rrf
                    norm_rerank = _sigmoid(r_score)
                    candidate_scores[pos] = 0.65 * norm_rerank + 0.35 * norm_rrf
                trace.reranker_used = True
            except Exception as exc:
                trace.reranker_error = str(exc)
                log.warning("reranker scoring failed (%s); using RRF scores", exc)
            trace.rerank_ms = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        final_scores: dict[int, float] = {}
        for pos, score in candidate_scores.items():
            chunk = self._chunks[pos]
            if use_authority:
                eff_status = self.effective_status(chunk.document)
                status_w = STATUS_WEIGHTS.get(eff_status, 1.0)
                auth_w = AUTHORITY_WEIGHTS.get(chunk.authority_tier, 1.0)
                final_scores[pos] = score * status_w * auth_w
            else:
                final_scores[pos] = score

        results: list[Chunk] = []
        per_document: dict[str, int] = defaultdict(int)
        for position in sorted(
            final_scores,
            key=lambda p: (
                (self.effective_status(self._chunks[p].document) == "superseded") if use_authority else False,
                -final_scores[p],
            ),
        ):
            chunk = self._chunks[position]
            if per_document[chunk.document] >= MAX_PER_DOCUMENT:
                continue
            per_document[chunk.document] += 1
            results.append(chunk)
            if len(results) >= k:
                break
        trace.authority_ms = round((time.perf_counter() - t0) * 1000, 3)
        trace.total_ms = round((time.perf_counter() - t_start) * 1000, 3)
        trace.chunks = results
        return trace

    def _dense_rankings(self, queries: list[str]) -> list[list[int]]:
        similarities = self._embedder.queries(queries) @ self._vectors.T
        top = min(RESULTS_PER_QUERY, similarities.shape[1])
        rankings = []
        for row in similarities:
            best = np.argpartition(-row, top - 1)[:top]
            rankings.append([int(p) for p in best[np.argsort(-row[best])]])
        return rankings

    def best_chunk_in(self, document: str, query: str) -> Chunk | None:
        if self.effective_status(document) == "future":
            return None
        positions = self._positions_by_document.get(document, [])
        if not positions:
            return None
        scores = self._scores(query)
        best = max(positions, key=lambda p: scores[p])
        return self._chunks[best] if scores[best] > 0 else None

    def guidance_documents(self, newest: int = 3) -> list[str]:
        live = [
            meta
            for meta in self._registry.values()
            if self.effective_status(meta.file) in {"in_force", "amended"}
        ]
        recent = sorted(live, key=lambda meta: meta.date, reverse=True)[:newest]
        clarifying = [meta for meta in live if meta.kind in {"faq", "corrigendum"}]
        return list(dict.fromkeys(meta.file for meta in [*recent, *clarifying]))

    def search_in_documents(
        self, documents: list[str], queries: list[str], per_document: int, min_ratio: float = RECENT_MIN_RATIO
    ) -> list[Chunk]:
        best: dict[int, float] = {}
        for query in queries:
            if not query.strip():
                continue
            scores = self._scores(query)
            top = max(scores, default=0.0)
            if top <= 0:
                continue
            for document in documents:
                for position in self._positions_by_document.get(document, []):
                    ratio = scores[position] / top
                    if ratio >= min_ratio and ratio > best.get(position, 0.0):
                        best[position] = ratio
        selected: list[int] = []
        for document in documents:
            in_document = [p for p in best if self._chunks[p].document == document]
            selected.extend(sorted(in_document, key=lambda p: -best[p])[:per_document])
        return [self._chunks[p] for p in sorted(selected, key=lambda p: -best[p])]

    def expand_with_amendments(self, chunks: list[Chunk]) -> list[Chunk]:
        expanded: list[Chunk] = []
        seen: set[str] = set()
        for chunk in chunks:
            if chunk.id not in seen:
                expanded.append(chunk)
                seen.add(chunk.id)
            meta = self._registry.get(chunk.document)
            for newer in meta.newer_versions() if meta else []:
                if self.effective_status(newer) == "future":
                    continue
                match = self.best_chunk_in(newer, chunk.text)
                if match and match.id not in seen:
                    expanded.append(match)
                    seen.add(match.id)
        return expanded

    def _normalized_page(self, document: str, page: int) -> str:
        key = (document, page)
        if key not in self._normalized_pages:
            self._normalized_pages[key] = normalize_for_match(self.page_text(document, page))
        return self._normalized_pages[key]

    def _normalized_page_with_map(self, document: str, page: int) -> tuple[str, list[int]]:
        raw = self.page_text(document, page)
        norm_chars: list[str] = []
        idx_map: list[int] = []
        for idx, ch in enumerate(raw):
            for nch in unicodedata.normalize("NFKC", ch).casefold():
                if nch.isalnum():
                    norm_chars.append(nch)
                    idx_map.append(idx)
        return "".join(norm_chars), idx_map

    def quote_on_page(self, document: str, page: int, quote: str) -> bool:
        needle = normalize_for_match(quote)
        if len(needle) < MIN_QUOTE_CHARS:
            return False
        return needle in self._normalized_page(document, page)

    def extract_exact_quote(self, document: str, page: int, quote: str) -> str | None:
        needle = normalize_for_match(quote)
        if len(needle) < MIN_QUOTE_CHARS:
            return None
        norm, idx_map = self._normalized_page_with_map(document, page)
        pos = norm.find(needle)
        if pos == -1:
            return None
        raw = self.page_text(document, page)
        start = idx_map[pos]
        end = idx_map[pos + len(needle) - 1] + 1
        while end < len(raw) and raw[end] in ".;:,'\"”’)]":
            if raw[end] in ".;:,":
                end += 1
                break
            end += 1
        return " ".join(raw[start:end].split())

    def find_quote_pages(self, document: str, quote: str) -> list[int]:
        return [page for page in sorted(self._pages.get(document, {})) if self.quote_on_page(document, page, quote)]

    def find_quote_page(self, document: str, quote: str) -> int | None:
        pages = self.find_quote_pages(document, quote)
        return pages[0] if pages else None