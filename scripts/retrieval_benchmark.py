from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.retrieval.embeddings import make_embedder
from app.retrieval.index import Retriever


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recall(retriever: Retriever, scenarios: list[dict], queries: dict[str, list[str]], k: int) -> float:
    hits = total = 0
    for s in scenarios:
        found = retriever.expand_with_amendments(retriever.search([s["scenario"], *queries.get(s["id"], [])], k))
        pages = {(c.document, c.page) for c in found}
        for expected in s["expected_citations"]:
            total += 1
            hits += any(d == expected["document"] and abs(p - expected["page"]) <= 1 for d, p in pages)
    return hits / total


def main() -> None:
    p = argparse.ArgumentParser(description="Share of expected citation pages that retrieval finds: keyword vs hybrid.")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--queries", type=Path, default=Path("eval/search_queries.json"))
    args = p.parse_args()
    settings = get_settings()
    keyword = Retriever.load(settings.index_path)
    hybrid = Retriever.load(settings.index_path, embedder=make_embedder(settings))
    cached = json.loads(args.queries.read_text(encoding="utf-8")) if args.queries.exists() else {}
    sets = {"original": Path("eval/scenarios.jsonl"), "reworded": Path("eval/scenarios_reworded.jsonl")}
    print(f"{'set':10} {'queries':16} {'keyword':>8} {'hybrid':>8}")
    for name, path in sets.items():
        scenarios = load(path)
        for label, queries in (("scenario only", {}), ("+ model queries", cached.get(name, {}))):
            print(f"{name:10} {label:16} {recall(keyword, scenarios, queries, args.k):8.3f} {recall(hybrid, scenarios, queries, args.k):8.3f}")


if __name__ == "__main__":
    main()
