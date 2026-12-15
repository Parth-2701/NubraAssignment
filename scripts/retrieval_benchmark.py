from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from app.config import get_settings
from app.retrieval.embeddings import make_embedder
from app.retrieval.index import Chunk, Retriever
from app.retrieval.rerank import LocalCrossEncoderReranker


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def matches_expected(chunk: Chunk, expected: dict[str, Any], tol: int = 1) -> bool:
    return chunk.document == expected["document"] and abs(chunk.page - int(expected["page"])) <= tol


def dcg(rels: list[int], k: int) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(rels[:k]) if rel > 0)


def evaluate_config(
    retriever: Retriever,
    scenarios: list[dict[str, Any]],
    queries_map: dict[str, list[str]],
    *,
    mode: Literal["bm25", "dense", "hybrid"],
    use_reranker: bool,
    use_authority: bool,
    expand_amendments: bool,
    rerank_pool: int = 50,
    k: int = 20,
) -> dict[str, Any]:
    r5 = r10 = r20 = exact20 = doc20 = total_cites = 0
    mrr_sum = ndcg_sum = 0.0
    amended_hits = amended_total = 0
    misses: list[dict[str, Any]] = []
    timings = {"bm25_ms": 0.0, "dense_ms": 0.0, "rrf_ms": 0.0, "rerank_ms": 0.0, "authority_ms": 0.0, "total_ms": 0.0}

    for s in scenarios:
        qlist = [s["scenario"], *queries_map.get(s["id"], [])]
        trace = retriever.search_with_trace(
            qlist,
            k=k,
            mode=mode,
            use_reranker=use_reranker,
            use_authority=use_authority,
            rerank_pool=rerank_pool,
        )
        ranked = trace.chunks
        expanded = retriever.expand_with_amendments(ranked) if expand_amendments else ranked
        timings["bm25_ms"] += trace.bm25_ms
        timings["dense_ms"] += trace.dense_ms
        timings["rrf_ms"] += trace.rrf_ms
        timings["rerank_ms"] += trace.rerank_ms
        timings["authority_ms"] += trace.authority_ms
        timings["total_ms"] += trace.total_ms

        expected_cites = s.get("expected_citations", [])
        if not expected_cites:
            continue

        # MRR & nDCG@10 per scenario over expected citations
        rels = [1 if any(matches_expected(c, exp) for exp in expected_cites) else 0 for c in ranked[:10]]
        ideal_rels = [1] * min(10, len(expected_cites))
        idcg = dcg(ideal_rels, 10)
        ndcg_sum += (dcg(rels, 10) / idcg) if idcg > 0 else 0.0

        first_hit_rank = next((idx + 1 for idx, rel in enumerate(rels) if rel), None)
        if first_hit_rank is None:
            first_hit_rank = next(
                (idx + 1 for idx, c in enumerate(ranked[10:k], start=11) if any(matches_expected(c, exp) for exp in expected_cites)),
                None,
            )
        if first_hit_rank is not None:
            mrr_sum += 1.0 / first_hit_rank

        for exp in expected_cites:
            total_cites += 1
            hit5 = any(matches_expected(c, exp) for c in ranked[:5])
            hit10 = any(matches_expected(c, exp) for c in ranked[:10])
            hit20 = any(matches_expected(c, exp) for c in expanded)
            ex20 = any(c.document == exp["document"] and c.page == int(exp["page"]) for c in expanded)
            dhit20 = any(c.document == exp["document"] for c in expanded)
            r5 += int(hit5)
            r10 += int(hit10)
            r20 += int(hit20)
            exact20 += int(ex20)
            doc20 += int(dhit20)
            if not hit20:
                misses.append(
                    {
                        "scenario_id": s["id"],
                        "expected": f"{exp['document']} p.{exp['page']}",
                        "top3": [f"{c.document} p.{c.page}" for c in expanded[:3]],
                    }
                )

        if s.get("category") == "amended":
            amended_total += 1
            must_not = set(s.get("must_not_cite_as_current", []))
            exp_docs = {e["document"] for e in expected_cites}
            doc_ranks = {}
            for idx, c in enumerate(expanded):
                doc_ranks.setdefault(c.document, idx)
            current_present = bool(exp_docs & set(doc_ranks))
            beats_old = all(
                min((doc_ranks[d] for d in exp_docs if d in doc_ranks), default=999)
                < doc_ranks.get(old, 999)
                for old in must_not
            )
            if current_present and beats_old:
                amended_hits += 1

    n = max(1, len(scenarios))
    return {
        "scenarios": len(scenarios),
        "expected_citations": total_cites,
        "recall_at_5": round(r5 / total_cites, 4) if total_cites else 0.0,
        "recall_at_10": round(r10 / total_cites, 4) if total_cites else 0.0,
        "recall_at_20": round(r20 / total_cites, 4) if total_cites else 0.0,
        "exact_page_recall_at_20": round(exact20 / total_cites, 4) if total_cites else 0.0,
        "required_doc_recall_at_20": round(doc20 / total_cites, 4) if total_cites else 0.0,
        "mrr": round(mrr_sum / n, 4),
        "ndcg_at_10": round(ndcg_sum / n, 4),
        "supersession_current_recall_at_20": round(amended_hits / amended_total, 4) if amended_total else 1.0,
        "avg_latency_ms": {key: round(val / n, 2) for key, val in timings.items()},
        "misses_count": len(misses),
        "sample_misses": misses[:15],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Retrieval & Reranker Ablation Benchmark",
        "",
        f"Generated: {report['generated_at']}",
        f"Embedding model: `{report['embedding_model']}` | Reranker model: `{report['reranker_model']}` | Candidate pool: `{report['rerank_pool']}` | k: `{report['k']}`",
        "",
    ]
    for dataset_name, rows in report["results"].items():
        lines.extend([
            f"## Dataset: `{dataset_name}`",
            "",
            "| Config | R@5 | R@10 | R@20 | Exact p@20 | Doc R@20 | MRR | nDCG@10 | Amended OK | Avg ms (rerank / total) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cfg_name, m in rows.items():
            lat = m["avg_latency_ms"]
            lines.append(
                f"| `{cfg_name}` | {m['recall_at_5']:.3f} | {m['recall_at_10']:.3f} | {m['recall_at_20']:.3f} | "
                f"{m['exact_page_recall_at_20']:.3f} | {m['required_doc_recall_at_20']:.3f} | "
                f"{m['mrr']:.3f} | {m['ndcg_at_10']:.3f} | {m['supersession_current_recall_at_20']:.3f} | "
                f"{lat['rerank_ms']:.1f} / {lat['total_ms']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="5-way retrieval & local cross-encoder reranker ablation benchmark.")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--rerank-pool", type=int, default=50)
    p.add_argument("--reranker-model", type=str, default="")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--queries", type=Path, default=Path("eval/search_queries.json"))
    p.add_argument("--out", type=Path, default=Path("reports/retrieval_benchmark"))
    args = p.parse_args()

    settings = get_settings()
    reranker_name = args.reranker_model or settings.reranker_model
    embedder = make_embedder(settings)
    reranker = None
    if not args.no_rerank and reranker_name and reranker_name.lower() != "none":
        reranker = LocalCrossEncoderReranker(reranker_name, settings.embedding_cache_dir)

    retriever = Retriever.load(
        settings.index_path,
        embedder=embedder,
        reranker=reranker,
        reranker_status="enabled" if reranker else "disabled",
    )
    cached_queries = json.loads(args.queries.read_text(encoding="utf-8")) if args.queries.exists() else {}
    datasets = {
        "original_scenario_only": (load_jsonl(Path("eval/scenarios.jsonl")), {}),
        "original_with_queries": (load_jsonl(Path("eval/scenarios.jsonl")), cached_queries.get("original", {})),
        "reworded_scenario_only": (load_jsonl(Path("eval/scenarios_reworded.jsonl")), {}),
        "reworded_with_queries": (load_jsonl(Path("eval/scenarios_reworded.jsonl")), cached_queries.get("reworded", {})),
    }

    configs: list[tuple[str, Literal["bm25", "dense", "hybrid"], bool, bool, bool]] = [
        ("bm25_only", "bm25", False, False, False),
        ("dense_only", "dense", False, False, False),
        ("hybrid_rrf", "hybrid", False, False, False),
        ("hybrid_rrf_authority", "hybrid", False, True, True),
    ]
    if reranker is not None:
        configs.extend([
            ("hybrid_rrf_reranker", "hybrid", True, False, False),
            ("hybrid_rrf_reranker_authority", "hybrid", True, True, True),
        ])

    results: dict[str, dict[str, Any]] = {}
    for ds_name, (scenarios, qmap) in datasets.items():
        results[ds_name] = {}
        for cfg_name, mode, use_rr, use_auth, expand_am in configs:
            results[ds_name][cfg_name] = evaluate_config(
                retriever,
                scenarios,
                qmap,
                mode=mode,
                use_reranker=use_rr,
                use_authority=use_auth,
                expand_amendments=expand_am,
                rerank_pool=args.rerank_pool,
                k=args.k,
            )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": settings.embedding_model,
        "reranker_model": reranker_name if reranker is not None else "disabled",
        "rerank_pool": args.rerank_pool,
        "k": args.k,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()