# Keyword (BM25) vs hybrid (BM25 + bge-base embeddings) retrieval

## 1. Retrieval only: share of expected citation pages found (k = 20)

Reproduce with `python scripts/retrieval_benchmark.py` (no API keys needed).

| set | queries | keyword | hybrid |
|---|---|---|---|
| original (26) | scenario only | 0.789 | **0.846** |
| original (26) | + model queries (real pipeline) | **0.837** | 0.821 |
| reworded (26) | scenario only | 0.699 | **0.748** |
| reworded (26) | + model queries (real pipeline) | 0.772 | **0.821** |

These figures are after the OCR repair of docs 03/10 and the footnote clean-up. Before those fixes they were 0.740 / 0.846, 0.821 / 0.829, 0.642 / 0.683 and 0.740 / 0.797. The recovered text helps both methods. Hybrid keeps a clear lead on reworded scenarios (+0.05) and is slightly behind on the original scenarios with model queries (−0.016).

`eval/scenarios_reworded.jsonl` has the same 26 scenarios rewritten in plain business English, avoiding the regulators' terms. It stands in for hidden tests. The expected answers are unchanged.

We tried several settings:
- **Embedding models.** bge-small reached only 0.756 on the reworded set, against 0.797 for bge-base. Gemini `gemini-embedding-001` was blocked by free-tier rate limits.
- **Fusion weights.** The scenario's dense ranking has weight 1 and each model query's dense ranking has weight 0.5. Neighbouring settings scored within ±0.01.

## 2. End to end on the reworded set (same process, same decompose output, judge Gemini 3.1 Flash-Lite)

Gemini's free daily quota ran out partway through the hybrid run, so only scenarios s01–s14 have results for both versions.

| paired s01–s14 | keyword | hybrid |
|---|---|---|
| quality | 0.645 | **0.673** |
| key-point coverage | 0.530 | **0.583** |
| citation recall | 0.535 | **0.555** |
| hallucination | 1/77 (1.3 %) | **0/87 (0 %)** |
| cost / answer | $0.00192 | $0.00204 |
| per scenario | | better 9, worse 4, tie 1 |

Decision: hybrid is on by default (`EMBEDDING_MODEL=BAAI/bge-base-en-v1.5`). Set it to `none` for keyword search only.
