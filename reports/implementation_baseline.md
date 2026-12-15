# Phase 0 — Implementation Baseline & Gap Inventory

**Generated:** 2026-12-15  
**Git HEAD:** `fe114f8` (1 commit; user will commit per phase manually)  
**Paid API spend in Phase 0:** `$0.00`  

---

## 1. Environment & Dependency Baseline

| Check | Result | Notes |
|---|---|---|
| Virtual environment | `.venv` created (`Python 3.14.5`) | Ignored via `.gitignore` |
| Dependencies | `requirements.txt` + `app` (`-e .`) + `client[dev]` installed | All pinned packages installed cleanly |
| `pytest -q` (`tests/`) | **91 passed, 1 skipped** (49.95s) | Skipped: `test_ocr_recovers_text_drawn_as_shapes_in_doc_03` (`tesseract` not on Windows PATH; present in Docker) |
| `pytest -q client/tests` | **28 passed** (1.14s) | Uses `httpx.MockTransport`; zero network calls |
| `build-index` (host, no OCR) | `16` docs, `598` pages, `1,966` chunks; `BAAI/bge-base-en-v1.5` embedded (`369s`) | Cached under `data/` (gitignored) |

---

## 2. Retrieval Benchmark Baseline (`scripts/retrieval_benchmark.py`, host without OCR)

| Scenario Set | Queries | Keyword (BM25) | Hybrid (BM25 + `bge-base`) |
|---|---|---:|---:|
| Original (`26`) | scenario only | `0.772` | `0.846` |
| Original (`26`) | + model queries | `0.821` | `0.829` |
| Reworded (`26`) | scenario only | `0.707` | `0.732` |
| Reworded (`26`) | + model queries | `0.740` | `0.837` |

*(Note: Host index ran without Tesseract OCR on Doc 03 / Doc 10; `reports/hybrid_retrieval.md` with OCR recorded `0.789 / 0.846`, `0.837 / 0.821`, `0.699 / 0.748`, `0.772 / 0.821`.)*

---

## 3. Evaluation Dataset Audit (`eval/scenarios.jsonl`)

- **Total scenarios:** `26`
  - `plan`: `11`
  - `not_allowed`: `6` (meets `>= 3`)
  - `unsettled`: `5` (meets `>= 3`)
  - `amended`: `4` (meets `>= 2`)
- **Key points per scenario:** all `26` have `3–6` key points (`0` violations).
- **Category invariants:** all `not_allowed` have `expected_not_allowed`, all `unsettled` have `expected_open_questions`, all `amended` have `must_not_cite_as_current`, and `0` `expected_citations` cite a forbidden `must_not_cite_as_current` document.
- **Expected citations verified:** `123 / 123` expected quotes matched exact normalized text on the exact cited PDF/DOCX page (`0` missing).

---

## 4. Existing Checked-In Evaluation Baseline (Preserved, Not Re-Run With Paid Keys)

From `reports/eval_before.json`, `reports/optimize.csv`, and `reports/eval.json`:

| Run | Models (`decompose` / `draft` / `verify`) | Scenarios | Quality | Accuracy | Citation Recall | Hallucination | Cost/Answer |
|---|---|---:|---:|---:|---:|---:|---:|
| Pipeline v1 (`eval_before.json`) | `gemini-flash-lite` × 3 | 26 | `0.5746` | `0.4333` | `0.3474` | `6.12%` | `$0.001171` |
| Optimizer winner (`optimize.csv` row 8) | `groq-gpt-oss-20b` / `gemini-31-flash-lite` / `gemini-flash-lite` | 26 | `0.6952` | `0.5936` | `0.4571` | `0.61%` | `$0.001800` |
| Independent `evaluate` (`eval.json`) | `groq-gpt-oss-20b` / `gemini-31-flash-lite` / `gemini-flash-lite` | 26 | `0.6174` | `0.5006` | `0.4391` | `1.32%` | `$0.001734` |

Per-category breakdown in `reports/eval.json`:
- `plan` (`n=11`): `quality=0.653`, `key_points=0.520`, `citation_recall=0.406`
- `not_allowed` (`n=6`): `quality=0.645`, `key_points=0.542`, `citation_recall=0.492`
- `unsettled` (`n=5`): `quality=0.532`, `key_points=0.500`, `citation_recall=0.350`
- `amended` (`n=4`): `quality=0.586`, `key_points=0.388`, `citation_recall=0.562`

Worst scenarios in `reports/eval.json`: `s05` (`0.10`, 0 claims kept after 1 dropped), `s12` (`0.2625`), `s16` (`0.29`), `s02` (`0.3417`, 3 claims dropped), `s10` (`0.40`), `s06` (`0.425`).

---

## 5. Gaps Scheduled for Phases 1–7 (per `FIXES.md`)

1. **Global `$5.00` SQLite ledger & sub-budgets (`Phase 1`):** Replace `TOTAL_BUDGET_USD=10` default and in-process `ledger.json` with `GLOBAL_HARD_CAP_USD=5.00`, SQLite WAL `BEGIN IMMEDIATE` reservations across processes, conservative ambiguous-timeout settlement, and operation sub-budgets (`optimizer <= $2.75`, `eval <= $1.25`, `real_load <= $0.50`).
2. **Adapters, error taxonomy & idempotency (`Phase 1`):** Formalize `ModelAdapter` / `ModelResponse`, separate permanent auth/config errors (`401/403/404`) from `CircuitBreaker`, add `413` context compaction, add `Idempotency-Key` (`409` conflict) + `X-Request-ID` + `422` validation consistency in server and client.
3. **Document fidelity & authority (`Phase 2`):** Strip Doc 16 struck-through/deleted spans, emit OCR/redline/ingestion audit reports, add DOCX pseudo-page provenance, and enforce `AS_OF_DATE` + `authority_order`.
4. **Retrieval & local reranker (`Phase 3`):** Add optional local cross-encoder reranker (`RERANKER_ENABLED`), preserve literal legal terms, and run full 5-way ablation benchmark (`Recall@5/10/20`, `MRR`, `nDCG@10`).
5. **Fail-closed verifier & quality uplift (`Phase 4`):** Fix fail-open `verdicts.get(..., True)` and exception swallowing in `Planner._verify`; add deterministic analyzer fallback, bounded evidence-sufficiency pass, and citation/prompt hardening to lift quality above `0.80` (`>= 0.82` target).
6. **Held-out set & optimizer upgrade (`Phases 5–6`):** Author frozen `eval/heldout.jsonl` (`>= 8` scenarios), freeze versioned scoring, add `--frozen-selection`, upgrade `optimize` to screened beam/coordinate search with config/prompt/dataset hash invalidation in `selected.yaml` and `--min-quality 0.82`.
7. **Final verification & docs (`Phase 7`):** Run final dev & held-out evals, 60-req fake fault test, <= `$0.50` 25-req real load test, CI workflow, Docker clean build check, updated `README.md`, and <= 2-page `docs/writeup.pdf`.
