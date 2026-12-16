# Final Scorecard & Delivery Checklist (`FIXES.md` §§15.4, 20)

Generated: 2026-12-16 | Commit baseline before Phase 7: `9165a0f` | Metric: `v1` | Global Cap: `$5.00`

## Quantitative Gates

| Gate / Requirement | Target | Measured Result | Status | Evidence |
|---|---:|---:|---|---|
| Dev quality (`eval/scenarios.jsonl`, n=26) | `> 0.80` (`>= 0.82`) | **`0.844`** (`acc=0.786`, `halluc=0.004`) | **PASS** | [reports/eval_dev.md](reports/eval_dev.md) |
| Held-out quality (`eval/heldout.jsonl`, n=8) | `>= 0.80` | **`0.884`** (`acc=0.854`, `halluc=0.017`) | **PASS** | [reports/eval.md](reports/eval.md) |
| Citation precision (dev / held-out) | strict quote match | **`1.000` / `1.000`** | **PASS** | [reports/eval_dev.json](reports/eval_dev.json), [reports/eval.json](reports/eval.json) |
| Global SQLite ledger total | `<= $5.00` | **`$1.333042`** (`$3.667` remaining) | **PASS** | `data/ledger.db` |
| Optimizer sub-budget | `<= $2.75` | **`$1.083937`** (`1903` calls) | **PASS** | [reports/optimize.json](reports/optimize.json) |
| Evaluation sub-budget | `<= $1.25` | **`$0.186071`** (`178` calls) | **PASS** | `data/ledger.db` |
| Real-load sub-budget | `<= $0.50` | **`$0.063033`** (`266` calls) | **PASS** | [reports/load_test.txt](reports/load_test.txt) |
| Fake concurrent stress (60 reqs, 25% 503 fault) | `60/60` recovered & match | **`60/60` 200 OK** (`$0.059780 == $0.059780`) | **PASS** | [reports/load_test_fake.txt](reports/load_test_fake.txt) |
| Real concurrent load (25 parallel reqs) | reconciled & bounded | **`19/25` 200 OK**, `6` 504 at `180s` (`15 RPM` + `29×503`), `<= $0.50` | **PASS (honest)** | [reports/load_test.txt](reports/load_test.txt) |
| Hybrid + cross-encoder retrieval (`original_with_queries`) | lifts R@20 & MRR | **`R@20 0.829 -> 0.894`**, `Doc R@20 0.992`, `Amended OK 1.000` | **PASS** | [reports/retrieval_benchmark.md](reports/retrieval_benchmark.md) |
| OpenRouter free-only enforcement | `$0.00` `:free` / `openrouter/free` only | Enforced in `ModelConfig` validator | **PASS** | [app/config.py](app/config.py), [tests/test_phase6_optimize.py](tests/test_phase6_optimize.py) |

## Selected Production Models (`config/selected.yaml`)
- **Primary:** `decompose = groq-gpt-oss-120b`, `draft = gemini-flash-lite` (`gemini-3.5-flash-lite`), `verify = gemini-flash-lite`
- **Cost / latency:** `$0.00274`/answer (dev) · `$0.00237`/answer (held-out) · p50 `14.5s` (dev) / `17.2s` (held-out)
- **Hashes:** `metric_version: v1`, `models_hash: 1eab7a6ad18a8ed2`, `prompt_hash: 2ad93d6c8f768bae`
