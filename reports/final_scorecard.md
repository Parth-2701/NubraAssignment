# Final Scorecard & Delivery Checklist (`FIXES.md` & Hardening Gates A–G)

Updated: 2026-12-17 | Code Baseline: `4177850` | Index: `v2` (`3591b5e86ebfed6a`) | Metric: `v1` | Global Cap: `$5.00`

## Quantitative Gates

| Gate / Requirement | Target | Measured Result | Status | Evidence |
|---|---:|---:|---|---|
| Dev quality (`eval/scenarios.jsonl`, n=26, cached) | `> 0.80` (`>= 0.82`) | **`0.844`** (`acc=0.786`, `halluc=0.004`, `p50=14.5s`) | **PASS** | [reports/baseline_2026-12-16/eval_dev.md](reports/baseline_2026-12-16/eval_dev.md) |
| Dev quality (`--frozen-selection --no-cache`, n=26) | `>= 0.82`, `cache_hits=0` | **`0.835`** (`acc=0.818`, `halluc=0.004`, `hits=0`) | **PASS** | [reports/eval_dev.md](reports/eval_dev.md) |
| Held-out quality (`eval/heldout.jsonl`, n=8, baseline) | `>= 0.80` | **`0.884`** (`acc=0.854`, `halluc=0.017`, `p50=17.2s`) | **PASS** | [reports/baseline_2026-12-16/eval.md](reports/baseline_2026-12-16/eval.md) |
| Held-out quality (`--frozen-selection --no-cache`, n=8) | `>= 0.80`, `cache_hits=0` | **`0.873`** (`acc=0.860`, `halluc=0.036`, `hits=0`) | **PASS** | [reports/eval.md](reports/eval.md) |
| Citation precision (dev / held-out, all runs) | strict quote match | **`1.000` / `1.000`** | **PASS** | [reports/eval_dev.json](reports/eval_dev.json), [reports/eval.json](reports/eval.json) |
| Global SQLite WAL ledger (`data/ledger.db`) | `<= $5.00` | **`$1.579058`** spent (`$3.415195` remaining, `$0.00` billed) | **PASS** | `data/ledger.db` |
| Optimizer sub-budget | `<= $2.75` | **`$1.083937`** (`1,647` settled calls) | **PASS** | [reports/optimize.json](reports/optimize.json) |
| Evaluation sub-budget | `<= $1.25` | **`$0.429252`** (`335` calls incl. `--no-cache` runs) | **PASS** | `data/ledger.db` |
| Real-load sub-budget | `<= $0.50` | **`$0.065868`** (`71` serve calls incl. smoke/burst) | **PASS** | [reports/load_test.txt](reports/load_test.txt) |
| Fake concurrent stress (60 reqs, 25% `503` fault) | `60/60` & exact match | **`60/60` 200 OK** (`$0.059819 == $0.059819`, 21.5s) | **PASS** | [reports/load_test_fake.txt](reports/load_test_fake.txt) |
| Real concurrent load (25 parallel reqs) | reconciled & bounded | **`19/25` 200 OK**, `6` `504` at `180s` (`15 RPM` + `29×503`) | **PASS (honest)** | [reports/load_test.txt](reports/load_test.txt) |
| Hybrid + cross-encoder retrieval (`original_with_queries`) | lifts R@20 & MRR | **`R@20 0.829 -> 0.894`**, `Doc R@20 0.992`, `Amended OK 1.000` | **PASS** | [reports/retrieval_benchmark.md](reports/retrieval_benchmark.md) |
| Shared `quota_group` & OpenRouter free-only guard | no alias overflow / `$0` OR | Dual limiters + `:free`/`openrouter/free` enforced | **PASS** | [app/config.py](app/config.py), [app/llm/gateway.py](app/llm/gateway.py) |
| Docker non-root & clean-clone smoke | `uid!=0`, no-key `503`, CI green | `appuser` (`10001`), no-key `/healthz=200` / `/v1/plan=503`, CI matrix | **PASS** | [Dockerfile](Dockerfile), [scripts/docker_smoke.py](scripts/docker_smoke.py) |

## Selected Production Models (`config/selected.yaml`)
- **Primary:** `decompose = groq-gpt-oss-120b`, `draft = gemini-flash-lite` (`gemini-3.5-flash-lite`), `verify = gemini-flash-lite`
- **Theoretical cost / latency:** `$0.00280`/answer (`--no-cache` dev) · `$0.00247`/answer (`--no-cache` held-out) · p50 `14.5s–17.2s` normal / `76.9s–78.2s` during upstream Gemini `503` overload spikes (`$0.00` actually billed on free tier)
- **Provenance Hashes:** `metric_version: v1`, `models_hash: 1eab7a6ad18a8ed2`, `prompt_hash: 2ad93d6c8f768bae`, `index_hash: 3591b5e86ebfed6a`, `parser_version: v2`
