# Hardening Baseline Audit (`2026-12-16`)

## 1. Repository & Environment State
- **Branch / HEAD:** `main` @ `8d3b78b1c20a2de20e13e189ec34a989827ce3dd` (`Docker check`)
- **Remote:** `origin` -> `https://github.com/Parth-2701/NubraAssignment.git`
- **OS / Runtime:** `Windows-11-10.0.26300-SP0`, host `.venv` Python `3.14.5` (`pyproject.toml` floor `>=3.11`; Docker image uses Python `3.12-slim`)
- **Docker:** `Docker version 29.6.2, build dfc4efb`, `Docker Compose version v5.3.1`
- **Secret / State Tracking Check:** `git ls-files .env data/ledger.db data/idempotency.db data/eval_cache.db` -> empty (`0` tracked credential or runtime DB files).
- **Pre-existing Untracked Reference Files:** `NUBRA_REPO_HARDENING_HANDOFF.md`, `Nubra AI Engineer Intern Assignment (1).pdf`, `ReferenceDocNubra.pdf` (`.env`, `data/`, `FIXES.md`, `ISSUES_LOG.local.md` excluded via `.gitignore`).
- **Archived Snapshot:** `15` baseline reports and `selected.yaml` copied untouched to `reports/baseline_2026-12-16/`.

## 2. Source & Config Inventory (`67` inspected files)
- **`app/` (`35` modules):** `bootstrap.py`, `config.py`, `errors.py`, `idempotency.py`, `main.py`, `schemas.py`, `evaluation/` (`caching.py`, `cli.py`, `judge.py`, `runner.py`, `scenarios.py`), `ingest/` (`build.py`, `chunk.py`, `ocr.py`, `parse.py`), `llm/` (`budget.py`, `gateway.py`, `providers.py`, `ratelimit.py`, `types.py`), `optimize/` (`cli.py`, `search.py`), `pipeline/` (`planner.py`, `steps.py`), `retrieval/` (`embeddings.py`, `index.py`, `registry.py`, `rerank.py`).
- **`client/src/` (`6` modules):** standalone `compliance-planner-client` (`httpx>=0.27`, `pydantic>=2.7`, zero server imports).
- **`config/` (`4` files):** `documents.yaml`, `models.yaml`, `ocr_overrides.yaml`, `selected.yaml` (currently stamps `git_commit: 941338c` from prior optimization run).
- **`tests/` (`19` files), `scripts/` (`2` files), `.github/workflows/` (`1` file):** `ci.yml`, `load_test.py`, `retrieval_benchmark.py`.

## 3. Baseline Test, Offline Dependency & Ledger Status
- **Offline requirements:** Neither `tests/` nor `client/tests/` requires any live API key or external provider network call. Local retrieval tests reuse `data/index.json` + cached local HuggingFace artefacts (`BAAI/bge-base-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2` under `data/models/`). Host Windows lacks system `tesseract`, so `test_ocr_recovers_text_drawn_as_shapes_in_doc_03` skips locally (`126 passed, 1 skipped`) and runs inside Docker (`127 passed, 0 skipped`).
- **Baseline reported quality (prior to hardening, `metric v1`):**
  - Optimizer / Frozen Dev (`eval/scenarios.jsonl`, `n=26`): `quality=0.844`, `accuracy=0.786`, `hallucination_rate=0.004`, `citation_recall=0.680`, `citation_precision=1.000`, `cost/answer=$0.00274`, `p50=14.5s`, `p95=23.5s`.
  - Frozen Held-Out (`eval/heldout.jsonl`, `n=8`): `quality=0.884`, `accuracy=0.854`, `hallucination_rate=0.017`, `citation_recall=0.729`, `citation_precision=1.000`, `cost/answer=$0.00237`, `p50=17.2s`, `p95=28.9s`.
  - Concurrency tests: Fake stress `60/60` (`200 OK`, `$0.059780 == $0.059780`); real free-tier burst `19/25` `200 OK` + `6/25` `504 timeout` (`180s` cap, `15 RPM` + `29x HTTP 503`).
- **Cumulative SQLite WAL Ledger (`data/ledger.db`):**
  - `optimize`: `1,903` calls, `$1.083937`
  - `evaluate`: `178` calls, `$0.186071`
  - `serve`: `266` calls, `$0.063033`
  - **Total:** **`$1.333042 / $5.00`** (`$3.666958` remaining).

## 4. Confirmed Gaps Entering Phase 1–7 Hardening
1. `CachingGateway` key lacks `index_hash` and `metric_version`; `build_index_data()` does not emit deterministic `index_hash` / `parser_version`.
2. `docs/ARCHITECTURE.md` still describes JSON-backed `BudgetLedger` and BM25-only retrieval rather than SQLite WAL + hybrid BGE + MiniLM cross-encoder retrieval; `docs/SYSTEM_DESIGN_INTERVIEW_GUIDE.md` and `docs/DECISIONS.md` do not exist yet.
3. `app/llm/ratelimit.py` / `gateway.py` enforce limits per `model_id`, not shared account/credential `quota_group`s.
4. `Dockerfile` runs as `root` rather than a dedicated non-root user (`appuser`).
5. `scripts/smoke_live.py` and `-m "not live"` pytest isolation are missing.
6. `.github/workflows/ci.yml` covers only Python 3.12 unit tests without JSON/JSONL/citation validation, secret scan, or Docker build/config verification.
