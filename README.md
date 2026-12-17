# Compliance Planner

Given a business scenario, this FastAPI service returns a structured, citation-grounded **compliance plan** under SEBI and NSE algorithmic trading regulations using only the 16 source documents in [documents/](documents/). Every plan step and prohibition cites a verified document, page number, and exact verbatim quote; unresolved or ambiguous points are surfaced explicitly in `open_questions`.

> **Disclaimer:** This is an engineering exercise, not legal advice.

---

## Architecture & Pipeline

```text
scenario
  -> decompose (LLM)     extract actors, activities, regulatory terms & search queries
  -> retrieve (local)    BM25 + BAAI/bge-base-en-v1.5 dense search -> RRF merge ->
                         Xenova/ms-marco-MiniLM-L-6-v2 cross-encoder -> deterministic authority sort ->
                         amendment expansion + deterministic sufficiency pass
  -> draft (LLM)         structured JSON {plan, not_allowed, open_questions} with verbatim quotes
  -> quote check (code)  exact substring verification on cited page (bounded repair or drop)
  -> verify (LLM)        fail-closed semantic entailment check per claim; discloses outages cleanly
  -> JSON response       validated PlanResponse + per-step model usage & atomic SQLite settlement
```

### Document Preparation Traps Resolved ([app/ingest/](app/ingest/))
- **Word Compare redlines (`Doc 16`):** Horizontal strikethrough line-span intersection (`35%–68%` span height) removes `3,945` deleted spans while preserving insertion underlines (`78%–105%`).
- **Shape-drawn PDF text (`Doc 03`, `Doc 10`):** Recovered via Tesseract OCR TSV recovery in Docker (`tesseract-ocr`, `1,736` chunks) and audited [config/ocr_overrides.yaml](config/ocr_overrides.yaml) locally (`1,724` chunks; e.g., rule B.3 `"wouldn't"` negation and C.4 third-party algo language).
- **Repealed-wording footnotes (`Docs 13/14`):** Stripped `"Prior to substitution ... read as under"` notes while preserving `w.e.f.` amendment dates.
- **Provenance & Authority ([config/documents.yaml](config/documents.yaml)):** Page-aligned chunks carry `char_start`, `char_end`, `page_hash`, `PARSER_VERSION="v2"`, and deterministic `index_hash` (`3591b5e86ebfed6a`). Authority hierarchy enforces `in_force > amended > uncertain > superseded`, supports `AS_OF_DATE` time-scoping, and drops superseded-only citations in code.

Full implementation details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the two-page report [docs/writeup.pdf](docs/writeup.pdf).

---

## Clean-Clone Quick Start (Docker Recommended)

Docker runs as a dedicated non-root user (`appuser`, UID `10001`) on Python 3.12 with `tesseract-ocr`, pre-builds `/srv/data/index.json` + dense vectors + reranker cache during image build, persists mutable state in named volume `planner-state:/srv/state`, and starts cleanly even with zero `.env` or API keys (`/healthz` = `200`, `/health` `ready: false`, `/readyz` & `/v1/plan` = `503`).

```bash
docker compose config --quiet
cp .env.example .env            # add GEMINI_API_KEY, GROQ_API_KEY, and/or OPENROUTER_API_KEY (POSIX)
# Windows PowerShell: Copy-Item .env.example .env
docker compose up --build -d    # starts API on http://localhost:8000
```

Routine shutdown (preserving persistent `planner-state` ledger/idempotency DBs):

```bash
docker compose down             # avoid `down -v` unless intentionally resetting state volumes
```

Health & usage checks:

```bash
curl -s http://localhost:8000/healthz      # liveness (no paid calls)
curl -s http://localhost:8000/health       # readiness + credential booleans + retrieval mode (no secrets)
curl -s http://localhost:8000/readyz       # 200 ready | 503 if unkeyed/empty index
curl -s http://localhost:8000/v1/usage     # SQLite WAL ledger totals + limiter & quota_group telemetry
```

### Local Setup (Windows PowerShell / macOS / Linux)

Python 3.11+ (Windows without system `tesseract` on `PATH` uses audited [config/ocr_overrides.yaml](config/ocr_overrides.yaml); Docker runs full live Tesseract OCR).

**Linux / macOS:**
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
pip install -e "./client[dev]"
python -m app.ingest.build
uvicorn app.main:app --port 8000
```

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .
pip install -e ".\client[dev]"
python -m app.ingest.build
uvicorn app.main:app --port 8000
```

---

## Model Adapters, Shared Quota Groups & Budget Caps

All providers are configured in [config/models.yaml](config/models.yaml); adding or swapping providers/keys requires only YAML or `.env` changes:
- **`api: openai`**: OpenAI-compatible Chat Completions (Gemini OpenAI endpoint, Groq, OpenRouter, OpenAI, vLLM/Ollama).
- **`api: anthropic`**: Anthropic Messages API (`/v1/messages`, supporting both base URLs and `529` overload retries).
- **Shared `quota_group`s:** Aliases sharing one account key share sliding 60s RPM/TPM limiters (`gemini_free`, `groq_free`, `openrouter_free`) with atomic rollback when per-model queues reject busy calls.
- **OpenRouter free-only enforcement:** `ModelConfig` rejects any enabled OpenRouter entry (`openrouter.ai` / `OPENROUTER_API_KEY`) whose model ID is not `openrouter/free` or `*:free` at `$0.00` pricing.

### Environment Variables & Guardrails

| Variable | Default | Description |
|---|---:|---|
| `TOTAL_BUDGET_USD` | `5.00` | **Hard global cap (`<= $5.00`)** shared across optimize, eval, serve & load tests via SQLite WAL `data/ledger.db` |
| `MAX_COST_PER_REQUEST_USD` | `0.10` | Per-request ceiling (API callers may only lower it via `max_cost_usd`) |
| `REQUEST_TIMEOUT_S` | `180` | End-to-end request deadline propagated across planner steps |
| `MAX_RETRIES` | `3` | Bounded exponential-backoff retries for transient `429`/`5xx`/timeout errors |
| `MAX_QUEUE_WAIT_S` | `10` | Rate-limit slot wait ceiling before spilling traffic to fallback models |
| `RETRIEVAL_K` | `18` | Primary passages retrieved before amendment/sufficiency expansion |
| `RERANKER_ENABLED` | `1` | Local cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`, `RERANK_CANDIDATES=40`) |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Local dense embedding model (`""` or `none` disables dense search) |
| `REFINE_OPEN_QUESTIONS` | `0` | `1` triggers one extra retrieval pass on `open_questions` (`0` default) |
| `AS_OF_DATE` | `""` | Optional `YYYY-MM-DD` regulatory date snapshot |

Operation sub-budgets enforced in code: optimizer `<= $2.75`, evaluation `<= $1.25`, real load test `<= $0.50`, contingency `$0.50`. Pre-dispatch worst-case reservations (`1.20x` estimated input + `max_output_tokens`) and `402 budget_exceeded` responses prevent any call or burst from overspending.

---

## API & Python Client SDK

```bash
curl -s http://localhost:8000/v1/plan -H "content-type: application/json" \
  -H "Idempotency-Key: demo-001" \
  -d '{"scenario": "A stockbroker wants to let retail clients run their own Python strategies via API.", "max_cost_usd": 0.05}'
```

Errors share one JSON envelope `{"error": {"type": "...", "message": "...", "request_id": "...", "retryable": ...}}`:
`400 invalid_request`, `402 budget_exceeded`, `409 idempotency_conflict`, `429 rate_limited`, `502 provider_error` / `bad_model_output`, `503 upstream_unavailable`, `504 timeout`, `500 internal_error`.

`PlannerClient` and `AsyncPlannerClient` live in standalone [client/](client/) (zero server imports, automatic `Idempotency-Key` safe retries on `429`/`5xx`/network errors only). See [client/README.md](client/README.md).

---

## Optimization & Reproducible Evaluation

```bash
# 1. Search cheapest passing combination (>= 0.82 dev quality, <= $2.75 cap)
python -m app.optimize.cli --eval eval/scenarios.jsonl --min-quality 0.82 --budget-usd 2.75

# 2. Frozen no-cache development evaluation (26 scenarios, validates models/prompt/index hashes)
python -m app.evaluation.cli --eval eval/scenarios.jsonl --frozen-selection --no-cache --budget-usd 1.25 --out reports/eval_dev

# 3. Frozen no-cache unseen held-out evaluation (8 scenarios, metric v1, blinded judge)
python -m app.evaluation.cli --eval eval/heldout.jsonl --frozen-selection --no-cache --budget-usd 1.25 --out reports/eval
```

**Metric formula (`v1`):**
`quality = 0.50 * key_point_coverage + 0.20 * expectations + 0.15 * citation_recall + 0.15 * (1 - hallucination_rate)`.

---

## Measured Results (Free-Tier Keys)

- **Selected configuration ([config/selected.yaml](config/selected.yaml)):** `decompose=groq-gpt-oss-120b`, `draft=gemini-flash-lite` (`gemini-3.5-flash-lite`), `verify=gemini-flash-lite`, plus fallbacks across Gemini Flash-Lite (`3.5` / `3.1`) and Groq (`gpt-oss-120b`, `qwen3.8-27b`, `gpt-oss-20b`).

| Benchmark | n | Quality | Accuracy | Halluc. | Cite Recall / Prec | Cost / Ans | p50 / p95 | Report |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`eval_before.md`) | 26 | 0.575 | 0.433 | 6.1% | 0.347 / - | $0.00117 | 61.5s / 121.7s | [reports/eval_before.md](reports/eval_before.md) |
| **Optimizer Winner Dev (cached archive)** | 26 | **0.844** | **0.786** | **0.4%** | **0.680 / 1.000** | $0.00274 | 14.5s / 23.5s | [reports/baseline_2026-12-16/eval_dev.md](reports/baseline_2026-12-16/eval_dev.md) |
| **Reproduced Dev (`--no-cache`, `hits=0`)** | 26 | **0.835** | **0.818** | **0.4%** | **0.602 / 1.000** | $0.00280 | 78.2s / 131.8s* | [reports/eval_dev.md](reports/eval_dev.md) |
| **Held-Out Archive (unseen `h01–h08`)** | 8 | **0.884** | **0.854** | **1.7%** | **0.729 / 1.000** | $0.00237 | 17.2s / 28.9s | [reports/baseline_2026-12-16/eval.md](reports/baseline_2026-12-16/eval.md) |
| **Reproduced Held-Out (`--no-cache`, `hits=0`)** | 8 | **0.873** | **0.860** | **3.6%** | **0.729 / 1.000** | $0.00247 | 76.9s / 127.8s* | [reports/eval.md](reports/eval.md) |

\*Latency p50/p95 in the fresh `--no-cache` runs reflects live Google AI Studio `gemini-flash-lite` HTTP `503 UNAVAILABLE` overload spikes handled via bounded gateway retries/fallbacks (`0` failed scenarios).

- **Retrieval ablation ([reports/retrieval_benchmark.md](reports/retrieval_benchmark.md)):** `original_with_queries` `R@20 = 0.894` (`Doc R@20 = 0.992`, `Amended OK = 1.000`), `reworded_with_queries` `R@20 = 0.854`.
- **Global SQLite WAL ledger (`data/ledger.db`):** `$1.579058` cumulative theoretical spend (`$3.415195` remaining of `$5.00` cap; `$0.00` real charges billed on free tier).

---

## Testing, Verification & Smoke Scripts

```bash
python scripts/ci_check.py                         # validate YAML/JSON/JSONL configs, citations & secret hygiene
pytest -q tests -m "not live"                      # offline backend & integration suite (no paid keys)
pytest -q client/tests                             # sync/async client SDK tests
python scripts/docker_smoke.py --run-tests         # non-root clean-clone smoke + Linux container tests (incl. OCR)
python scripts/smoke_live.py --requests 1          # bounded 1-call live credential smoke check
python scripts/load_test.py --provider fake --requests 60 --fault-rate 0.25 --out reports/load_test_fake.txt
python scripts/load_test.py --provider real --requests 25 --max-spend-usd 0.50 --out reports/load_test.txt
```

- **60-request fake fault stress (`reports/load_test_fake.txt`):** `60/60` returned `200 OK` in `21.5s` (`p50=21.1s, p95=21.2s`), recovering from `71` injected `HTTP 503`s with exact ledger match (`$0.059819 == $0.059819`).
- **25-request real free-tier burst (`reports/load_test.txt`):** Under `29` live Gemini `503 UNAVAILABLE` spikes and `15 RPM` saturation, `19/25` returned `200 OK` and `6/25` returned bounded `504 timeout` at `180s`; total real-load delta was `$0.063033` (`<= $0.50` cap).

---

## Known Limitations & Troubleshooting
- **Missing API key / `503 upstream_unavailable`:** Set at least one key in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`) and check `/health`.
- **Groq `8,000 TPM` free-tier cap:** Long `draft` prompts (~7.5k–11k tokens) exceed Groq's free `8,000 TPM` ceiling and are rejected pre-flight in `LLMGateway`, so Groq is scoped to `[decompose, verify, judge]`.
- **Upgrading an older local Docker volume:** If migrating from a pre-hardening root-owned volume, run `docker compose down -v` once before `docker compose up` so `planner-state` initializes owned by `appuser`.
- **`402 budget_exceeded`:** Persistent spend lives in `data/ledger.db` (or container `/srv/state/ledger.db`). Never bypass `TOTAL_BUDGET_USD <= 5.00`; inspect `/v1/usage` to check remaining headroom.
