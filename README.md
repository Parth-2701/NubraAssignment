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
- **Paid models:** any model, including paid OpenRouter ones, loads with just the section 4.1 fields. If a provider answers HTTP 400 for `max_tokens`, `temperature`, `top_p` or `response_format`, the request is retried once per parameter with it renamed (`max_completion_tokens`) or removed, and the choice is remembered per model in memory. Optional `send_temperature` and `token_limit_param` fields can force this up front.

### Add Your Own Model (3 steps, no code change)

1. Put the key in `.env` (the variable name is yours):
   ```
   MY_MODEL_KEY=sk-...
   ```
2. Add the model to `config/models.yaml` with only the assignment's section 4.1 fields:
   ```yaml
   models:
     - id: my-model                      # your name for it
       api: openai                       # openai | anthropic
       base_url: https://api.openai.com/v1
       api_key_env: MY_MODEL_KEY
       model: gpt-4.1                    # provider model name
       price_per_million_tokens: {input: 3.00, output: 15.00}
       limits: {requests_per_minute: 60, tokens_per_minute: 200000}
   ```
   Claude works the same way with `api: anthropic` and `base_url: https://api.anthropic.com`. A model that refuses `temperature` or `max_tokens` is handled automatically: the request is retried once without or with the renamed parameter, and the choice is remembered.
3. Let the optimizer pick where to use it (it reads the model list, no code changes):
   ```bash
   docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
   ```
   It writes `config/selected.yaml` and `reports/optimize.csv` (both are mounted from the host).

**Run everything through Docker:**
```bash
docker compose up --build -d                                           # service on :8000
docker compose run --rm planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run --rm planner evaluate --eval eval/scenarios.jsonl --out reports/eval_dev
docker compose run --rm planner pytest -q                              # tests
```

### Environment Variables & Guardrails

| Variable | Default | Description |
|---|---:|---|
| `TOTAL_BUDGET_USD` | `5.00` | Lifetime spend limit of the live service (any positive number), kept in SQLite WAL `data/ledger.db`; `optimize` and `evaluate` use their own per-run ledgers and never consume it |
| `MAX_COST_PER_REQUEST_USD` | `1.00` | Per-request ceiling (API callers may only lower it via `max_cost_usd`) |
| `REQUEST_TIMEOUT_S` | `180` | End-to-end request deadline propagated across planner steps |
| `MAX_RETRIES` | `3` | Bounded exponential-backoff retries for transient `429`/`5xx`/timeout errors |
| `MAX_QUEUE_WAIT_S` | `10` | Rate-limit slot wait ceiling before spilling traffic to fallback models |
| `RETRIEVAL_K` | `18` | Primary passages retrieved before amendment/sufficiency expansion |
| `RERANKER_ENABLED` | `1` | Local cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`, `RERANK_CANDIDATES=40`) |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Local dense embedding model (`""` or `none` disables dense search) |
| `REFINE_OPEN_QUESTIONS` | `0` | `1` triggers one extra retrieval pass on `open_questions` (`0` default) |
| `AS_OF_DATE` | `""` | Optional `YYYY-MM-DD` regulatory date snapshot |

Operation budgets: `optimize --budget-usd` and `evaluate --budget-usd` are whatever you pass (positive, finite) and are enforced hard on a separate per-run ledger. Pre-dispatch worst-case reservations (`1.20x` estimated input + `max_output_tokens`) and `402 budget_exceeded` responses prevent any call or burst from overspending.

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
# 1. Search cheapest passing combination (>= 0.8 quality, search budget set by --budget-usd)
python -m app.optimize.cli --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 2. Frozen no-cache development evaluation (26 scenarios, validates models/prompt/index hashes)
python -m app.evaluation.cli --eval eval/scenarios.jsonl --frozen-selection --no-cache --budget-usd 1.25 --out reports/eval_dev

# 3. Frozen no-cache unseen held-out evaluation (8 scenarios, metric v1, blinded judge)
python -m app.evaluation.cli --eval eval/heldout.jsonl --frozen-selection --no-cache --budget-usd 1.25 --out reports/eval
```

**Metric formula (`v1`):**
`quality = 0.50 * key_point_coverage + 0.20 * expectations + 0.15 * citation_recall + 0.15 * (1 - hallucination_rate)`.

---

## Measured Results

<!-- RESULTS:START -->
- **Selected configuration ([config/selected.yaml](config/selected.yaml)):** `decompose=groq-gpt-oss-120b`, `draft=gemini-flash-lite`, `verify=gemini-flash-lite`.
- **Optimiser (`optimize --eval eval/scenarios.jsonl --min-quality 0.82 --budget-usd 5`):** 16 combinations, quality 0.835, cost per answer $0.00280, search spend $1.2018, meets quality bar: yes ([reports/optimize.csv](reports/optimize.csv)).

| Run | n | Quality | Accuracy | Halluc. | Cite Recall / Prec | Cost / Ans | p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline before optimisation | 26 | 0.575 | 0.433 | 6.1% | 0.347 / - | $0.00117 | 61.5s / 121.7s |
| Dev, frozen selection, no cache | 26 | 0.793 | 0.803 | 0.5% | 0.640 / 0.962 | $0.00853 | 28.6s / 46.4s |
| Held-out, frozen selection, no cache | 8 | 0.732 | 0.708 | 0.0% | 0.479 / 0.875 | $0.00871 | 19.3s / 41.6s |
| Held-out 2, frozen selection, no cache | 12 | 0.846 | 0.817 | 0.0% | 0.806 / 1.000 | $0.00594 | 19.1s / 24.6s |

- **Load test ([reports/load_test.txt](reports/load_test.txt)):** 16 of 25 parallel requests answered in 180.1s (FAIL); p50 166.3s, p95 180.1s; ledger delta $0.1244; statuses: 503 upstream_unavailable: 4, 200: 16, 429 rate_limited: 2, 504 timeout: 3.
- **Hung main model ([reports/hang_test.txt](reports/hang_test.txt)):** PASS; status 200 in 43.1s (deadline 180s); answered by decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite.
- Final scorecard: [reports/final_scorecard.md](reports/final_scorecard.md). This block is generated by `python scripts/finalize.py`; do not edit it by hand.
<!-- RESULTS:END -->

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
- **`402 budget_exceeded`:** Persistent spend lives in `data/ledger.db` (or container `/srv/state/ledger.db`). Raise `TOTAL_BUDGET_USD` to allow more spend; inspect `/v1/usage` to check remaining headroom.
