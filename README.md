# Compliance Planner

Given a business scenario, this FastAPI service returns a structured, citation-grounded **compliance plan** under SEBI and NSE algorithmic trading regulations using only the 16 source documents in [documents/](documents/). Every plan step and prohibition cites a verified document, page number, and exact verbatim quote; unresolved edge cases are reported in `open_questions`.

> **Disclaimer:** This is an engineering exercise, not legal advice.

---

## Architecture & Pipeline

```text
scenario
  -> decompose (LLM)     extract actors, activities, regulatory terms & search queries
  -> retrieve (local)    BM25 + BAAI/bge-base-en-v1.5 dense search -> RRF merge ->
                         Xenova/ms-marco-MiniLM-L-6-v2 cross-encoder -> authority sort +
                         amendment expansion + deterministic sufficiency pass
  -> draft (LLM)         structured JSON {plan, not_allowed, open_questions} with verbatim quotes
  -> quote check (code)  exact substring verification on cited page (auto page/clause repair or drop)
  -> verify (LLM)        fail-closed semantic entailment check per claim; discloses outages cleanly
  -> JSON response       validated PlanResponse + per-step model usage & atomic ledger settlement
```

### Document Preparation Traps Resolved ([app/ingest/](app/ingest/))
- **Word Compare redlines (`Doc 16`):** Horizontal strikethrough line-span intersection (`35%–68%` span height) removes `3,945` deleted spans while preserving insertion underlines (`78%–105%`).
- **Shape-drawn PDF text (`Doc 03`, `Doc 10`):** Handled via Tesseract OCR TSV recovery inside Docker (`tesseract-ocr`) and audited [config/ocr_overrides.yaml](config/ocr_overrides.yaml) locally (recovering e.g. rule B.3 `"wouldn't"` negation and C.4 third-party algo language).
- **Repealed-wording footnotes (`Docs 13/14`):** Stripped `"Prior to substitution ... read as under"` notes while preserving `w.e.f.` amendment dates.
- **DOCX Annexures (`Docs 05–07`) & Authority Registry ([config/documents.yaml](config/documents.yaml)):** Pseudo-pages with paragraph provenance; `in_force > amended > uncertain > superseded`, supporting `AS_OF_DATE` time-scoping and code-enforced dropping of superseded-only citations.

More architectural detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the two-page report [docs/writeup.pdf](docs/writeup.pdf).

---

## Quick Start (Docker Recommended)

Docker builds on Python 3.12 with `tesseract-ocr`, builds the hybrid index once at image build time, and persists state cleanly without baking `.env` or secrets into the image:

```bash
cp .env.example .env            # add GEMINI_API_KEY, GROQ_API_KEY, and/or OPENROUTER_API_KEY
docker compose up --build       # starts API on http://localhost:8000
```

Health & usage checks:

```bash
curl -s http://localhost:8000/healthz      # liveness (no paid calls)
curl -s http://localhost:8000/health       # readiness + selected models + retrieval mode
curl -s http://localhost:8000/v1/usage     # persistent SQLite ledger totals + rate-limiter telemetry
```

### Local Setup (Without Docker)

Python 3.11+ (tested on Windows & Linux; local Windows without `tesseract` on `PATH` uses audited [config/ocr_overrides.yaml](config/ocr_overrides.yaml)).

```bash
python -m venv .venv
# Linux/macOS: . .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install --no-deps -e .
pip install -e "./client[dev]"

python -m app.ingest.build      # parses + embeds 16 docs -> data/index.json & data/index.vectors.npy
uvicorn app.main:app --port 8000
```

---

## Model Adapters, Config & Strict Budget Caps

All providers live in [config/models.yaml](config/models.yaml); switching models or keys requires only YAML/env changes:
- **`api: openai`**: OpenAI-compatible Chat Completions (Gemini OpenAI endpoint, Groq, OpenRouter, OpenAI, vLLM/Ollama).
- **`api: anthropic`**: Anthropic Messages API (`/v1/messages`, supporting both base URLs and `529` overload mapping).
- **OpenRouter free-only enforcement:** `ModelConfig` rejects any enabled OpenRouter entry (`openrouter.ai` / `OPENROUTER_API_KEY`) whose model ID is not `openrouter/free` or `*:free` at `$0.00` pricing.

### Environment Variables & Budget Guardrails

| Variable | Default | Description |
|---|---:|---|
| `TOTAL_BUDGET_USD` | `5.00` | **Hard global cap (`<= $5.00`)** shared across optimize, eval, serve & load tests via SQLite WAL [data/ledger.db](data/ledger.db) |
| `MAX_COST_PER_REQUEST_USD` | `0.10` | Per-request ceiling (API callers may only lower it via `max_cost_usd`) |
| `REQUEST_TIMEOUT_S` | `180` | End-to-end request deadline propagated across planner steps |
| `MAX_RETRIES` | `3` | Bounded exponential-backoff retries for transient `429`/`5xx`/timeout errors |
| `MAX_QUEUE_WAIT_S` | `10` | Rate-limit slot wait ceiling before spilling traffic to fallback models |
| `RETRIEVAL_K` | `18` | Primary passages retrieved before amendment/sufficiency expansion |
| `RERANKER_ENABLED` | `1` | Local cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`, `RERANK_CANDIDATES=40`) |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Local dense embedding model (`""` or `none` disables dense search) |
| `REFINE_OPEN_QUESTIONS` | `0` | `1` triggers one extra retrieval pass on `open_questions` (`0` default) |
| `AS_OF_DATE` | `""` | Optional `YYYY-MM-DD` regulatory date snapshot |

Operation sub-budgets enforced in code: optimizer `<= $2.75`, evaluation `<= $1.25`, real load test `<= $0.50`, contingency `$0.50`. Pre-dispatch worst-case reservations (`input + max_output`) and `402 budget_exceeded` responses prevent any call from exceeding remaining budget.

---

## API & Python Client SDK

### Request / Response (`POST /v1/plan`)

```bash
curl -s http://localhost:8000/v1/plan -H "content-type: application/json" \
  -H "Idempotency-Key: demo-001" \
  -d '{"scenario": "A stockbroker wants to let retail clients run their own Python strategies via API.", "max_cost_usd": 0.05}'
```

Errors share one JSON envelope `{"error": {"type": "...", "message": "...", "request_id": "...", "retryable": ...}}`:
`400 invalid_request`, `402 budget_exceeded`, `429 rate_limited`, `502 provider_error` / `bad_model_output`, `503 upstream_unavailable`, `504 timeout`, `500 internal_error`.

### Client Usage (Sync & Async)

```python
from compliance_planner_client import PlannerClient, BudgetExceededError

with PlannerClient("http://localhost:8000") as client:
    res = client.plan("An RA wants to publish CA-certified past returns on its website.", max_cost_usd=0.05)
    for step in res.plan:
        print(step.step, step.citations[0].document, step.citations[0].page)
```

`AsyncPlannerClient` provides identical typed methods, typed exceptions, and stable `Idempotency-Key` retries (`429`/`5xx`/connection errors only; never retries `budget_exceeded` or `4xx` validation errors). See [client/README.md](client/README.md).

---

## Optimization & Evaluation

```bash
# 1. Search cheapest passing combination (>= 0.82 dev quality, <= $2.75 cap)
python -m app.optimize.cli --eval eval/scenarios.jsonl --min-quality 0.82 --budget-usd 2.75

# 2. Frozen development evaluation (26 scenarios)
python -m app.evaluation.cli --eval eval/scenarios.jsonl --frozen-selection --budget-usd 1.25 --out reports/eval_dev

# 3. Independent unseen held-out evaluation (8 scenarios, metric v1, blinded judge)
python -m app.evaluation.cli --eval eval/heldout.jsonl --frozen-selection --budget-usd 1.25 --out reports/eval
```

Offline fallback evaluation without LLM judge calls (`--no-judge`, clearly marked advisory and blocked from passing release gates) and cache bypass (`--no-cache`) are also supported. Exploratory searches below `0.80` write `config/selected_best_effort.yaml` instead of overwriting [config/selected.yaml](config/selected.yaml).

**Metric formula (`v1`):**
`quality = 0.50 * key_point_coverage + 0.20 * expectations + 0.15 * citation_recall + 0.15 * (1 - hallucination_rate)`.

---

## Measured Results (Free-Tier Keys, 2026-12-16)

- **Selected configuration ([config/selected.yaml](config/selected.yaml)):** `decompose=groq-gpt-oss-120b`, `draft=gemini-flash-lite` (`gemini-3.5-flash-lite`), `verify=gemini-flash-lite`, with cross-provider fallbacks across Gemini Flash-Lite (`3.5` / `3.1`) and Groq (`gpt-oss-120b`, `qwen3.8-27b`, `gpt-oss-20b`).

| Benchmark | n | Quality | Accuracy | Halluc. | Cite Recall / Prec | Cost / Ans | p50 / p95 | Report |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`eval_before.md`) | 26 | 0.575 | 0.433 | 6.1% | 0.347 / - | $0.00117 | 61.5s / 121.7s | [reports/eval_before.md](reports/eval_before.md) |
| **Optimizer winner (dev)** | 26 | **0.844** | **0.786** | **0.4%** | **0.680 / 1.000** | $0.00274 | 14.5s / 23.5s | [reports/eval_dev.md](reports/eval_dev.md) |
| **Frozen Held-Out (`heldout.jsonl`)** | 8 | **0.884** | **0.854** | **1.7%** | **0.729 / 1.000** | $0.00237 | 17.2s / 28.9s | [reports/eval.md](reports/eval.md) |

- **Retrieval ablation ([reports/retrieval_benchmark.md](reports/retrieval_benchmark.md)):** Hybrid BM25 + dense + cross-encoder reranker + authority ordering improved `original_with_queries` `R@20` from `0.829` (BM25) to **`0.894`** (`Doc R@20 = 0.992`, `Amended OK = 1.000`) and `reworded_with_queries` `R@20` from `0.740` to **`0.854`**.
- **Global SQLite ledger:** `$1.333042` total theoretical spend across all runs (`optimize $1.0839`, `evaluate $0.1861`, `serve $0.0630`; **`<= $5.00`** global cap, `$0.00` real charges on free tier).

---

## Testing & Concurrency Evidence

```bash
pytest -q tests                 # deterministic backend & integration tests (no paid keys)
pytest -q client/tests          # sync/async client SDK tests
docker compose run --rm planner pytest -q tests   # full container tests incl. Tesseract OCR
python scripts/load_test.py --provider fake --requests 60 --fault-rate 0.25 --out reports/load_test_fake.txt
python scripts/load_test.py --provider real --requests 25 --max-spend-usd 0.50 --out reports/load_test.txt
```

- **60-request fake fault stress (`reports/load_test_fake.txt`):** `60/60` returned `200 OK` in `22.1s` (`p50=21.6s, p95=21.8s`), recovering from `71` injected `HTTP 503`s with exact ledger match (`$0.059780 == $0.059780`).
- **25-request real free-tier load (`reports/load_test.txt`):** Under `29` live Gemini `503 UNAVAILABLE` spikes and `15 RPM` saturation, `19/25` returned `200 OK` and `6/25` returned bounded `504 timeout` at `180s`; total real-load delta was `$0.063033` (`<= $0.50` cap).

---

## Known Limitations & Troubleshooting
- **Missing API key / `503 upstream_unavailable`:** Set at least one key in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`) and check `/health`.
- **Groq `8,000 TPM` free-tier cap:** Long `draft` prompts (~7.5k–11k tokens) exceed Groq's free `8,000 TPM` ceiling and are rejected pre-flight in `LLMGateway`, so Groq is scoped to `[decompose, verify, judge]`.
- **`429` / `503` free-tier throttling:** `openrouter/free` caps at `50` requests/day on `$0` credit accounts; `probe_models_health` skips exhausted models automatically.
- **Local Windows OCR:** Host builds without `tesseract` skip the live OCR test cleanly and use audited [config/ocr_overrides.yaml](config/ocr_overrides.yaml); Docker includes full `tesseract-ocr`.
- **`402 budget_exceeded`:** Persistent spend lives in `data/ledger.db` (or container `/srv/state/ledger.db`). Never bypass `TOTAL_BUDGET_USD <= 5.00`; inspect `/v1/usage` to check remaining headroom.
