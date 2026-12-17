# Compliance Planner

A citation-grounded compliance planning API for business workflows involving **SEBI and NSE retail algorithmic-trading regulations**.

Describe a broker or fintech scenario and the service returns a structured plan, prohibited actions, and unresolved questions. Each generated plan item and prohibition is tied to a source document, page number, and a quote checked against the indexed source text. The system is deliberately scoped to the **16 regulatory documents included in this repository**; it is an engineering exercise, not legal advice.

<p align="center">
  <img src="docs/figures/architecture.png" alt="Compliance Planner system architecture" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-async%20API-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white" alt="Pydantic v2" />
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20Reranking-6C63FF" alt="Hybrid retrieval" />
</p>

**Technical details:** [Architecture & module contracts](docs/ARCHITECTURE.md) · [Two-page technical write-up](docs/writeup.pdf) · [API schema](app/schemas.py)

---

## What the system does

- **Grounds outputs in a fixed source set.** Uses the 16 supplied SEBI/NSE PDFs and DOCX files rather than searching the open web or introducing external case law.
- **Retrieves evidence with multiple signals.** Combines BM25 keyword retrieval with local BGE embeddings, Reciprocal Rank Fusion (RRF), and a configurable cross-encoder reranker.
- **Accounts for regulatory status.** Uses the document registry's issuer, authority tier, effective date, amendment, and supersession relationships when ranking and expanding evidence.
- **Checks citations in code.** Validates that a quote exists on the cited page, attempts page/quote repair when possible, and removes citations or claims that cannot be substantiated.
- **Verifies claim support.** A separate semantic verification step checks whether cited passages support each claim; unsupported or uncertain material is not silently presented as established guidance.
- **Controls model usage.** Supports primary/fallback model chains, bounded retries, circuit breakers, rate limits, per-request limits, and a persistent spend ledger.
- **Exposes a typed response and SDK.** Returns structured JSON and includes a separate synchronous/asynchronous Python client in [`client/`](client/).

## Architecture & request lifecycle

The architecture image above separates two concerns:

### Offline / control plane

1. **Document preparation** — `documents/` and `config/documents.yaml` define the source corpus and its regulatory metadata. PDF/DOCX parsing produces page-aligned text and chunks.
2. **Extraction recovery** — Tesseract OCR is used when available; audited overrides in `config/ocr_overrides.yaml` provide configured recovery when it is not. The parser also handles tracked-change/strikethrough content and removes quoted earlier wording from amendment footnotes.
3. **Index construction** — the build step writes the page/chunk index. Local embeddings and reranker assets are loaded or generated according to the environment configuration. Chunk metadata retains document/page provenance and a deterministic index hash.
4. **Model selection and evaluation** — the optimizer evaluates configured model combinations under a budget and writes the selected step/fallback configuration. The evaluation runner scores development and held-out scenarios and writes reports under `reports/`.

### Online / data plane

A `POST /v1/plan` request follows this path:

1. **Validate and protect the request.** Pydantic validates the scenario and optional cost cap. The API establishes a request deadline and can use an `Idempotency-Key` backed by SQLite.
2. **Decompose the scenario.** The configured `decompose` model extracts actors, activities, regulatory concerns, and search queries. A deterministic decomposition is available when this model step cannot be used.
3. **Retrieve supporting passages.** BM25 and dense rankings are fused with RRF. The candidate set can be reranked by the configured MiniLM cross-encoder; regulatory lifecycle and authority weights are then applied. Amendment links and an evidence-sufficiency pass expand the context where needed.
4. **Draft a structured answer.** The `draft` model produces `plan`, `not_allowed`, and `open_questions` entries that refer to retrieved passage IDs.
5. **Check quotes and pages.** Application code checks the quote against the cited source page, repairs a page/quote when a matching source passage can be found, and drops unsupported citations or claims.
6. **Verify semantic support.** The `verify` model checks whether each remaining claim is supported by its cited passage. Unsupported or unclear points are handled conservatively.
7. **Return the response.** The API returns the structured plan together with documents relied on and per-request token, cost, latency, and model usage.

The `decompose`, `draft`, and `verify` calls go through a shared LLM gateway. Provider adapters, fallback chains, sliding-window RPM/TPM limiters, retries, circuit breakers, deadlines, and cost reservations are handled there rather than in the planning steps.

## Quick start

### Option A — Docker Compose (recommended)

Prerequisites: Docker Engine/Desktop with the Compose plugin.

```bash
# Validate the Compose configuration

docker compose config --quiet

# Create the environment file
cp .env.example .env

# Add at least one configured provider key to .env, then build and start

docker compose up --build -d
```

Windows PowerShell equivalent for creating the environment file:

```powershell
Copy-Item .env.example .env
```

The API is exposed at `http://localhost:8000`. The Docker image uses Python 3.12, installs Tesseract, builds the document index and retrieval assets during image construction, and runs the service as a non-root user. The named `planner-state` volume stores the mutable SQLite ledger and idempotency state.

Useful checks:

```bash
curl -s http://localhost:8000/healthz
curl -s http://localhost:8000/health
curl -s http://localhost:8000/readyz
curl -s http://localhost:8000/v1/usage
```

`/healthz` is a liveness check. `/health` reports readiness details. `/readyz` returns `503` when there is no viable credentialed model or the retrieval index is empty. The container can start without provider keys, but a live planning request requires at least one usable configured model credential.

Stop the service while retaining its named state volume:

```bash
docker compose down
```

Avoid `docker compose down -v` unless you intentionally want to remove the persistent volume.

### Option B — Local Python setup

Prerequisites: Python 3.11 or newer. Tesseract is optional locally; when it is unavailable, configured audited OCR overrides are used where present.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

cp .env.example .env
# Add at least one provider API key to .env

python -m app.ingest.build
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .

Copy-Item .env.example .env
# Add at least one provider API key to .env

python -m app.ingest.build
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The manual `python -m app.ingest.build` step creates the index used by the API. The Docker build performs this indexing step as part of image construction.

---

## API

### `POST /v1/plan`

Request body:

```json
{
  "scenario": "A broker wants to let retail clients run their own Python-based trading strategies through its API.",
  "max_cost_usd": 0.05
}
```

- `scenario` is required and must contain 10–4,000 characters.
- `max_cost_usd` is optional, must be positive, and can only lower the configured per-request cost cap.
- An optional `Idempotency-Key` request header enables safe replay of a completed request with the same key and payload. Reusing a key with a different payload is treated as a conflict.

A successful response follows the `PlanResponse` schema:

```json
{
  "plan": [
    {
      "step": "A concrete compliance action",
      "why": "The regulatory reason for the action",
      "citations": [
        {
          "document": "01_SEBI_...pdf",
          "page": 3,
          "quote": "Exact text extracted from the cited page"
        }
      ]
    }
  ],
  "not_allowed": [
    {
      "what": "A restricted activity",
      "alternative": "A supported alternative, when identified",
      "citations": []
    }
  ],
  "open_questions": [
    {
      "question": "A point the source set does not settle",
      "why_unclear": "Why the available evidence is insufficient"
    }
  ],
  "documents_relied_on": ["01_SEBI_...pdf"],
  "usage": {
    "cost_usd": 0.004,
    "input_tokens": 9000,
    "output_tokens": 1200,
    "latency_ms": 12000,
    "models": [
      {"step": "decompose", "model": "configured-model-id"},
      {"step": "draft", "model": "configured-model-id"},
      {"step": "verify", "model": "configured-model-id"}
    ]
  }
}
```

The values above illustrate the response shape; they are not a captured benchmark response. The authoritative field definitions are in [`app/schemas.py`](app/schemas.py).

### Operational endpoints

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness check; does not require a paid model call. |
| `GET /health` | Reports readiness, configured/viable models, selected steps, retrieval mode, reranker state, and credential availability flags. |
| `GET /readyz` | Readiness check; returns `503` when no viable model credential or no indexed chunks are available. |
| `GET /v1/usage` | Returns the SQLite spend ledger, model statistics, limiter statistics, and quota-group statistics. |

FastAPI's interactive API documentation is available at `http://localhost:8000/docs` while the service is running.

### Error responses

Errors use a structured envelope containing `type`, `message`, `request_id`, and `retryable`; usage is also included when a request has already incurred model spend.

| HTTP status | Error type | Meaning |
|---:|---|---|
| `400` | `invalid_request` | Invalid request body or parameters. |
| `402` | `budget_exceeded` | The next model call would exceed the request or configured spend budget. |
| `409` | `idempotency_conflict` | An idempotency key was reused with a different request payload. |
| `429` | `rate_limited` | The configured model chain cannot currently accept the request within the rate-limit policy. |
| `502` | `provider_error` / `bad_model_output` | Provider failure or unusable model output. |
| `503` | `service_unavailable` / `upstream_unavailable` | Readiness check has no viable model/index, or no usable model remains in the configured chain. |
| `504` | `timeout` | The request exceeded its configured deadline. |
| `500` | `internal_error` | Unexpected server-side failure. |

---

## Document preparation & regulatory precedence

The retrieval system depends on the quality and provenance of the source text, not just vector similarity.

- **Curated source registry:** [`config/documents.yaml`](config/documents.yaml) records issuer, date, document type, status, effective date, and amendment/supersession relationships for the 16 documents.
- **Authority ordering:** the registry distinguishes SEBI regulations, SEBI circulars, NSE circulars, and NSE FAQs. These tiers and each document's lifecycle status influence retrieval ordering.
- **Point-in-time status:** `AS_OF_DATE` can be set to a `YYYY-MM-DD` snapshot. Documents that are not yet effective on that date are excluded from current evidence, and replacement rules are applied according to their effective dates.
- **Redline handling:** the parser detects strikethrough spans in the tracked-change source and avoids indexing deleted wording as current text.
- **OCR recovery:** Docker includes Tesseract. If Tesseract is not available, the build reports that condition and applies the checked-in overrides in [`config/ocr_overrides.yaml`](config/ocr_overrides.yaml) where configured.
- **Amendment-footnote cleanup:** quoted earlier wording introduced by amendment notes is removed while the amendment/effective-date context is retained.
- **Traceable chunks:** page number, extraction method, section locator, page hash, character offsets, parser version, and deterministic index hash are retained in the built index.

The source documents and their metadata are the boundary of this system. It does not fetch new circulars automatically, search external URLs, or provide a legal opinion.

## Retrieval design

The retriever can operate in keyword-only mode or use the configured hybrid stack:

| Stage | Implementation | Role |
|---|---|---|
| Lexical retrieval | BM25 (`rank-bm25`) | Matches exact regulatory terms, identifiers, and domain vocabulary. |
| Dense retrieval | `BAAI/bge-base-en-v1.5` through `fastembed` | Adds semantic matches for paraphrased scenarios and queries. |
| Rank fusion | Reciprocal Rank Fusion (RRF, `k=60`) | Combines rankings without requiring their raw scores to share a scale. |
| Reranking | `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder | Re-scores a candidate pool against the query; can be disabled or gracefully fall back to RRF if unavailable. |
| Regulatory ordering | Lifecycle status and authority tiers | Prioritizes relevant active material and prevents future/superseded-only citations from being treated as current. |
| Evidence expansion | Amendment links + deterministic sufficiency checks | Adds relevant replacement/amending passages and searches for missing concepts before drafting. |

The dense embedder and reranker are local components; they do not require an LLM API key. Model configuration and retrieval controls are in [`config/models.yaml`](config/models.yaml), [`config/selected.yaml`](config/selected.yaml), and `.env.example`.

## Model gateway, fallback chains & cost controls

Model definitions are data-driven in [`config/models.yaml`](config/models.yaml). The code provides two adapter protocols:

- `api: openai` — OpenAI-compatible Chat Completions endpoints.
- `api: anthropic` — Anthropic Messages API.

Each model entry specifies its model ID, base URL, environment-variable name for its key, token pricing, RPM/TPM limits, timeout, and supported pipeline roles. [`config/selected.yaml`](config/selected.yaml) defines the primary model and fallback chain for each pipeline step (`decompose`, `draft`, and `verify`).

The shared gateway implements:

- Per-model and shared quota-group sliding-window request/token limiters.
- Bounded retries for retryable provider errors, with retry timing and fallback to the next configured model.
- Circuit breakers for repeatedly failing providers.
- Request deadlines and per-request token/cost accounting.
- Worst-case cost reservation before dispatch, followed by settlement using returned usage when available.
- A SQLite WAL-backed ledger for persistent spend accounting across requests and process restarts.

### Environment variables

The complete set and example values are in [`.env.example`](.env.example). The most commonly adjusted settings are:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | Provider credentials; only keys referenced by enabled model entries are used. Configure at least one usable model. |
| `TOTAL_BUDGET_USD` | Process-wide spend cap (code default: `$5.00`). |
| `MAX_COST_PER_REQUEST_USD` | Maximum request budget (code default: `$1.00`; `.env.example` sets `$0.10`). A request may supply a lower `max_cost_usd`. |
| `REQUEST_TIMEOUT_S` | End-to-end request deadline (default: `180` seconds). |
| `MAX_RETRIES` | Bounded retry count (default: `3`). |
| `MAX_QUEUE_WAIT_S` | Maximum wait for a rate-limit slot before moving through the fallback chain (default: `10` seconds). |
| `RETRIEVAL_K`, `RRF_K`, `RERANK_CANDIDATES` | Retrieval depth, RRF constant, and cross-encoder candidate pool. |
| `EMBEDDING_MODEL`, `RERANKER_ENABLED`, `RERANKER_MODEL` | Local dense embedding and reranking configuration. |
| `AS_OF_DATE` | Optional point-in-time regulatory snapshot (`YYYY-MM-DD`). |

Do not commit `.env` or real provider credentials. The repository's CI validation includes a secret-hygiene check.

---

## Optimization & evaluation

### Model optimization

The optimizer probes configured models, screens candidate combinations, and evaluates promising combinations against the development set under a supplied budget. It writes the chosen primary/fallback mapping and a CSV report.

```bash
python -m app.optimize.cli \
  --eval eval/scenarios.jsonl \
  --min-quality 0.82 \
  --budget-usd 2.75
```

### Reproducible evaluation

```bash
# Development scenarios with the frozen model selection and no answer cache
python -m app.evaluation.cli \
  --eval eval/scenarios.jsonl \
  --frozen-selection \
  --no-cache \
  --budget-usd 1.25 \
  --out reports/eval_dev

# Held-out scenarios
python -m app.evaluation.cli \
  --eval eval/heldout.jsonl \
  --frozen-selection \
  --no-cache \
  --budget-usd 1.25 \
  --out reports/eval
```

The frozen metric is versioned as `v1`:

```text
quality = 0.50 * key_point_coverage
        + 0.20 * expectations
        + 0.15 * citation_recall
        + 0.15 * (1 - hallucination_rate)
```

The LLM judge scores key-point coverage, expected plan/prohibition/open-question behavior, and whether each claim is supported by its own evidence. The evaluation runner also records citation precision/recall, cost per answer, latency, and failed scenarios.

### Checked-in evaluation snapshots

The following values are transcribed from the report files currently present in the repository; they are **separate report snapshots**, not a single synchronized run.

| Report | Scenarios | Quality | Accuracy | Hallucination rate | Citation recall / precision | Cost per answer* | p50 / p95 latency | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [Development report](reports/eval_dev.md) | 26 | 0.793 | 0.803 | 0.5% | 0.640 / 0.962 | `$0.00853` | 28.6s / 46.4s | **FAIL** |
| [Held-out report](reports/eval.md) | 8 | 0.873 | 0.860 | 3.6% | 0.729 / 1.000 | `$0.00247` | 76.9s / 127.8s | **PASS** |

\* The report's cost-per-answer field excludes the separately reported judge cost.

**Provenance caveat:** the two report files have different dataset and prompt hashes. In addition, `config/selected.yaml` contains an optimizer metadata snapshot with quality `0.835` / `PASS` for dataset hash `f878a1009b3d5b41`, while the checked-in development report uses dataset hash `1067519ee4640fe0` and records `0.793` / `FAIL`. The README intentionally preserves this discrepancy rather than presenting the values as if they came from one matching evaluation run. Re-run optimization and both evaluations after finalizing the scenarios, prompts, and model configuration to produce directly comparable reports.

### Retrieval ablation

The checked-in [retrieval benchmark](reports/retrieval_benchmark.md) reports the following results for its `original_scenario_only` dataset (`k=20`, candidate pool `40`):

| Retrieval configuration | R@20 | Document R@20 | Exact precision@20 |
|---|---:|---:|---:|
| BM25 only | 0.797 | 0.911 | 0.667 |
| BM25 + dense + RRF + cross-encoder + authority | 0.878 | 0.976 | 0.846 |

These retrieval metrics measure recovery of annotated source passages; they are not end-to-end compliance accuracy scores.

---

## Python client

A separate typed client is available under [`client/`](client/), with synchronous and asynchronous clients, typed request/response models, typed exceptions, and retry handling.

```bash
pip install ./client
```

See [`client/README.md`](client/README.md) for configuration and usage examples.

## Tests & CI

Run the offline checks locally:

```bash
python -m compileall -q app client scripts tests
python scripts/ci_check.py
pytest -q tests -m "not live"
pytest -q client/tests
```

Docker smoke test:

```bash
python scripts/docker_smoke.py --run-tests
```

Optional provider-backed checks (require configured credentials and are budget-limited):

```bash
python scripts/smoke_live.py --requests 1
python scripts/load_test.py \
  --provider fake \
  --requests 60 \
  --fault-rate 0.25 \
  --out reports/load_test_fake.txt
```

The GitHub Actions workflow runs a Python 3.11/3.12 test matrix, config/dataset/secret checks, offline backend tests, client tests, Compose validation, and a Docker image build. It does not run paid provider evaluations as part of the standard CI job.

## Repository layout

```text
.
├── app/
│   ├── ingest/       # PDF/DOCX parsing, OCR and index construction
│   ├── retrieval/    # BM25, dense retrieval, RRF, reranking and authority logic
│   ├── pipeline/     # Decomposition, drafting, citation checks and verification
│   ├── llm/          # Provider adapters, gateway, rate limits and budgets
│   ├── optimize/     # Quality-constrained model selection
│   └── evaluation/  # Scenario runner and evaluation metric/judge
├── client/           # Standalone typed Python SDK
├── config/           # Documents, OCR, model and selected-model configuration
├── documents/        # Fixed SEBI/NSE source corpus (16 documents)
├── eval/             # Development and held-out scenario datasets
├── docs/             # Architecture notes and technical write-up
├── reports/          # Evaluation, retrieval and ingestion reports
├── scripts/          # CI, smoke and load-test utilities
└── tests/            # Backend tests
```

## Scope & disclaimer

This repository demonstrates an engineering approach to retrieval, citation validation, regulatory-document precedence, and model-cost controls. It only reasons over the source documents packaged with the repository; it does not automatically discover new regulations or consult external legal sources. Regulations and exchange requirements can change, and this output is **not legal advice**. Any real-world compliance decision must be checked against current official materials and qualified legal/compliance review.
