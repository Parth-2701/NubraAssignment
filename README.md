# Compliance Planner

Given a business scenario, the service proposes a **compliant way to do it** under SEBI and NSE rules on algorithmic trading. It uses only the 16 documents in `documents/`. Every plan step and every "not allowed" item cites a document, a page and a short quote. Points the documents do not settle come back as open questions.

> This is an engineering exercise, not legal advice.

## Quick start

```bash
cp .env.example .env          # add at least one API key (see "Models and keys")
docker compose up --build     # service on http://localhost:8000
```

```bash
curl -s localhost:8000/v1/plan -H 'content-type: application/json' \
  -d '{"scenario": "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?", "max_cost_usd": 0.05}'
```

### Local (without Docker)

Python 3.11+.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt                # exact pinned versions
pip install --no-deps -e . && pip install -e "./client[dev]"
build-index                                   # parse + OCR + embed documents -> data/ (about 6 min the first time)
uvicorn app.main:app --port 8000
```

On Windows (PowerShell or CMD), activate with `.venv\Scripts\Activate.ps1` (or `.venv\Scripts\activate.bat` in CMD); Python 3.11–3.13 is recommended for local installs (the Docker image uses Python 3.12). All files are read and written as UTF-8, so `PYTHONUTF8` is not needed.

## Models and keys

All models live in `config/models.yaml`. To add or swap a model, edit that file; no code changes. Any model served through an **OpenAI-compatible Chat Completions API** (`api: openai`) or the **Anthropic Messages API** (`api: anthropic`) works:

```yaml
judge: gemini-flash                 # optional: model that grades answers in evaluate/optimize
models:
  - id: small-fast                  # your name for it
    api: openai                     # openai | anthropic
    base_url: https://api.groq.com/openai/v1
    api_key_env: SMALL_FAST_KEY     # key is read from this environment variable
    model: llama-3.1-8b-instant
    price_per_million_tokens: {input: 0.05, output: 0.08}
    limits: {requests_per_minute: 30, tokens_per_minute: 6000}
    # optional: max_output_tokens (4096), timeout_s (60), supports_json_mode (true)
    # optional: extra_body: {reasoning_effort: low}   # merged into every request body for this model
```

- Keys come only from environment variables. A `.env` file in the project root is loaded automatically (variables already set in the shell win), and docker compose reads it too. It is git-ignored. See `.env.example`.
- `extra_body` passes provider-specific options without code changes. For "thinking" models (Groq `gpt-oss-*`, Gemini 3.x), `reasoning_effort: low` stops hidden reasoning from using up the output budget and truncating the JSON.
- A model whose key variable is empty is skipped. Local servers (Ollama, vLLM on `localhost`) need no key.
- For `api: anthropic`, `base_url` works either as `https://api.anthropic.com` or `https://api.anthropic.com/v1`.
- For OpenAI (`OPENAI_API_KEY`) or OpenRouter (`OPENROUTER_API_KEY`), use `api: openai` with `base_url: https://api.openai.com/v1` or `https://openrouter.ai/api/v1`.
- `config/selected.yaml` (written by `optimize`) says which model runs each pipeline step and its fallback order. If it is missing or references models removed from `config/models.yaml`, every step automatically falls back to the cheapest configured model. Any newly added model in `config/models.yaml` is also appended to the fallback chains automatically, so setting `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` and updating `config/models.yaml` works immediately without re-running `optimize` first.
- Mount a different models file with `MODELS_CONFIG=/path/models.yaml`.

### Limits and caps (environment variables)

| variable | default | meaning |
|---|---|---|
| `MAX_COST_PER_REQUEST_USD` | 0.10 | cap per request; a request's `max_cost_usd` can only lower it |
| `TOTAL_BUDGET_USD` | 10 | total spend allowed for the service (persisted in the ledger file) |
| `REQUEST_TIMEOUT_S` | 180 | end-to-end timeout per request |
| `MAX_RETRIES` | 3 | retries per model before falling back to the next model |
| `MAX_QUEUE_WAIT_S` | 10 | longest a call waits for a model's rate-limit slot before spilling over to the next model in the chain |
| `RETRIEVAL_K` | 20 | evidence passages per request |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | local embedding model for hybrid search (runs on CPU via fastembed, no key; about 210 MB, downloaded once by `build-index`). `none` = keyword search only |
| `REFINE_OPEN_QUESTIONS` | 0 | 1 = search again for each open question and redraft once if new passages appear (more recall, about 50 % more cost; off by default because it did not raise quality in our eval) |

When a call **could** cross a cap, it is refused before it is sent. The check uses the worst case: estimated input tokens plus the full output limit. The request then fails cleanly with `402 budget_exceeded`.

## API

`POST /v1/plan` with `{"scenario": "...", "max_cost_usd": 0.05}`:

```json
{"plan": [{"step": "...", "why": "...", "citations": [{"document": "05_...pdf", "page": 7, "quote": "..."}]}],
 "not_allowed": [{"what": "...", "alternative": "...", "citations": [...]}],
 "open_questions": [{"question": "...", "why_unclear": "..."}],
 "documents_relied_on": ["..."],
 "usage": {"cost_usd": 0.0123, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0,
           "models": [{"step": "decompose", "model": "..."}]}}
```

Errors have the body `{"error": {"type": "...", "message": "..."}}`:

| status | type |
|---|---|
| 400 | `invalid_request` |
| 402 | `budget_exceeded` |
| 429 | `rate_limited` |
| 502 | `provider_error`, `bad_model_output` |
| 503 | `upstream_unavailable` (every model in the chain failed) |
| 504 | `timeout` |
| 500 | `internal_error` |

Other endpoints:
- `GET /health` (also `/healthz`): status, models, and retrieval mode
- `GET /v1/usage`: ledger totals, plus per-model calls, retries, fallbacks and circuit-breaker state.

## Python client

```bash
pip install ./client
```

```python
from compliance_planner_client import PlannerClient, BudgetExceededError

with PlannerClient("http://localhost:8000") as client:
    result = client.plan("A research analyst wants to sell a black-box strategy...", max_cost_usd=0.05)
    for step in result.plan:
        print(step.step, step.citations[0].document, step.citations[0].page)
```

It has an async version (`AsyncPlannerClient`), typed exceptions and retries. See [client/README.md](client/README.md).

## Choosing models: `optimize`

```bash
optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
# -> config/selected.yaml   chosen model per step + fallback order
# -> reports/optimize.csv   every combination tried: quality, hallucination rate, cost per answer, p50/p95 latency
```

The search runs in four stages:

1. **Anchor.** Put the strongest (most expensive) model on every step and score it on a small, category-balanced *screening* subset (`--screen-size`, default 8).
2. **Cheapen one step at a time.** Visit the steps starting with the one that costs the most. For each step, try cheaper models in price order and keep the cheapest that still meets `--min-quality` on the screening set. The cost of a step is measured from real token usage.
3. **Confirm.** Run the passing combinations on the **full** set, cheapest predicted cost first. The first one that passes wins.
4. **Write the result.** The chosen combination goes to `config/selected.yaml`. Each step's fallbacks are the other models that passed, followed by stronger models.

**Cost control.** With M models and 3 steps this tries about `1 + 3(M-1)` screening runs plus a few full runs, instead of M³. Every model call made by the search counts against `--budget-usd`, the judge included:
- Before each trial, the search predicts its cost and skips it if the remaining budget is too small.
- A hard ledger cap stops the search if a prediction was wrong.
- Identical LLM calls are cached. For example, the decompose output is reused while draft models are varied, so they are paid for only once.

When you give `optimize` a different set of models, it adapts on its own. Use `--min-quality 0.8` when running with **paid API keys or stronger models** (OpenAI, Anthropic, or higher-tier Gemini/OpenRouter models); on small free-tier models (which peak around ~`0.70` quality), use `--min-quality 0.6` (with `--min-quality 0.8`, the process exits with code `2` and still writes the best combination found).

## Evaluation: `evaluate`

```bash
evaluate --eval eval/scenarios.jsonl            # uses config/selected.yaml
# -> reports/eval.md and reports/eval.json
```

`eval/scenarios.jsonl` has the scenarios. Each lists the key points, the forbidden items, the open questions and the citations a correct answer must contain. See [eval/README.md](eval/README.md).

How each metric is measured:

- **Accuracy:** the share of reference key points the answer contains. A judge model checks each point separately. It is fixed for the whole run, so different combinations are compared fairly.
- **Hallucination rate:** unsupported claims divided by all claims, over every plan step and "not allowed" item. A claim counts as unsupported in any of these cases:
  - it has no citation;
  - a quoted sentence is not actually on the cited page (checked in code against the parsed page text);
  - the judge finds that the quote does not say what the claim says.
- **Quality:** the bar used by `optimize`, a weighted mix of four scores:
  - 0.5 × key-point coverage
  - 0.2 × expectations: not-allowed items found, open questions flagged, and, for amended scenarios, not relying on a replaced document alone
  - 0.15 × citation recall: an expected document is cited within ±1 page
  - 0.15 × (1 − hallucination rate)
- **Cost per answer:** the real provider-reported tokens times the configured prices, summed over the pipeline steps. The judge's cost is reported separately.
- **Latency:** p50 and p95 of end-to-end planner time.

## Tests

```bash
docker compose run --rm planner pytest -q   # same tests inside the image
pytest -q                     # service, pipeline, gateway, retrieval, optimize (no network; fake providers)
pytest -q client/tests        # client library
python scripts/load_test.py --requests 30   # against a running service with real models
```

The service tests run 30 parallel requests against a fake provider that fails 20 % of the time. They check that:
- all 30 requests succeed through retries and fallback;
- the ledger total equals the sum of the per-response costs;
- the total budget is never crossed;
- caps return `402`;
- an outage returns `503`.

## Results (real free-tier models)

| | quality | accuracy | hallucination | cost / answer |
|---|---|---|---|---|
| Pipeline v1, Gemini Flash-Lite, 26 scenarios | 0.575 | 0.433 | 6.1 % | $0.00117 |
| `optimize` winner (`groq-gpt-oss-20b` / `gemini-31-flash-lite` / `gemini-flash-lite`), 26 scenarios | **0.695** | **0.594** | **0.6 %** | $0.00180 |
| Independent `evaluate` on `selected.yaml`, 26 scenarios | 0.617 | 0.501 | 1.3 % | $0.00173 |

- Hybrid retrieval (BM25 + local embeddings) vs keyword only, on scenarios reworded in plain English (hidden-test stand-in): pages found 0.77 → 0.82; end to end on the 14 paired scenarios, quality 0.645 → 0.673. See `reports/hybrid_retrieval.md`; reproduce retrieval with `python scripts/retrieval_benchmark.py`.
- 25 parallel real requests: 25/25 succeeded in 132.8s (p50 73.6s, p95 131.4s), and the reported cost ($0.050914) equalled the ledger delta exactly (`match=True`).
- Details: [docs/writeup.pdf](docs/writeup.pdf), plus [reports/](reports/) with `eval.md`, `eval_before.md`, `optimize.csv` and `load_test.txt`.

## How it works

```
scenario
  -> decompose (LLM)   actors, activities, 6-10 search queries
  -> retrieve          hybrid: BM25 + dense embeddings over page-aligned chunks, fused with reciprocal-rank
                       fusion; replaced/amended documents down-weighted, and the newer document's matching
                       passage added next to any older one
  -> draft (LLM)       plan / not_allowed / open_questions citing passage ids + verbatim quotes
  -> quote check       each quote must be on the cited page; otherwise it is repaired to the right page or dropped
  -> verify (LLM)      claims whose quotes do not support them are removed
  -> response
```

**Document traps handled at ingest.**
- **Text drawn as shapes.** Some sentences in doc 03 (e.g. rules C.4 and I.h) and on 31 pages of doc 10 are drawn as shapes, so normal extraction cannot see them. Each page with images is OCR'd with Tesseract, and OCR lines where ink is visible but the text layer has no words are put back in reading order. `build-index` lists the pages it repaired. Install `tesseract` locally (it is already in the Docker image), or set `OCR=0` to skip.
- **Old wording in footnotes.** "Prior to its substitution, … read as under" footnotes in docs 13/14 are replaced by `[earlier wording omitted]`, so old text is never quoted as current.
- **Doc 16 is a tracked-changes draft.** It is marked `uncertain`: it is down-weighted in search, and the drafter is told never to rely on it alone.
- **Superseded documents (10, 13).** Citations to them are dropped in code, not only in the prompt.

`config/documents.yaml` records each document's date, status and its amends/supersedes links. These links are what let the planner prefer the rule currently in force and say which document it relied on.

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
