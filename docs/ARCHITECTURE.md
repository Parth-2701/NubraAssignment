# Architecture and module contracts

Python 3.12, FastAPI, httpx (async), pydantic v2. Run everything with `.venv/bin/python`.
Shared contracts already exist and must not be changed without agreement:
`app/config.py`, `app/schemas.py`, `app/errors.py`, `app/llm/types.py`.

## Request flow

```
POST /v1/plan
  -> RequestBudget(cap = min(body.max_cost_usd, MAX_COST_PER_REQUEST_USD))
  -> step "decompose" (LLM)  scenario -> actors, activities, search queries
  -> retrieval (no LLM)      BM25 over page-chunks, in-force documents preferred
  -> step "draft" (LLM)      evidence passages -> plan / not_allowed / open_questions, citing passage ids
  -> citation check (code)   every quote must appear on the cited page (normalised match)
  -> step "verify" (LLM)     does each cited passage support the claim? unsupported claims dropped
  -> PlanResponse
```

Each LLM step gets a model chain from `config/selected.yaml` (primary + fallbacks).
`optimize` chooses the primary per step.

## Modules

### app/llm (gateway)
- `providers.py`: `OpenAIProvider`, `AnthropicProvider`, both
  `async def complete(messages, max_output_tokens, temperature, json_mode) -> ProviderReply(text, input_tokens, output_tokens)`.
  Raise `ProviderError(retryable=...)` on HTTP errors; 429/408/409/5xx/timeouts/connection errors are retryable;
  parse `Retry-After`. Usage tokens come from the provider response; if missing, estimate with `len(text)//4`.
- `ratelimit.py`: `RateLimiter(rpm, tpm)` per model, async, sliding 60 s window,
  `async with limiter.acquire(estimated_tokens)`; then `limiter.record(actual_tokens)` corrects the estimate.
  Never exceeds configured RPM/TPM even with 100 concurrent callers.
- `budget.py`:
  - `BudgetLedger(total_budget_usd, path)`: process-wide total, persisted to JSON (atomic write).
    `reserve(amount) -> Reservation`, `settle(reservation, actual)`, `release(reservation)`, `spent`, `reserved`.
    Reserve fails with `BudgetExceededError(scope="total")` if `spent + reserved + amount > total`.
    All mutations under one `asyncio.Lock`; totals exact under parallel load.
  - `RequestBudget(cap_usd, ledger)`: per-request; same reserve/settle API, checks its own cap
    (`scope="request"`) and then the ledger. Tracks input_tokens, output_tokens, cost_usd, calls list.
  - Reservation amount = worst case = `cost_usd(estimated_input_tokens, max_output_tokens)`.
    Before any HTTP call the reservation must succeed: we never overspend.
- `gateway.py`: `LLMGateway(models: ModelsFile, settings: Settings, transport: httpx.AsyncBaseTransport | None = None)`.
  `async def complete(*, step, chain: list[str], messages: list[Message], budget: RequestBudget,
  max_output_tokens: int, json_mode: bool = False, temperature: float = 0.0) -> LLMResult`.
  For each model in chain: reserve budget -> rate-limit acquire -> call with timeout -> retry retryable errors
  with exponential backoff + full jitter (honour Retry-After, max `settings.max_retries`) -> on final failure move
  to next model (fallback) -> settle actual cost. `BudgetExceededError` is never retried or fallen back from
  (fail cleanly). If all fail: `AllModelsFailedError`. Models whose `api_key_env` is unset are skipped.
  A circuit breaker per model (open after 5 consecutive failures for 30 s) skips dead providers fast.
  `transport` lets tests inject `httpx.MockTransport`.

### app/ingest + app/retrieval
- `config/documents.yaml`: registry of the 16 documents: `file, title, issuer (SEBI|NSE), date (YYYY-MM-DD),
  kind, status (in_force | superseded | amended), superseded_by: [file], amends: [file], supersedes: [file],
  effective_from, notes`.
- `app/ingest/parse.py`: PDF per page via PyMuPDF; DOCX as one logical page (page 1) including tables.
- `app/ingest/chunk.py`: page-aligned chunks (~900 chars, 150 overlap, never cross a page) with ids
  `"{doc_no}-p{page}-c{n}"` e.g. `"05-p7-c2"`.
- `app/ingest/build.py` (`build-index` CLI): writes `data/index.json` (chunks + per-page full text + registry).
- `app/retrieval/index.py`: `Retriever.load(path)`, `search(queries: list[str], k: int) -> list[Chunk]` (BM25 with
  light normalisation; merge multiple queries with reciprocal-rank fusion; down-weight superseded documents,
  but keep them retrievable), `page_text(document, page) -> str`, `registry -> dict[file, DocMeta]`,
  `quote_on_page(document, page, quote) -> bool` (normalised whitespace/quotes/case; tolerant to line breaks
  and hyphenation; also accepts a quote found on the adjacent page if the page number is off by one is NOT
  allowed: exact page only).
- `Chunk` dataclass: `id, document, page, text, date, status`.

### app/pipeline
- `steps.py`: prompt builders + JSON output parsers for decompose/draft/verify.
- `planner.py`: `Planner(gateway, retriever, settings)`;
  `async def plan(scenario: str, assignment: SelectedFile, max_cost_usd: float | None) -> PlanResponse`.

### app/main.py (FastAPI)
- `POST /v1/plan`, `GET /healthz`, `GET /v1/usage` (ledger totals).
- `PlannerError` subclasses map to `{"error": {"type", "message"}}` with their `status_code`;
  validation errors -> 400 `invalid_request`.
- Overall request timeout `REQUEST_TIMEOUT_S` -> 504 `timeout`.

### app/evaluation + app/optimize
- `eval/scenarios.jsonl`: one JSON object per line:
  `{"id", "scenario", "category": "plan|not_allowed|unsettled|amended", "key_points": [str],
  "expected_not_allowed": [str], "expected_open_questions": [str],
  "expected_citations": [{"document", "page", "quote"}], "must_not_cite_as_current": [file]}`.
- `evaluate` CLI: runs the planner on the eval set, scores, writes `reports/eval.json` + `reports/eval.md`.
- `optimize` CLI: `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5`
  writes `config/selected.yaml` and `reports/optimize.csv`.

### client/
Separate installable package `compliance-planner-client` (`pip install ./client`), import name
`compliance_planner_client`. Sync `PlannerClient`, async `AsyncPlannerClient`, typed models, typed exceptions,
retries, own tests.

## Code rules
- No explanatory comments in code. Clear names instead.
- Type hints everywhere. Async I/O. No global mutable state except the app container.
- Tests with pytest; never call real providers in tests (use `httpx.MockTransport`).
- Never print or log API keys.
