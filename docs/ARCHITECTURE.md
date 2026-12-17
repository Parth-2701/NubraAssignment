# Architecture and Module Contracts

This document describes the **SEBI/NSE Compliance Planner** (`compliance-planner`) as actually implemented on Python 3.11+/3.12+, FastAPI, async `httpx`, Pydantic v2, SQLite WAL, PyMuPDF/python-docx, BM25 (`rank-bm25`), and local ONNX embeddings/reranking (`fastembed`).

---

## 1. Problem Statement & Non-Goals

- **Goal:** Convert a fintech/broker workflow description into a structured compliance route (`plan`, `not_allowed`, `open_questions`, `documents_relied_on`, `usage`) grounded strictly in the 16 supplied SEBI/NSE regulatory documents. Every claim in `plan` and `not_allowed` must cite an exact document, page number, and verifiable verbatim quote supporting that claim; conflicts resolve by current authority hierarchy; ambiguities become transparent `open_questions` rather than guesses.
- **Non-goals:** Not a general conversational chatbot, not formal legal counsel, does not browse external URLs or external case law outside the 16 supplied documents, and never invents citations or fabricates compliance steps when provider keys are missing.

---

## 2. System Architecture Diagram (Data Plane vs. Control Plane)

```mermaid
flowchart TB
    subgraph CP["Control Plane & Offline Pipelines"]
        ING["app/ingest/ (build-index): PyMuPDF/DOCX + Redline/OCR + v2 Hashes"]
        OPT["app/optimize/ (optimize): Probe -> Beam Search -> config/selected.yaml"]
        EVL["app/evaluation/ (evaluate): Blinded LLM Judge + SQLite Eval Cache"]
        DOCREG["config/documents.yaml + config/models.yaml + config/ocr_overrides.yaml"]
        ING --> IDX[("data/index.json + data/index.vectors.npy")]
        DOCREG --> ING
        DOCREG --> OPT
        IDX --> OPT
        IDX --> EVL
    end

    subgraph DP["Online Request Data Plane (FastAPI + Gateway)"]
        REQ["POST /v1/plan + Idempotency-Key"] --> API["app/main.py: Validation, IdempotencyStore (SQLite WAL), Deadline"]
        API --> PLN["app/pipeline/planner.py: Planner.plan()"]
        PLN --> DEC["1. Decompose LLM Step"]
        DEC --> RET["2. Hybrid Retriever: BM25 + BGE + RRF + MiniLM Rerank + Authority"]
        RET --> SUF["3. Deterministic Evidence Sufficiency Gate"]
        SUF --> DRF["4. Draft LLM Step (Structured JSON)"]
        DRF --> QCHK["5. Programmatic Quote/Page Check & Repair"]
        QCHK --> VER["6. Fail-Closed Semantic Verifier LLM Step"]
        VER --> RES["PlanResponse (plan, not_allowed, open_questions, documents_relied_on, usage)"]
        DEC & DRF & VER --> GW["app/llm/gateway.py: LLMGateway"]
        GW --> LIM["app/llm/ratelimit.py: Per-Model + Quota-Group RateLimiters"]
        GW --> BDG["app/llm/budget.py: RequestBudget + SQLite WAL BudgetLedger ($5 Cap)"]
        GW --> ADP["app/llm/providers.py: OpenAIProvider / AnthropicProvider"]
    end
```

---

## 3. Data Plane vs. Control Plane

- **Data Plane (Runtime Request Serving):** [main.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/main.py), [idempotency.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/idempotency.py), [planner.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/pipeline/planner.py), [index.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/index.py), and [gateway.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/gateway.py) handle live `POST /v1/plan` requests, idempotent replay/conflict checks, retrieval, citation verification, quota enforcement, retries, fallbacks, and atomic ledger billing.
- **Control Plane (Build, Tuning, Evaluation, Readiness):** [build.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/build.py) (`build-index`), [search.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/optimize/search.py) (`optimize`), [runner.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/evaluation/runner.py) (`evaluate`), [config.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/config.py), and `GET /health` / `GET /healthz` / `GET /readyz` / `GET /v1/usage` manage offline indexing, model selection, frozen hash checks, and telemetry without polluting serving paths.

---

## 4. Module & File Map

| Path | Responsibility | Key Interfaces |
|---|---|---|
| [app/config.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/config.py) | YAML/env loading, pricing, roles, quota groups, `$5.00` global hard cap | `ModelConfig`, `ModelsFile`, `SelectedFile`, `Settings`, `models_config_hash()`, `load_models()`, `load_selected()`, `get_settings()` |
| [app/schemas.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/schemas.py) | Public API Pydantic request/response schemas | `PlanRequest`, `PlanResponse`, `Citation`, `PlanStep`, `NotAllowed`, `OpenQuestion`, `Usage`, `ErrorResponse` |
| [app/errors.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/errors.py) | Typed HTTP error hierarchy (`400/402/409/429/502/503/504/500`) | `PlannerError`, `InvalidRequestError`, `BudgetExceededError`, `IdempotencyConflictError`, `RateLimitedError`, `ModelBusyError`, `ProviderError`, `AllModelsFailedError`, `UpstreamTimeoutError`, `OutputParseError` |
| [app/idempotency.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/idempotency.py) | Cross-request idempotent replay & payload conflict detection (SQLite WAL) | `IdempotencyStore` (`acquire_or_replay`, `complete`, `abort`), `hash_payload()` |
| [app/main.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/main.py) | FastAPI app lifecycle, middleware request IDs, health/readiness/usage/plan routes | `Container`, `build_container()`, `create_app()`, `/healthz`, `/health`, `/readyz`, `/v1/usage`, `/v1/plan` |
| [app/ingest/parse.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/parse.py) | PyMuPDF/DOCX parsing, Word Compare strikethrough removal, repealed footnote cleanup | `ParsedPage`, `RedlineSpan`, `strip_strikethrough_lines()`, `parse_pdf_detailed()`, `parse_document_detailed()` |
| [app/ingest/ocr.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/ocr.py) | Tesseract TSV OCR (Docker/Linux) + audited `ocr_overrides.yaml` fallback (host) | `OcrPageRecord`, `load_ocr_overrides()`, `tesseract_available()` |
| [app/ingest/chunk.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/chunk.py) | Page-aligned chunking (`~900` chars, `150` overlap) with character offsets | `RawChunk`, `chunk_page_text_with_offsets()`, `chunk_parsed_document()` |
| [app/ingest/build.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/build.py) | Build `data/index.json` (`PARSER_VERSION="v2"`, `index_hash`) & audit artifacts | `build_index_data()`, `compute_index_hash()`, `write_index()` |
| [app/retrieval/registry.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/registry.py) | Authority order, supersession/amendment graph, `AS_OF_DATE` resolution | `DocMeta`, `AUTHORITY_ORDER`, `load_registry()`, `validate_registry_links()`, `effective_status()` |
| [app/retrieval/embeddings.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/embeddings.py) | Local ONNX embeddings (`BAAI/bge-base-en-v1.5`) & `.vectors.npy` cache | `LocalEmbedder`, `make_embedder()`, `load_or_build_vectors()` |
| [app/retrieval/rerank.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/rerank.py) | Local ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) with graceful fallback | `LocalCrossEncoderReranker`, `make_reranker()` |
| [app/retrieval/index.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/index.py) | Hybrid BM25+dense+RRF+rerank+authority search & exact quote matching | `Retriever`, `Chunk`, `RetrievalTrace`, `search_with_trace()`, `quote_on_page()`, `expand_with_amendments()` |
| [app/llm/providers.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/providers.py) | OpenAI-compatible & Anthropic Messages HTTP adapters + error taxonomy | `OpenAIProvider`, `AnthropicProvider`, `make_provider()`, `redact_secrets()` |
| [app/llm/ratelimit.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/ratelimit.py) | Async sliding 60s RPM & TPM rate limiter with reservation/rollback | `RateLimiter` (`acquire`, `record`, `release`, `pause`, `stats`), `Ticket` |
| [app/llm/budget.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/budget.py) | Cross-process SQLite WAL ledger (`nanos` arithmetic), per-stage/global caps | `BudgetLedger`, `RequestBudget`, `Reservation`, `estimate_worst_case_cost_usd()` |
| [app/llm/gateway.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/gateway.py) | Model chain routing, shared `quota_group` limiters, retries, breakers | `LLMGateway`, `CircuitBreaker`, `compact_messages()` |
| [app/pipeline/steps.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/pipeline/steps.py) | Versioned prompts (`prompt_version_hash`) and strict JSON parsers | `decompose_messages()`, `draft_messages()`, `verify_messages()`, `parse_verdicts()` |
| [app/pipeline/planner.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/pipeline/planner.py) | End-to-end compliance orchestration, quote repair, fail-closed verification | `Planner`, `PlanTrace` (internal `stage_timings_ms`) |
| [app/bootstrap.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/bootstrap.py) | Offline stack assembly for `evaluate` and `optimize` CLIs | `OfflineStack`, `build_offline_stack()`, `judge_chain()` |
| [app/evaluation/](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/evaluation/cli.py) | Blinded LLM judge (`METRIC_VERSION="v1"`), persistent SQLite cache, CLI runner | `Judge`, `CachingGateway`, `run_eval()`, `load_frozen_selected()` |
| [app/optimize/](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/optimize/search.py) | Health probe + beam search for cheapest combo clearing quality bar (`0.82`) | `probe_models_health()`, `ModelSearch`, `write_optimize_reports()` |
| [client/](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/client/src/compliance_planner_client/client.py) | Standalone typed sync/async Python client SDK (zero server imports) | `PlannerClient`, `AsyncPlannerClient`, typed exceptions & models |

---

## 5. Document Parsing, OCR, DOCX, Redlines & Provenance

- **DOCX (`06_NSE_...docx`, `07_NSE_...docx`):** Parsed via `python-docx` iterating document body blocks (`<w:p>` and `<w:tbl>` tables in order) into one logical page (`page=1`, `page_estimated=True`), carrying `section_locator` metadata per block.
- **PDF Redlines (`16_SEBI_2026-06_Trading-Software-and-2FA.pdf`):** Word Compare redlines in Doc 16 contain zero PDF annotations and use identical red/teal colors for both deletions and insertions, separated only by stroke geometry. `strip_strikethrough_lines()` inspects character-level `rawdict` bounding boxes against horizontal drawing segments: segments intersecting `35%–68%` of span vertical height identify struck-through deletions (`3,945` deleted spans stripped), while segments at `78%–105%` identify insertion underlines (kept intact). Every removed span is logged in `reports/redline_audit.md`.
- **Shape-Drawn Text & OCR (`03_NSE_2025-05-05_Implementation-Standards.pdf`, `10_NSE_2025-04-29_Trading-Software-Circular.pdf`):** Doc 03 renders key negation clauses (`"wouldn't require registration"` in B.3, `"developed through third parties"` in C.4) as vector shapes missed by `get_text()`. In Linux/Docker (`tesseract-ocr` installed), Tesseract TSV OCR recovers text (`1,736` total chunks across `37` OCR/verified pages); on host environments lacking Tesseract, audited overrides in `config/ocr_overrides.yaml` (`extraction_method="ocr_verified"`) recover critical clauses (`1,724` chunks).
- **Repealed-Wording Footnotes (`13_...`, `14_...`):** `EARLIER_WORDING` regex strips historical substitution/omission footnotes (`"Prior to its substitution..."` / `"Prior to omission..."`) from active body text while preserving effective-date markers (`w.e.f.`).
- **Provenance:** Every chunk records `document`, `page`, `extraction_method`, `page_estimated`, `section_locator`, `page_hash`, `char_start`, and `char_end`. `build_index_data()` embeds `PARSER_VERSION = "v2"` and a deterministic 16-char `index_hash` derived from ordered source SHA-256 hashes + chunk payloads (`compute_index_hash()`).

---

## 6. Authority Ordering, Amendment Graph & `AS_OF_DATE`

Configured in [documents.yaml](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/config/documents.yaml) and enforced in [registry.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/registry.py) + [index.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/index.py):

1. **Authority Tier (`AUTHORITY_ORDER`):** `SEBI Regulations (1) > SEBI Circulars (2) > NSE Circulars (3) > NSE FAQs (4)`.
2. **Lifecycle Status:** `in_force`, `amended`, `superseded`, `uncertain` (`superseded` weighted at `0.45`, `amended` at `0.95` via `STATUS_WEIGHTS`). After cross-encoder scoring, retrieval sorts deterministically by `(is_superseded, -final_score)` when authority filtering is active so a superseded rule (e.g., `12_SEBI_2025-07_RA-AI-Guidelines.pdf` replaced by `13_...` & `14_...`, or `02_...` replaced by `15_...`) can never outrank an active in-force provision even if its semantic score is high.
3. **Amendment Expansion (`expand_with_amendments`):** Automatically pulls top chunks from `superseded_by`, `amends`, and `amended_by` linked documents into context.
4. **Point-in-Time Queries (`AS_OF_DATE`):** `effective_status(as_of_date)` excludes regulations whose `effective_from` / `date` post-dates `AS_OF_DATE` and restores pre-replacement rules as `in_force` when `AS_OF_DATE` precedes the replacement circular's effective date.

---

## 7. Page-Aligned Chunking

Implemented in [chunk.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/ingest/chunk.py):
- Chunks never cross page boundaries (`chunk_size=900`, `overlap=150`, preferring paragraph/sentence breaks).
- IDs encode document number, page, and chunk index (`"{doc_no}-p{page}-c{n}"`, e.g., `"05-p7-c2"`).
- `chunk_page_text_with_offsets()` records exact `[char_start, char_end)` slice offsets into the parsed page text so downstream quote checkers validate exact page-level provenance without false cross-page attribution.

---

## 8. Hybrid Retrieval Pipeline (BM25 + Dense + RRF + Reranker)

In `Retriever.search_with_trace()` ([index.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/retrieval/index.py)):
1. **BM25 (`rank-bm25`):** `tokenize()` preserves literal regulatory identifiers (`SEBI/HO/...`, clause/section tokens like `3.2.1`, numeric algo IDs via `if token.isdigit(): return token`) and normalizes domain aliases/hyphenations. Great for exact circular numbers, dates, and statutory terms.
2. **Dense Vector Search (`BAAI/bge-base-en-v1.5`):** `LocalEmbedder` normalizes passage/query embeddings and computes cosine similarity against cached `data/index.vectors.npy`. Captures paraphrases and regulatory concepts (`"finfluencer"` vs `"association with another person"`).
3. **Reciprocal Rank Fusion (RRF, `rrf_k=60`):** Merges multiple decomposed queries and both BM25 + dense ranked lists via `1 / (rrf_k + rank)` without relying on incompatible raw score scales.
4. **Local Cross-Encoder Reranker (`Xenova/ms-marco-MiniLM-L-6-v2`):** Scores `(query, passage)` pairs jointly over only the top `rerank_candidates=40` RRF candidates, balancing precision gain against CPU latency (`~1.4–1.9s` vs `>30s` over full corpus). Degrades cleanly to RRF (`reranker_status="disabled"` or `"unavailable: ..."`) if weights are absent.

---

## 9. Structured Draft Generation

`Planner.plan()` ([planner.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/pipeline/planner.py)) passes `<evidence>` (never external memory) to the `draft` step using `DRAFT_SYSTEM` ([steps.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/pipeline/steps.py)), enforcing strict JSON output matching `plan[]`, `not_allowed[]`, and `open_questions[]`, plus prompt-injection delimiting (`<scenario>` / `<evidence>` treated as untrusted text). When initial retrieval hits thin/partial evidence, a deterministic sufficiency gate triggers `open_questions` disclosure and optional single refinement (`REFINE_OPEN_QUESTIONS`).

---

## 10. Exact Quote Verification vs. Semantic Entailment Verification

Two orthogonal checks catch two distinct failure modes:
1. **Programmatic Quote Verification (`quote_on_page` + repair):** Normalizes whitespace/smart quotes/hyphen line-breaks within the cited `(document, page)` only (never silently shifting pages unless `find_quote_page()` finds the exact quote on another retrieved evidence page). Drops invented/altered quotes before semantic verification.
2. **Semantic Entailment Verification (`VERIFY_SYSTEM`, Fail-Closed):** Checks whether the genuine verbatim quote **actually supports** the specific obligation, prohibition, threshold, or deadline asserted by the claim (rejecting a real quote that is topically irrelevant or misstated). Missing verdict IDs fail **closed** (`verdicts.get(cid) is True`), dropped claims preserve an explicit disclosure or open question, and if all verifier models fail (`semantic_verification_status = "unavailable"`), the response explicitly surfaces a disclosure `OpenQuestion` rather than claiming semantic verification passed.

---

## 11. Provider-Neutral Model Gateway & Adapters

Implemented in [providers.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/providers.py) and [gateway.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/gateway.py):
- **Adapters:** `OpenAIProvider` (`/chat/completions` for OpenAI, Gemini OpenAI-compatible endpoint, Groq, OpenRouter, Ollama/vLLM) and `AnthropicProvider` (`/v1/messages` with `x-api-key` & `anthropic-version`). Switching models/providers requires edits only in `config/models.yaml`, `config/selected.yaml`, or `.env`.
- **Error Taxonomy:** Classifies `408/409/429/500/502/503/529`, timeouts, and connection/malformed-body errors as `retryable=True` (`Retry-After` honored); `401/403/404` as non-transient immediate fallback without poisoning circuit breakers; `413` (`context_too_large`) triggers one `compact_messages()` retry; OpenRouter configs are validator-restricted to `:free` / `openrouter/free` at `$0.00`. `redact_secrets()` strips credential headers/keys from logs and errors.

---

## 12. RPM/TPM Quota Groups, Retries, Circuit Breakers & Deadlines

- **Dual Rate Limiting ([ratelimit.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/ratelimit.py) & [gateway.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/gateway.py)):** Every model call acquires a sliding 60s window ticket on **both** its shared account `quota_group` limiter (e.g., `gemini_free`, `groq_free`) and its per-model limiter via `_acquire_limiters()`, atomically calling `group_limiter.release()` if the second acquire fails (`ModelBusyError` or cancellation), checking `min(model_tpm, group_tpm)` pre-flight, and reconciling actual response tokens on both limiters.
- **Retries, Circuit Breakers & Deadlines:** Exponential backoff with full jitter bounded by `max_retries` and end-to-end request `deadline` (`REQUEST_TIMEOUT_S=180s` -> `504 UpstreamTimeoutError`). A per-model `CircuitBreaker` opens for `cooldown_s=30.0` after `threshold=5` consecutive transient failures so healthy fallbacks serve immediately without wasting deadline budget.

---

## 13. Budget Reservation, Settlement & Concurrency Atomicity

Implemented in [budget.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/llm/budget.py):
- **SQLite WAL Store (`ledger.db`):** Uses integer **nanodollars** (`NANOS_PER_USD = 1_000_000_000`) and SQLite `BEGIN IMMEDIATE` transactions across processes so concurrent async tasks and multi-process CLIs/workers cannot overspend the service budget (`TOTAL_BUDGET_USD`, default `$5.00`) or the per-request cap (`MAX_COST_PER_REQUEST_USD`, default `$1.00`). `optimize` and `evaluate` use separate per-run in-memory ledgers capped by their own `--budget-usd`.
- **Pre-Call Worst-Case Reservation:** `estimate_worst_case_cost_usd()` reserves `cost_usd(int(est_in * 1.20) + 1, max_output_tokens)` *before* HTTP dispatch. On reply, `settle()` adjusts `settled_nanos` to actual cost (falling back to conservative `reserved_max` if paid response omits usage). On post-dispatch timeout, `ambiguous_settle()` records conservative spend in `ambiguous_calls` rather than freeing reserved funds optimistically.

---

## 14. Optimizer Strategy

Implemented in [search.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/optimize/search.py) & [cli.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/optimize/cli.py):
1. **Health Probe (`probe_models_health`):** Validates each configured model with a tiny JSON check before search.
2. **Quality-Constrained Cost Minimization:** Screens `8`-scenario balanced subsets and promotes promising `(decompose, draft, verify)` candidates to full dev evaluation (`eval/scenarios.jsonl`, `n=26`), maintaining anchor/specialist beams (`beam_width=2`) across providers (`groq` for `decompose/verify`, `gemini` for `draft/verify`).
3. **Fail-Safe Selection:** Rejects trials with `semantic_verification_status == "unavailable"`, rejects failed/exploratory (`min_quality < 0.80`) overwrites of `config/selected.yaml` (`selected_best_effort.yaml` only), and stamps full provenance (`models_hash`, `prompt_hash`, `index_hash`, `dataset_hash`, `metric_version`, `git_commit`).

---

## 15. Evaluation Methodology & Frozen Metric (`v1`)

Implemented in [judge.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/evaluation/judge.py), [runner.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/evaluation/runner.py), and [caching.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/evaluation/caching.py):
- **Metric (`METRIC_VERSION = "v1"`):**
  `quality = 0.50 * key_points + 0.20 * expectations + 0.15 * citation_recall + 0.15 * faithfulness`
  where `faithfulness = 1 - unsupported_claims / total_claims` (`hallucination_rate = unsupported_claims / total_claims`). Empty responses score `0.0`.
- **Datasets:** `eval/scenarios.jsonl` (`26` dev scenarios: `11 plan`, `6 not_allowed`, `5 unsettled`, `4 amended`), `eval/scenarios_reworded.jsonl` (`26` paraphrased robustness scenarios), and completely disjoint `eval/heldout.jsonl` (`8` final test scenarios).
- **Blinded Judge & Persistent Cache:** Judge prompts never contain candidate model/provider names. `CachingGateway` persists responses in SQLite WAL `data/eval_cache.db` keyed by `(model_id, messages, max_output_tokens, json_mode, temperature, prompt_version, model_hash, index_hash, metric_version)` and is cleanly bypassed via `--no-cache`. `--frozen-selection` validates hashes strictly before evaluation.

---

## 16. API Contracts & Error Handling

- **Routes ([main.py](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/app/main.py)):**
  - `GET /healthz` -> `200 {"status": "ok"}` (liveness, zero LLM calls).
  - `GET /health` -> `200` with `ready`, `viable_models`, `retrieval` (`"hybrid"`/`"keyword"`), `reranker`, and boolean-only `credentials` presence map (zero secrets).
  - `GET /readyz` -> `200` when ready, `503` when no viable models or empty index.
  - `GET /v1/usage` -> ledger summary + `models` stats + `limiters` + `quota_groups` telemetry.
  - `POST /v1/plan` -> validates `PlanRequest` (`scenario` 10–4000 chars, optional finite `max_cost_usd > 0`), handles `Idempotency-Key` (`IdempotencyStore`: single-flight wait/replay or `409 idempotency_conflict` on payload mismatch), and returns `PlanResponse`.
- **Error Envelope:** All exceptions map deterministically to `{"error": {"type", "message", "request_id", "retryable"}}` (`400`, `402`, `409`, `429`, `502`, `503`, `504`, `500`), attaching partial `usage` when budget was spent without leaking credentials or tracebacks.

---

## 17. Client SDK Boundaries

[compliance_planner_client](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/client/pyproject.toml) (`client/src/compliance_planner_client/`) depends solely on `httpx>=0.27` and `pydantic>=2.7` with zero imports from `app`. Provides synchronous `PlannerClient` and async `AsyncPlannerClient`, automatic `Idempotency-Key` generation for safe retry of `429`/`502`/`503`/`504`/network errors (never retrying `400`/`402`/`409`), and isolated tests in `client/tests/` (`31 passed`).

---

## 18. Docker Build/Runtime & Cross-Platform Notes

- **Non-Root Container ([Dockerfile](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/Dockerfile)):** `python:3.12-slim` + `tesseract-ocr`, dedicated `appuser` (`uid/gid 10001`), installs both backend and `client` packages, runs `build-index` (full OCR across `1,736` chunks) and pre-warms `index.vectors.npy` + MiniLM weights into `/srv/data` during `docker build`, owns `/srv/state` & `/srv/data`, binds `0.0.0.0:8000` with exec-form `CMD`.
- **Compose ([docker-compose.yml](file:///C:/Users/parth/Desktop/NubraSubmissionFinal/Nubra/docker-compose.yml)):** Optional `.env` (`required: false`), named volume `planner-state:/srv/state` persisting SQLite WAL DBs cleanly across restarts, and `./config:/srv/config` + `./reports:/srv/reports` mounts. Container startup works even with zero API keys (`/healthz=200`, `/health ready=false`, `/v1/plan=503`). Tested on Windows 11 host (`Python 3.14.5`) and Linux `amd64` Docker container (`Python 3.12.16`) + GitHub Actions CI (`ubuntu-latest`, Python `3.11`/`3.12`).

---

## 19. Failure Modes & Handling Summary

| Condition | Code Handling | Result / Status |
|---|---|---|
| Transient `429/500/502/503/529` / timeout | Bounded exponential jitter + `Retry-After` -> next model in `selected.yaml` chain | Succeeds on fallback or `503`/`504` |
| Dead model (`>= 5` consecutive transient errors) | `CircuitBreaker` opens for `30s` | Skips dead model immediately |
| Missing/invalid keys (`0` viable models) | Skips uncredentialed models; `/readyz` & `/v1/plan` fail closed | `503 service_unavailable` / `upstream_unavailable` |
| `413` / prompt exceeds `context_window` or TPM | Compacts evidence once (`compact_messages`) or routes around low-TPM models (`8k` Groq) | Routes to higher-TPM Gemini draft model |
| Hallucinated/mismatched quote or failed semantic check | Quote normalized match -> repair or drop; missing/false verify verdicts fail closed | Dropped claims disclosed in `open_questions` |
| Concurrent burst exceeding `$5.00` or request cap | SQLite WAL `BEGIN IMMEDIATE` reservation rejects before HTTP | `402 budget_exceeded` (never overspends) |

---

## 20. Known Limitations & Explicit Trade-Offs

- **Free-Tier RPM/RPD & Burst Latency:** Gemini (`15 RPM` per model) and Groq (`8,000 TPM`) free tiers throttle large parallel bursts (`19/25` `200 OK` + `6/25` `504` in real 25-req burst stress test) and experience upstream `503 UNAVAILABLE` latency spikes (`p50 ~77s` during high demand vs `~14–17s` normal).
- **8-Scenario Held-Out Size:** Only `8` unseen held-out scenarios fit comfortably inside free-tier quotas (`0.873` quality, `±` stochastic variance compared to `0.884` baseline); a larger `30–50` scenario benchmark under paid tiers is a natural next step.
- **CPU Cross-Encoder Throughput:** MiniLM reranking adds `~1.4–1.6s` per query on CPU (`pool=40`); GPU inference or ONNX quantization would cut retrieval latency sharply.
- **Host Windows Tesseract:** Windows host lacks `tesseract` binary locally (`ocr_overrides.yaml` recovers audited Doc 03 clauses; Docker/Linux runs full live Tesseract OCR across all pages).
