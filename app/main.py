from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import ModelsFile, SelectedFile, Settings, get_settings, load_models, load_selected
from app.errors import PlannerError, UpstreamTimeoutError
from app.idempotency import IdempotencyStore, hash_payload
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.pipeline.planner import Planner
from app.retrieval.embeddings import make_embedder
from app.retrieval.index import Retriever
from app.retrieval.rerank import make_reranker
from app.schemas import PlanRequest, PlanResponse

log = logging.getLogger("compliance_planner")


@dataclass
class Container:
    settings: Settings
    models: ModelsFile
    selected: SelectedFile
    ledger: BudgetLedger
    gateway: LLMGateway
    planner: Planner
    idempotency: IdempotencyStore


def build_container(settings: Settings, transport=None) -> Container:
    models = load_models(settings.models_config)
    selected = load_selected(settings.selected_config, models)
    ledger = BudgetLedger(settings.total_budget_usd, settings.ledger_path, stage="serve")
    gateway = LLMGateway(models, settings, transport=transport)
    reranker, reranker_status = make_reranker(settings)
    retriever = Retriever.load(
        settings.index_path,
        embedder=make_embedder(settings),
        reranker=reranker,
        reranker_status=reranker_status,
    )
    idem_path = (
        settings.ledger_path.with_name("idempotency.db")
        if settings.ledger_path.parent != settings.idempotency_db_path.parent
        else settings.idempotency_db_path
    )
    idempotency = IdempotencyStore(idem_path)
    return Container(settings, models, selected, ledger, gateway, Planner(gateway, retriever, settings), idempotency)


def error_response(
    status: int,
    error_type: str,
    message: str,
    *,
    request_id: str = "",
    retryable: bool = False,
    budget: RequestBudget | None = None,
) -> JSONResponse:
    content: dict[str, object] = {
        "error": {
            "type": error_type,
            "message": message,
            "request_id": request_id,
            "retryable": retryable,
        }
    }
    if budget is not None and (budget.calls or budget.ambiguous_calls or budget.spent_nanos > 0):
        content["usage"] = {
            "cost_usd": round(budget.spent_usd, 8),
            "input_tokens": budget.input_tokens,
            "output_tokens": budget.output_tokens,
        }
    headers = {"X-Request-ID": request_id} if request_id else {}
    return JSONResponse(status_code=status, content=content, headers=headers)


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "container", None) is None:
            app.state.container = build_container(get_settings())
        yield
        await app.state.container.gateway.aclose()
        app.state.container.ledger.close()
        app.state.container.idempotency.close()

    app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)
    app.state.container = container

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        request.state.budget = None
        response = await call_next(request)
        response.headers.setdefault("X-Request-ID", req_id)
        return response

    @app.exception_handler(PlannerError)
    async def planner_error(request: Request, exc: PlannerError) -> JSONResponse:
        return error_response(
            exc.status_code,
            exc.error_type,
            exc.message,
            request_id=getattr(request.state, "request_id", ""),
            retryable=exc.retryable,
            budget=getattr(request.state, "budget", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return error_response(
            400,
            "invalid_request",
            f"{where}: {first.get('msg', 'invalid request')}".strip(": "),
            request_id=getattr(request.state, "request_id", ""),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        etype = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error_response(
            exc.status_code,
            etype,
            str(exc.detail),
            request_id=getattr(request.state, "request_id", ""),
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error request_id=%s", getattr(request.state, "request_id", ""))
        return error_response(
            500,
            "internal_error",
            "internal server error",
            request_id=getattr(request.state, "request_id", ""),
            budget=getattr(request.state, "budget", None),
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    async def health(request: Request) -> dict:
        c: Container = request.app.state.container
        viable = [m.id for m in c.models.enabled_models() if c.gateway.is_available(m)]
        credentials = {
            env_name: any(c.gateway.is_available(m) for m in c.models.models if m.api_key_env == env_name)
            for env_name in sorted({m.api_key_env for m in c.models.models if m.api_key_env})
        }
        return {
            "status": "ok",
            "ready": bool(viable) and len(c.planner.retriever.chunks) > 0,
            "viable_models": viable,
            "models": [m.id for m in c.models.models],
            "selected": c.selected.steps,
            "retrieval": "hybrid" if c.planner.retriever.hybrid else "keyword",
            "reranker": c.planner.retriever.reranker_status,
            "credentials": credentials,
        }

    @app.get("/readyz")
    async def readyz(request: Request):
        c: Container = request.app.state.container
        viable = [m.id for m in c.models.enabled_models() if c.gateway.is_available(m)]
        if not viable or not c.planner.retriever.chunks:
            return error_response(
                503,
                "service_unavailable",
                "no viable credentialed models or index empty",
                request_id=getattr(request.state, "request_id", ""),
                retryable=True,
            )
        return {"status": "ready", "viable_models": viable}

    @app.get("/v1/usage")
    async def usage(request: Request) -> dict:
        c: Container = request.app.state.container
        return {
            "ledger": c.ledger.snapshot(),
            "models": c.gateway.stats(),
            "limiters": c.gateway.limiter_stats(),
            "quota_groups": c.gateway.quota_group_stats(),
        }

    @app.post("/v1/plan", response_model=PlanResponse)
    async def plan(body: PlanRequest, request: Request) -> PlanResponse | JSONResponse:
        c: Container = request.app.state.container
        req_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
        idem_key = (request.headers.get("Idempotency-Key") or "").strip()
        payload_hash = hash_payload(body.model_dump(exclude_none=True)) if idem_key else ""

        if idem_key:
            action, status, cached_body = await c.idempotency.acquire_or_replay(idem_key, payload_hash)
            if action == "replay" and cached_body is not None:
                return JSONResponse(status_code=status, content=cached_body, headers={"X-Request-ID": req_id, "X-Idempotent-Replay": "true"})

        cap = c.settings.max_cost_per_request_usd
        if body.max_cost_usd is not None:
            cap = min(cap, body.max_cost_usd)
        budget = RequestBudget(cap, c.ledger, request_id=req_id, stage="serve")
        request.state.budget = budget
        deadline = time.monotonic() + c.settings.request_timeout_s
        try:
            result = await asyncio.wait_for(
                c.planner.plan(body.scenario, c.selected, budget, deadline=deadline),
                timeout=c.settings.request_timeout_s,
            )
        except TimeoutError as exc:
            if idem_key:
                c.idempotency.abort(idem_key)
            raise UpstreamTimeoutError(f"request exceeded {c.settings.request_timeout_s:.0f} s") from exc
        except BaseException:
            if idem_key:
                c.idempotency.abort(idem_key)
            raise

        if idem_key:
            c.idempotency.complete(idem_key, 200, result.model_dump())
        return result

    return app


app = create_app()