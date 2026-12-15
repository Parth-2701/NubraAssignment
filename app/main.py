from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import ModelsFile, SelectedFile, Settings, get_settings, load_models, load_selected
from app.errors import PlannerError, UpstreamTimeoutError
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.gateway import LLMGateway
from app.pipeline.planner import Planner
from app.retrieval.embeddings import make_embedder
from app.retrieval.index import Retriever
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


def build_container(settings: Settings, transport=None) -> Container:
    models = load_models(settings.models_config)
    selected = load_selected(settings.selected_config, models)
    ledger = BudgetLedger(settings.total_budget_usd, settings.ledger_path)
    gateway = LLMGateway(models, settings, transport=transport)
    retriever = Retriever.load(settings.index_path, embedder=make_embedder(settings))
    return Container(settings, models, selected, ledger, gateway, Planner(gateway, retriever, settings))


def error_response(status: int, error_type: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": error_type, "message": message}})


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "container", None) is None:
            app.state.container = build_container(get_settings())
        yield
        await app.state.container.gateway.aclose()

    app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)
    app.state.container = container

    @app.exception_handler(PlannerError)
    async def planner_error(_: Request, exc: PlannerError) -> JSONResponse:
        return error_response(exc.status_code, exc.error_type, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return error_response(400, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}".strip(": "))

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return error_response(500, "internal_error", "internal server error")

    @app.get("/health")
    @app.get("/healthz")
    async def healthz(request: Request) -> dict:
        c: Container = request.app.state.container
        return {
            "status": "ok",
            "models": [m.id for m in c.models.models],
            "selected": c.selected.steps,
            "retrieval": "hybrid" if c.planner.retriever.hybrid else "keyword",
        }

    @app.get("/v1/usage")
    async def usage(request: Request) -> dict:
        c: Container = request.app.state.container
        return {"ledger": c.ledger.snapshot(), "models": c.gateway.stats()}

    @app.post("/v1/plan", response_model=PlanResponse)
    async def plan(body: PlanRequest, request: Request) -> PlanResponse:
        c: Container = request.app.state.container
        cap = c.settings.max_cost_per_request_usd
        if body.max_cost_usd is not None:
            cap = min(cap, body.max_cost_usd)
        budget = RequestBudget(cap, c.ledger)
        try:
            return await asyncio.wait_for(
                c.planner.plan(body.scenario, c.selected, budget), timeout=c.settings.request_timeout_s
            )
        except TimeoutError as exc:
            raise UpstreamTimeoutError(f"request exceeded {c.settings.request_timeout_s:.0f} s") from exc

    return app


app = create_app()
