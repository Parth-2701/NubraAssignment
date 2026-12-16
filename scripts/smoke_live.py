"""Bounded live smoke check (`--requests 1` by default) for the compliance planner API."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from compliance_planner_client import AsyncPlannerClient, PlannerError

from app.config import REAL_LOAD_MAX_BUDGET_USD, get_settings
from app.main import build_container, create_app

DEFAULT_SCENARIO = (
    "As an NSE broker launching a new execution algo for retail clients, "
    "what mandatory approvals and Algo ID registrations are required?"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a bounded live smoke check against Compliance Planner")
    p.add_argument("--url", default="", help="Optional running server URL (e.g. http://127.0.0.1:8000); omit to run in-process")
    p.add_argument("--requests", type=int, default=1, help="Number of smoke requests to execute (1..5, default 1)")
    p.add_argument(
        "--max-cost-usd",
        type=float,
        default=0.05,
        help=f"Per-request cost ceiling in USD (<= {REAL_LOAD_MAX_BUDGET_USD:.2f})",
    )
    p.add_argument("--scenario", default=DEFAULT_SCENARIO, help="Compliance scenario text")
    p.add_argument("--timeout", type=float, default=180.0, help="Client timeout in seconds")
    args = p.parse_args(argv)
    if args.requests < 1 or args.requests > 5:
        p.error("--requests must be between 1 and 5 for smoke verification")
    if args.max_cost_usd <= 0 or args.max_cost_usd > REAL_LOAD_MAX_BUDGET_USD:
        p.error(f"--max-cost-usd must be within (0, {REAL_LOAD_MAX_BUDGET_USD:.2f}]")
    return args


async def _run_with_client(client: AsyncPlannerClient, args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    health = await client._request("GET", "/health")
    if not health.get("ready"):
        return 1, {"ok": False, "error": "server not ready", "health": health}

    usage_before = await client.usage()
    remaining_before = float(usage_before.get("ledger", {}).get("remaining_usd", 0.0))
    if remaining_before < args.max_cost_usd:
        return 2, {
            "ok": False,
            "error": f"insufficient global budget remaining (${remaining_before:.4f} < ${args.max_cost_usd:.4f})",
        }

    results: list[dict[str, Any]] = []
    for i in range(args.requests):
        idem_key = f"smoke-live-{uuid.uuid4().hex[:12]}"
        try:
            resp = await client.plan(
                args.scenario,
                max_cost_usd=args.max_cost_usd,
                idempotency_key=idem_key,
            )
            results.append(
                {
                    "index": i + 1,
                    "status": 200,
                    "plan_steps": len(resp.plan),
                    "not_allowed": len(resp.not_allowed),
                    "open_questions": len(resp.open_questions),
                    "cost_usd": resp.usage.cost_usd,
                    "latency_ms": resp.usage.latency_ms,
                    "models": [m.model for m in resp.usage.models],
                }
            )
        except PlannerError as exc:
            results.append(
                {
                    "index": i + 1,
                    "status": exc.status_code,
                    "error_type": exc.error_type,
                    "message": exc.message,
                }
            )
            return 1, {"ok": False, "health": health, "results": results}

    usage_after = await client.usage()
    return 0, {
        "ok": True,
        "requests": args.requests,
        "health_ready": health.get("ready"),
        "credentials": health.get("credentials"),
        "results": results,
        "ledger_remaining_usd": usage_after.get("ledger", {}).get("remaining_usd"),
    }


async def run_smoke(args: argparse.Namespace, *, transport: httpx.AsyncBaseTransport | None = None) -> tuple[int, dict[str, Any]]:
    if args.url:
        async with AsyncPlannerClient(args.url, timeout=args.timeout, max_retries=0, transport=transport) as client:
            return await _run_with_client(client, args)

    settings = get_settings()
    container = build_container(settings, transport=transport)
    app = create_app(container)
    asgi = httpx.ASGITransport(app=app)
    try:
        async with AsyncPlannerClient("http://smoke-local", timeout=args.timeout, max_retries=0, transport=asgi) as client:
            return await _run_with_client(client, args)
    finally:
        await container.gateway.aclose()
        container.ledger.close()
        container.idempotency.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    code, payload = asyncio.run(run_smoke(args))
    print(json.dumps(payload, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
