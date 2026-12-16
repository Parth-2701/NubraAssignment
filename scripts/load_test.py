from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import yaml
from compliance_planner_client import AsyncPlannerClient, PlannerError

from app.config import REAL_LOAD_MAX_BUDGET_USD, Settings
from app.main import build_container, create_app
from tests.fake_llm import FakeLLM


def load_scenarios(path: Path, count: int) -> list[str]:
    texts = [json.loads(line)["scenario"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [texts[i % len(texts)] for i in range(count)]


def _percentile(ordered: list[float], q: float) -> float:
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def _summarize_model_stats(before: dict, after: dict) -> dict[str, dict[str, int]]:
    delta: dict[str, dict[str, int]] = {}
    for mid, cur in after.items():
        prev = before.get(mid, {})
        row = {
            k: int(cur.get(k, 0)) - int(prev.get(k, 0))
            for k in ("calls", "retries", "fallbacks", "failures")
        }
        if any(row.values()):
            delta[mid] = row
    return delta


async def run_load(args: argparse.Namespace) -> tuple[int, str]:
    scenarios = load_scenarios(args.eval, args.requests)
    lines: list[str] = []

    if args.provider == "fake":
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            models_cfg = {
                "models": [
                    {
                        "id": "fake-primary",
                        "api": "openai",
                        "base_url": "https://fake-openai.test/v1",
                        "api_key_env": "FAKE_KEY",
                        "model": "fake-primary-model",
                        "price_per_million_tokens": {"input": 0.10, "output": 0.40},
                        "limits": {"requests_per_minute": 5000, "tokens_per_minute": 50_000_000},
                    },
                    {
                        "id": "fake-backup",
                        "api": "anthropic",
                        "base_url": "https://fake-anthropic.test",
                        "api_key_env": "FAKE_KEY_B",
                        "model": "fake-backup-model",
                        "price_per_million_tokens": {"input": 0.25, "output": 1.00},
                        "limits": {"requests_per_minute": 5000, "tokens_per_minute": 50_000_000},
                    },
                ]
            }
            models_path = tmp_dir / "models.yaml"
            selected_path = tmp_dir / "selected.yaml"
            models_path.write_text(yaml.safe_dump(models_cfg), encoding="utf-8")
            selected_path.write_text(
                yaml.safe_dump(
                    {
                        "steps": {"decompose": "fake-primary", "draft": "fake-primary", "verify": "fake-primary"},
                        "fallbacks": {
                            "decompose": ["fake-backup"],
                            "draft": ["fake-backup"],
                            "verify": ["fake-backup"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            import os

            old_a, old_b = os.environ.get("FAKE_KEY"), os.environ.get("FAKE_KEY_B")
            os.environ["FAKE_KEY"] = "fake-a"
            os.environ["FAKE_KEY_B"] = "fake-b"
            try:
                settings = Settings(
                    models_config=models_path,
                    selected_config=selected_path,
                    documents_config=Path("config/documents.yaml"),
                    index_path=Path("data/index.json"),
                    ledger_path=tmp_dir / "ledger.db",
                    idempotency_db_path=tmp_dir / "idempotency.db",
                    total_budget_usd=5.00,
                    max_cost_per_request_usd=args.max_cost_usd or 0.10,
                    max_retries=2,
                    retrieval_k=14,
                    reranker_enabled=False,
                    embedding_model="",
                )
                fake = FakeLLM(fail_rate=args.fault_rate, fail_status=503, seed=42)
                container = build_container(settings, transport=fake.transport())
                app = create_app(container)
                transport = httpx.ASGITransport(app=app)
                try:
                    async with AsyncPlannerClient(
                        "http://testserver",
                        timeout=args.timeout,
                        max_retries=1,
                        transport=transport,
                    ) as client:
                        rc, summary_lines = await _execute_client_burst(
                            client,
                            scenarios,
                            args,
                            label=f"[FAKE-PROVIDER STRESS TEST] requests={args.requests} injected_fault_rate={args.fault_rate:.0%}",
                        )
                finally:
                    await container.gateway.aclose()
                    container.ledger.close()
                    container.idempotency.close()
                lines.extend(summary_lines)
                return rc, "\n".join(lines)
            finally:
                if old_a is None:
                    os.environ.pop("FAKE_KEY", None)
                else:
                    os.environ["FAKE_KEY"] = old_a
                if old_b is None:
                    os.environ.pop("FAKE_KEY_B", None)
                else:
                    os.environ["FAKE_KEY_B"] = old_b

    async with AsyncPlannerClient(args.url, timeout=args.timeout, max_retries=0) as client:
        usage_before = await client.usage()
        before_ledger = usage_before["ledger"]
        global_rem = float(before_ledger.get("remaining_usd", 0.0))
        per_req = args.max_cost_usd or 0.02
        worst_case = args.requests * per_req
        if global_rem < 0.05:
            msg = f"ABORTED real load test: global remaining budget ${global_rem:.4f} too low for safe dispatch"
            return 2, msg
        if worst_case > args.max_spend_usd:
            per_req = round(args.max_spend_usd / args.requests, 6)
        rc, summary_lines = await _execute_client_burst(
            client,
            scenarios,
            args,
            per_request_cap=per_req,
            label=f"[REAL-PROVIDER LOAD TEST] url={args.url} requests={args.requests} max_spend_usd=${args.max_spend_usd:.2f}",
        )
        return rc, "\n".join(summary_lines)


async def _execute_client_burst(
    client: AsyncPlannerClient,
    scenarios: list[str],
    args: argparse.Namespace,
    *,
    per_request_cap: float | None = None,
    label: str,
) -> tuple[int, list[str]]:
    cap = per_request_cap if per_request_cap is not None else args.max_cost_usd
    before_usage = await client.usage()
    before_ledger = before_usage["ledger"]
    before_models = before_usage.get("models", {})
    statuses: Counter[str] = Counter()
    latencies: list[float] = []
    reported_cost = 0.0

    async def one(text: str) -> None:
        nonlocal reported_cost
        started = time.perf_counter()
        try:
            response = await client.plan(text, max_cost_usd=cap)
            reported_cost += response.usage.cost_usd
            statuses["200"] += 1
        except PlannerError as exc:
            statuses[f"{exc.status_code} {exc.error_type}"] += 1
        latencies.append((time.perf_counter() - started) * 1000)

    started = time.perf_counter()
    await asyncio.gather(*(one(s) for s in scenarios))
    wall = time.perf_counter() - started
    after_usage = await client.usage()
    after_ledger = after_usage["ledger"]
    after_models = after_usage.get("models", {})
    limiters = after_usage.get("limiters", {})

    latencies.sort()
    ledger_delta = float(after_ledger["spent_usd"]) - float(before_ledger["spent_usd"])
    delta_models = _summarize_model_stats(before_models, after_models)
    cost_match = abs(reported_cost - ledger_delta) < 1e-5 if statuses["200"] == len(scenarios) else None
    lines = [
        label,
        f"requests: {len(scenarios)} in parallel, wall time {wall:.1f}s",
        f"status: {dict(statuses)}",
        f"latency p50 {_percentile(latencies, 0.5):.0f} ms, p95 {_percentile(latencies, 0.95):.0f} ms",
        f"cost reported by responses ${reported_cost:.6f}; ledger delta ${ledger_delta:.6f}; "
        f"total ledger ${after_ledger['spent_usd']:.6f} / ${after_ledger['total_budget_usd']:.2f}; "
        f"match={cost_match if cost_match is not None else 'partial (some failed)'}",
        f"gateway model deltas: {json.dumps(delta_models)}",
        f"limiter telemetry: {json.dumps(limiters)}",
    ]
    ok = (
        float(after_ledger["spent_usd"]) <= float(after_ledger["total_budget_usd"]) + 1e-9
        and (args.provider != "real" or ledger_delta <= args.max_spend_usd + 1e-6)
        and (args.provider != "fake" or statuses["200"] == len(scenarios))
    )
    return (0 if ok else 1), lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fire parallel /v1/plan requests and verify fault recovery & ledger integrity.")
    p.add_argument("--provider", choices=["fake", "real"], default="real")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=25)
    p.add_argument("--eval", type=Path, default=Path("eval/scenarios.jsonl"))
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--max-spend-usd", type=float, default=REAL_LOAD_MAX_BUDGET_USD)
    p.add_argument("--fault-rate", type=float, default=0.25)
    p.add_argument("--timeout", type=float, default=200.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.max_spend_usd <= 0 or args.max_spend_usd > REAL_LOAD_MAX_BUDGET_USD:
        p.error(f"--max-spend-usd must be > 0 and <= {REAL_LOAD_MAX_BUDGET_USD:.2f}")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rc, report = asyncio.run(run_load(args))
    print(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    sys.exit(rc)


if __name__ == "__main__":
    main()
