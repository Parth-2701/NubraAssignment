from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from compliance_planner_client import AsyncPlannerClient, PlannerError


def load_scenarios(path: Path, count: int) -> list[str]:
    texts = [json.loads(line)["scenario"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [texts[i % len(texts)] for i in range(count)]


async def main() -> None:
    p = argparse.ArgumentParser(description="Fire parallel /v1/plan requests and check cost accounting.")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--eval", type=Path, default=Path("eval/scenarios.jsonl"))
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--timeout", type=float, default=200.0)
    args = p.parse_args()

    scenarios = load_scenarios(args.eval, args.requests)
    async with AsyncPlannerClient(args.url, timeout=args.timeout, max_retries=0) as client:
        before = (await client.usage())["ledger"]
        statuses: Counter[str] = Counter()
        latencies: list[float] = []
        reported_cost = 0.0

        async def one(text: str) -> None:
            nonlocal reported_cost
            started = time.perf_counter()
            try:
                response = await client.plan(text, max_cost_usd=args.max_cost_usd)
                reported_cost += response.usage.cost_usd
                statuses["200"] += 1
            except PlannerError as exc:
                statuses[f"{exc.status_code} {exc.error_type}"] += 1
            latencies.append((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        await asyncio.gather(*(one(s) for s in scenarios))
        wall = time.perf_counter() - started
        after = (await client.usage())["ledger"]

    latencies.sort()
    ledger_delta = after["spent_usd"] - before["spent_usd"]
    print(f"requests: {args.requests} in parallel, wall time {wall:.1f}s")
    print(f"status: {dict(statuses)}")
    print(f"latency p50 {latencies[len(latencies) // 2]:.0f} ms, p95 {latencies[int(len(latencies) * 0.95) - 1]:.0f} ms")
    print(f"cost reported by responses ${reported_cost:.6f}; ledger delta ${ledger_delta:.6f}; "
          f"match={abs(reported_cost - ledger_delta) < 1e-6 if statuses['200'] == args.requests else 'n/a (some failed)'}")


if __name__ == "__main__":
    asyncio.run(main())
