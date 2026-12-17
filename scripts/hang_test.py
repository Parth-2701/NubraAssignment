from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import yaml

from app.config import PIPELINE_STEPS, Settings, get_settings, load_models, load_selected
from app.main import build_container, create_app

HANG_ID = "hang-primary"
HANG_KEY_ENV = "HANG_TEST_DUMMY_KEY"
HANG_STEPS = ("decompose", "draft", "verify")


class HangServer:
    def __init__(self) -> None:
        self.server: asyncio.AbstractServer | None = None
        self.writers: list[asyncio.StreamWriter] = []
        self.connections = 0
        self.port = 0

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        self.writers.append(writer)
        try:
            while await reader.read(65536):
                pass
        except (ConnectionError, asyncio.CancelledError):
            pass

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self.port

    async def stop(self) -> None:
        for writer in self.writers:
            writer.close()
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


def hang_model(port: int) -> dict[str, Any]:
    return {
        "id": HANG_ID,
        "enabled": True,
        "api": "openai",
        "base_url": f"http://127.0.0.1:{port}/v1",
        "api_key_env": HANG_KEY_ENV,
        "model": "hang-model",
        "price_per_million_tokens": {"input": 0.05, "output": 0.20},
        "limits": {"requests_per_minute": 600, "tokens_per_minute": 2_000_000},
        "timeout_s": 120,
        "roles": ["decompose", "draft", "verify"],
    }


def write_hang_configs(tmp: Path, models_path: Path, selected_path: Path, port: int) -> tuple[Path, Path]:
    raw = yaml.safe_load(models_path.read_text(encoding="utf-8"))
    real = load_models(models_path)
    selected = load_selected(selected_path, real)
    usable = {m.id for m in real.models if m.enabled and m.api_key()}
    if not usable:
        raise SystemExit("hang test needs at least one real model with an API key in .env")
    raw["models"] = [hang_model(port), *raw["models"]]
    models_out = tmp / "models.yaml"
    models_out.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    steps = {step: HANG_ID for step in PIPELINE_STEPS}
    fallbacks = {
        step: [mid for mid in [selected.steps[step], *selected.fallbacks.get(step, [])] if mid in usable]
        for step in PIPELINE_STEPS
    }
    selected_out = tmp / "selected.yaml"
    selected_out.write_text(yaml.safe_dump({"steps": steps, "fallbacks": fallbacks}, sort_keys=False), encoding="utf-8")
    return models_out, selected_out


def judge_result(status: int, body: dict[str, Any], wall_s: float, deadline_s: float) -> tuple[bool, list[str]]:
    plan = body.get("plan") or []
    not_allowed = body.get("not_allowed") or []
    open_questions = body.get("open_questions") or []
    used = body.get("usage", {}).get("models", [])
    by_step = {u["step"]: u["model"] for u in used}
    backup_all = bool(by_step) and all(by_step.get(s) not in (None, HANG_ID) for s in HANG_STEPS)
    non_empty = bool(plan or not_allowed)
    checks = {
        "status 200": status == 200,
        "answer non-empty": non_empty,
        "backup answered every step": backup_all,
        "wall time below deadline": wall_s < deadline_s,
    }
    ok = all(checks.values())
    lines = [
        f"wall time: {wall_s:.1f}s (request deadline {deadline_s:.0f}s)",
        f"status: {status}",
        f"plan non-empty: {'yes' if plan else 'no'} ({len(plan)}), "
        f"not_allowed non-empty: {'yes' if not_allowed else 'no'} ({len(not_allowed)}), "
        f"open_questions non-empty: {'yes' if open_questions else 'no'} ({len(open_questions)})",
        f"models per step: {json.dumps(by_step)}",
    ]
    lines += [f"check {name}: {'yes' if value else 'NO'}" for name, value in checks.items()]
    lines.append("HANG TEST: PASS" if ok else "HANG TEST: FAIL")
    return ok, lines


async def run_dry() -> int:
    base = get_settings()
    server = HangServer()
    port = await server.start()
    previous = os.environ.get(HANG_KEY_ENV)
    os.environ[HANG_KEY_ENV] = "dummy-key"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            models_path, selected_path = write_hang_configs(Path(tmp), base.models_config, base.selected_config, port)
            models = load_models(models_path)
            selected = load_selected(selected_path, models)
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            try:
                await asyncio.wait_for(reader.read(1), timeout=1.0)
                silent = False
            except asyncio.TimeoutError:
                silent = True
            writer.close()
            await asyncio.sleep(0.05)
            print(f"hang server on port {port}: connections={server.connections}, never replies={silent}")
            for step in PIPELINE_STEPS:
                print(f"{step}: primary={selected.steps[step]} fallbacks={selected.fallbacks[step]}")
            return 0 if silent and server.connections == 1 and selected.steps["draft"] == HANG_ID else 1
    finally:
        await server.stop()
        if previous is None:
            os.environ.pop(HANG_KEY_ENV, None)
        else:
            os.environ[HANG_KEY_ENV] = previous


async def run_hang(scenario: str, out: Path) -> int:
    base = get_settings()
    server = HangServer()
    port = await server.start()
    previous = os.environ.get(HANG_KEY_ENV)
    os.environ[HANG_KEY_ENV] = "dummy-key"
    container = None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        try:
            models_path, selected_path = write_hang_configs(tmp_dir, base.models_config, base.selected_config, port)
            settings: Settings = base.model_copy(
                update={
                    "models_config": models_path,
                    "selected_config": selected_path,
                    "ledger_path": tmp_dir / "ledger.db",
                    "idempotency_db_path": tmp_dir / "idempotency.db",
                }
            )
            container = build_container(settings)
            transport = httpx.ASGITransport(app=create_app(container))
            started = time.perf_counter()
            async with httpx.AsyncClient(
                transport=transport, base_url="http://planner", timeout=settings.request_timeout_s + 60
            ) as client:
                response = await client.post("/v1/plan", json={"scenario": scenario})
            wall = time.perf_counter() - started
            try:
                body = response.json()
            except ValueError:
                body = {}
            ok, lines = judge_result(response.status_code, body, wall, settings.request_timeout_s)
            lines.insert(0, f"hang server connections received: {server.connections}")
        finally:
            if container is not None:
                await container.gateway.aclose()
                container.ledger.close()
                container.idempotency.close()
            await server.stop()
            if previous is None:
                os.environ.pop(HANG_KEY_ENV, None)
            else:
                os.environ[HANG_KEY_ENV] = previous
    report = "\n".join(["[HANG TEST] primary model accepts connections and never replies", *lines])
    print(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")
    return 0 if ok else 1


def first_scenario(path: Path) -> str:
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])["scenario"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prove that a hung primary model still gets a full answer from the backup.")
    parser.add_argument("--eval", type=Path, default=ROOT / "eval" / "scenarios.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "hang_test.txt")
    parser.add_argument("--dry", action="store_true", help="only start the hanging server and validate the temporary config")
    args = parser.parse_args(argv)
    if args.dry:
        sys.exit(asyncio.run(run_dry()))
    sys.exit(asyncio.run(run_hang(first_scenario(args.eval), args.out)))


if __name__ == "__main__":
    main()
