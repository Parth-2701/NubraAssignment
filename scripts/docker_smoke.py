"""Clean-clone Docker build, non-root runtime, and no-key/test smoke verification."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify non-root Docker build and no-key clean-clone behavior")
    p.add_argument("--image", default="nubra-planner:hardening-smoke", help="Docker image tag to build/inspect")
    p.add_argument("--port", type=int, default=18000, help="Host port mapped to container 8000 for smoke run")
    p.add_argument("--skip-build", action="store_true", help="Reuse existing --image instead of building")
    p.add_argument("--run-tests", action="store_true", help="Also run `pytest -q tests -m 'not live'` inside the container")
    return p.parse_args(argv)


def _run(cmd: list[str], *, cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=check)


def check_compose_without_dotenv() -> None:
    """Validate docker-compose.yml in an empty directory without any .env file."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        shutil.copy2(ROOT / "docker-compose.yml", tmp_dir / "docker-compose.yml")
        res = _run(["docker", "compose", "config", "--quiet"], cwd=tmp_dir, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"docker compose config --quiet failed without .env: {res.stderr.strip()}")


def wait_for_healthz(base_url: str, timeout_s: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/healthz", timeout=2.0)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Container failed to pass /healthz within {timeout_s}s: {last_err}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    check_compose_without_dotenv()

    if not args.skip_build:
        build = subprocess.run(["docker", "build", "-t", args.image, "."], cwd=str(ROOT), check=False)
        if build.returncode != 0:
            return build.returncode

    cid = ""
    base_url = f"http://127.0.0.1:{args.port}"
    report: dict[str, Any] = {"image": args.image, "compose_without_dotenv": True}
    try:
        # Boot isolated container with zero .env and zero API keys.
        started = _run(
            [
                "docker", "run", "-d", "--rm",
                "-p", f"{args.port}:8000",
                "-e", "LEDGER_PATH=/srv/state/ledger.db",
                "-e", "IDEMPOTENCY_DB_PATH=/srv/state/idempotency.db",
                args.image,
            ]
        )
        cid = started.stdout.strip()
        report["healthz"] = wait_for_healthz(base_url, timeout_s=30.0)

        uid = _run(["docker", "exec", cid, "id", "-u"]).stdout.strip()
        user = _run(["docker", "exec", cid, "whoami"]).stdout.strip()
        writable = _run(["docker", "exec", cid, "sh", "-c", "test -w /srv/state && test -w /srv/data/models && echo ok"]).stdout.strip()
        env_absent = _run(["docker", "exec", cid, "sh", "-c", "test ! -e /srv/.env && echo absent"]).stdout.strip()

        health = httpx.get(f"{base_url}/health", timeout=5.0)
        readyz = httpx.get(f"{base_url}/readyz", timeout=5.0)
        usage = httpx.get(f"{base_url}/v1/usage", timeout=5.0)
        plan = httpx.post(
            f"{base_url}/v1/plan",
            json={"scenario": "As an NSE broker, what approval is needed to deploy an execution algo?"},
            timeout=10.0,
        )

        assert uid != "0" and user == "appuser", f"expected non-root appuser, got uid={uid} user={user}"
        assert writable == "ok", f"state/cache dirs not writable: {writable!r}"
        assert env_absent == "absent", "unexpected .env found inside built image"
        assert health.status_code == 200 and health.json()["ready"] is False
        assert not health.json()["viable_models"]
        assert readyz.status_code == 503
        assert usage.status_code == 200 and "quota_groups" in usage.json()
        assert plan.status_code == 503

        report.update(
            {
                "uid": uid,
                "user": user,
                "state_and_cache_writable": True,
                "dotenv_in_image": False,
                "no_key_health_ready": health.json()["ready"],
                "no_key_readyz_status": readyz.status_code,
                "no_key_plan_status": plan.status_code,
                "retrieval": health.json().get("retrieval"),
                "reranker": health.json().get("reranker"),
            }
        )
    finally:
        if cid:
            _run(["docker", "rm", "-f", cid], check=False)

    if args.run_tests:
        t_res = subprocess.run(
            ["docker", "run", "--rm", args.image, "pytest", "-q", "tests", "-m", "not live"],
            cwd=str(ROOT),
            check=False,
        )
        report["container_pytest_exit"] = t_res.returncode
        if t_res.returncode != 0:
            print(json.dumps(report, indent=2))
            return t_res.returncode

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
