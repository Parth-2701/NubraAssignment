from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from app.config import ROOT
from scripts import docker_smoke


def test_dockerfile_non_root_and_exec_cmd():
    dockerfile = ROOT / "Dockerfile"
    if not dockerfile.exists():
        pytest.skip("Dockerfile not present inside built runtime container")
    text = dockerfile.read_text(encoding="utf-8")
    assert "useradd" in text and "appuser" in text
    assert re.search(r"^\s*USER\s+appuser\b", text, re.MULTILINE)
    assert "/srv/state" in text and "chown" in text
    assert "rm -rf /var/lib/apt/lists/*" in text
    assert 'CMD ["uvicorn"' in text
    assert "client" in text


def test_dockerignore_excludes_secrets_and_includes_client_src():
    ignore_file = ROOT / ".dockerignore"
    if not ignore_file.exists():
        pytest.skip(".dockerignore not present inside built runtime container")
    lines = [line.strip() for line in ignore_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert ".env" in lines
    assert ".env.*" in lines
    assert ".git" in lines
    assert "data" in lines
    assert "client" not in lines
    assert "client/.venv" in lines
    # Must never blanket-ignore PDFs because documents/*.pdf are built into the image index.
    assert "*.pdf" not in lines


def test_compose_has_optional_dotenv_and_state_volume():
    compose_file = ROOT / "docker-compose.yml"
    if not compose_file.exists():
        pytest.skip("docker-compose.yml not present inside built runtime container")
    data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    svc = data["services"]["planner"]
    assert svc["env_file"] == [{"path": ".env", "required": False}]
    assert svc["environment"]["LEDGER_PATH"] == "/srv/state/ledger.db"
    assert svc["environment"]["IDEMPOTENCY_DB_PATH"] == "/srv/state/idempotency.db"
    assert any(str(v).endswith(":/srv/state") for v in svc["volumes"])
    assert "planner-state" in data["volumes"]


def test_docker_smoke_cli_args():
    args = docker_smoke.parse_args(["--skip-build", "--port", "18001"])
    assert args.skip_build is True and args.port == 18001
