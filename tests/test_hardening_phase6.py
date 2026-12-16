from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.config import ROOT
from scripts import ci_check


def test_ci_config_dataset_validation_and_secret_scan(tmp_path):
    if not (ROOT / "Dockerfile").exists():
        pytest.skip("host CI/manifest files excluded from standalone container image")

    summary = ci_check.validate_configs_and_datasets(ROOT)
    assert summary["documents"] == 16
    assert summary["dev_scenarios"] >= 20
    assert ci_check.scan_tracked_secrets(ROOT) == []

    # Secret scanner must flag pattern matches without leaking the matched token in output.
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    secret_val = "AIzaSy" + "A" * 33
    (fake_repo / "bad.py").write_text(f'API = "{secret_val}"\n', encoding="utf-8")
    hits = ci_check.scan_tracked_secrets(fake_repo)
    assert len(hits) == 1
    assert hits[0]["file"] == "bad.py"
    assert hits[0]["rule"] == "google_api_key"
    assert secret_val not in json.dumps(hits)


def test_github_ci_workflow_covers_matrix_ci_check_and_docker():
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    if not ci_path.exists():
        pytest.skip(".github/workflows/ci.yml not present inside built runtime container")
    wf = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    test_job = wf["jobs"]["test"]
    assert set(test_job["strategy"]["matrix"]["python-version"]) >= {"3.11", "3.12"}
    steps_run = "\n".join(str(s.get("run", "")) for s in test_job["steps"])
    assert "scripts/ci_check.py" in steps_run
    assert '-m "not live"' in steps_run
    assert "client/tests" in steps_run

    docker_job = wf["jobs"]["docker"]
    docker_run = "\n".join(str(s.get("run", "")) for s in docker_job["steps"])
    assert "docker compose config --quiet" in docker_run
    assert "docker build" in docker_run
    assert "/healthz" in docker_run


def test_architecture_doc_matches_implementation():
    arch = ROOT / "docs" / "ARCHITECTURE.md"
    if not (ROOT / "Dockerfile").exists():
        pytest.skip("docs/ excluded from standalone container image")

    arch_text = arch.read_text(encoding="utf-8")
    assert "BudgetLedger" in arch_text and "SQLite WAL" in arch_text
    assert "quota_group" in arch_text and "Xenova/ms-marco-MiniLM-L-6-v2" in arch_text
    assert "0.50 * key_points" in arch_text
