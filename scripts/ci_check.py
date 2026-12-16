"""Provider-independent CI validation: YAML/JSON/JSONL schemas, 16-doc citations, and safe secret scan."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_models, load_selected
from app.evaluation.scenarios import load_scenarios
from app.retrieval.registry import load_registry, validate_registry_links

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("groq_api_key", re.compile(r"gsk_[0-9A-Za-z]{20,}")),
    ("openrouter_api_key", re.compile(r"sk-or-v1-[0-9a-f]{32,}")),
    ("anthropic_api_key", re.compile(r"sk-ant-[0-9A-Za-z_-]{20,}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
FORBIDDEN_TRACKED = (".env", "data/ledger.db", "data/idempotency.db", "data/eval_cache.db")


def validate_configs_and_datasets(root: Path = ROOT) -> dict[str, Any]:
    for yaml_path in sorted((root / "config").glob("*.yaml")):
        yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    models = load_models(root / "config" / "models.yaml")
    selected = load_selected(root / "config" / "selected.yaml", models)
    registry = load_registry(root / "config" / "documents.yaml", root / "documents")
    if len(registry) != 16:
        raise ValueError(f"expected 16 registry documents, found {len(registry)}")
    link_errors = validate_registry_links(registry)
    if link_errors:
        raise ValueError("invalid document registry links: " + "; ".join(link_errors))

    for file_name in registry:
        if not (root / "documents" / file_name).exists():
            raise FileNotFoundError(f"missing source document: {file_name}")

    dev = load_scenarios(root / "eval" / "scenarios.jsonl")
    reworded = load_scenarios(root / "eval" / "scenarios_reworded.jsonl")
    held = load_scenarios(root / "eval" / "heldout.jsonl")
    json.loads((root / "eval" / "search_queries.json").read_text(encoding="utf-8"))

    if len(dev) < 20:
        raise ValueError(f"expected >= 20 dev scenarios, found {len(dev)}")
    if len(reworded) != len(dev):
        raise ValueError(f"reworded count ({len(reworded)}) != dev count ({len(dev)})")

    cats = {c: sum(1 for s in dev if s.category == c) for c in ("plan", "not_allowed", "unsettled", "amended")}
    if cats["not_allowed"] < 3 or cats["unsettled"] < 3 or cats["amended"] < 2:
        raise ValueError(f"dev category minimums unmet: {cats}")

    dev_ids = {s.id for s in dev}
    held_ids = {s.id for s in held}
    if dev_ids & held_ids:
        raise ValueError(f"overlapping dev/heldout scenario IDs: {sorted(dev_ids & held_ids)}")

    for ds_name, items in (("scenarios.jsonl", dev), ("scenarios_reworded.jsonl", reworded), ("heldout.jsonl", held)):
        for s in items:
            for doc in s.must_not_cite_as_current:
                if doc not in registry:
                    raise ValueError(f"{ds_name}:{s.id} unknown must_not_cite doc '{doc}'")
            for cite in s.expected_citations:
                if cite.document not in registry:
                    raise ValueError(f"{ds_name}:{s.id} unknown citation doc '{cite.document}'")

    return {
        "models": len(models.models),
        "selected": selected.steps,
        "documents": len(registry),
        "dev_scenarios": len(dev),
        "heldout_scenarios": len(held),
        "dev_categories": cats,
    }


def _candidate_files(root: Path) -> list[Path]:
    if (root / ".git").exists():
        res = subprocess.run(["git", "ls-files"], cwd=str(root), capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return [root / line.strip() for line in res.stdout.splitlines() if line.strip()]
    skip = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "reports"}
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in skip for part in path.parts):
            continue
        if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
            continue
        files.append(path)
    return files


def scan_tracked_secrets(root: Path = ROOT) -> list[dict[str, Any]]:
    """Return secret findings without ever exposing matched token values."""
    findings: list[dict[str, Any]] = []
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "ls-files", *FORBIDDEN_TRACKED],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        for tracked in res.stdout.splitlines():
            if tracked.strip():
                findings.append({"file": tracked.strip(), "line": 0, "rule": "forbidden_tracked_file"})

    for path in _candidate_files(root):
        if not path.exists() or path.suffix.lower() in {".pdf", ".docx", ".png", ".jpg", ".npy", ".db"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append({"file": rel, "line": lineno, "rule": rule})
    return findings


def main() -> int:
    summary = validate_configs_and_datasets(ROOT)
    findings = scan_tracked_secrets(ROOT)
    if findings:
        print(json.dumps({"ok": False, "secret_findings": findings}, indent=2))
        return 1
    print(json.dumps({"ok": True, **summary, "secret_findings": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
