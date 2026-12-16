from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.bootstrap import build_offline_stack
from app.config import ModelsFile, get_settings, models_config_hash
from app.evaluation.caching import CachingGateway, cache_key
from app.evaluation.cli import load_frozen_selected, parse_args, run as eval_cli_run
from app.evaluation.judge import METRIC_VERSION
from app.evaluation.scenarios import load_scenarios
from app.ingest.build import PARSER_VERSION, compute_index_hash
from app.llm.types import Message
from app.pipeline.steps import prompt_version_hash
from app.retrieval.index import Retriever
from app.retrieval.registry import load_registry
from tests.fake_llm import FakeLLM
from tests.test_service import MODELS


def test_dev_and_heldout_scenario_invariants():
    dev = load_scenarios(Path("eval/scenarios.jsonl"))
    held = load_scenarios(Path("eval/heldout.jsonl"))
    registry = load_registry(Path("config/documents.yaml"), Path("documents"))
    retriever = Retriever.load(Path("data/index.json"))

    assert len(registry) == 16
    assert len(dev) >= 20
    dev_ids = [s.id for s in dev]
    assert len(dev_ids) == len(set(dev_ids))

    dev_cats = {c: sum(1 for s in dev if s.category == c) for c in ("plan", "not_allowed", "unsettled", "amended")}
    assert dev_cats["not_allowed"] >= 3
    assert dev_cats["unsettled"] >= 3
    assert dev_cats["amended"] >= 2

    held_ids = [s.id for s in held]
    assert len(held_ids) == len(set(held_ids))
    assert not (set(dev_ids) & set(held_ids))
    assert not ({s.scenario.strip().lower() for s in dev} & {s.scenario.strip().lower() for s in held})

    for dataset_name, items in (("scenarios.jsonl", dev), ("heldout.jsonl", held)):
        for s in items:
            assert s.scenario.strip(), f"{dataset_name}:{s.id} empty scenario"
            assert s.key_points, f"{dataset_name}:{s.id} missing key_points"
            for doc_name in s.must_not_cite_as_current:
                assert doc_name in registry, f"{dataset_name}:{s.id} unknown doc {doc_name}"
            for cite in s.expected_citations:
                assert cite.document in registry, f"{dataset_name}:{s.id} unknown doc {cite.document}"
                assert 1 <= cite.page <= retriever.page_count(cite.document), (
                    f"{dataset_name}:{s.id} page {cite.page} out of range for {cite.document}"
                )
                assert retriever.quote_on_page(cite.document, cite.page, cite.quote), (
                    f"{dataset_name}:{s.id} quote mismatch on {cite.document} p.{cite.page}: {cite.quote}"
                )


def test_index_hash_determinism_and_cache_invalidation(tmp_path, monkeypatch, shared_index):
    retriever = Retriever.load(shared_index)
    assert retriever.parser_version == PARSER_VERSION
    assert len(retriever.index_hash) == 16

    h1 = compute_index_hash({"a.pdf": "abc"}, [{"id": "1-p1-c1", "document": "a.pdf", "page": 1, "text": "hello"}])
    h2 = compute_index_hash({"a.pdf": "abc"}, [{"id": "1-p1-c1", "document": "a.pdf", "page": 1, "text": "hello"}])
    h3 = compute_index_hash({"a.pdf": "abd"}, [{"id": "1-p1-c1", "document": "a.pdf", "page": 1, "text": "hello"}])
    assert h1 == h2 and h1 != h3

    k_base = cache_key("m", [Message("user", "hi")], 10, index_hash="idx1", metric_version="v1")
    k_idx = cache_key("m", [Message("user", "hi")], 10, index_hash="idx2", metric_version="v1")
    k_met = cache_key("m", [Message("user", "hi")], 10, index_hash="idx1", metric_version="v2")
    assert len({k_base, k_idx, k_met}) == 3

    models = ModelsFile.model_validate(MODELS)
    sel_path = tmp_path / "selected.yaml"
    sel_path.write_text(
        yaml.safe_dump(
            {
                "steps": {"decompose": "cheap", "draft": "strong", "verify": "cheap"},
                "optimized": {
                    "models_hash": models_config_hash(models),
                    "prompt_hash": prompt_version_hash(),
                    "index_hash": "oldindex00000000",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="stale index_hash"):
        load_frozen_selected(sel_path, models, index_hash=retriever.index_hash)


async def test_no_cache_eval_run_reports_zero_hits_and_records_index_hash(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "k")
    monkeypatch.setenv("INDEX_PATH", str(shared_index))
    monkeypatch.setenv("LEDGER_PATH", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(tmp_path / "idempotency.db"))

    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(MODELS), encoding="utf-8")
    models = ModelsFile.model_validate(MODELS)

    retriever = Retriever.load(shared_index)
    sel_path = tmp_path / "selected.yaml"
    sel_path.write_text(
        yaml.safe_dump(
            {
                "steps": {"decompose": "cheap", "draft": "strong", "verify": "cheap"},
                "optimized": {
                    "models_hash": models_config_hash(models),
                    "prompt_hash": prompt_version_hash(),
                    "index_hash": retriever.index_hash,
                },
            }
        ),
        encoding="utf-8",
    )

    out_prefix = tmp_path / "reports" / "nocache_eval"
    get_settings.cache_clear()
    try:
        args = parse_args(
            [
                "--eval", "eval/scenarios.jsonl",
                "--models", str(models_path),
                "--selected", str(sel_path),
                "--only", "s01", "s03",
                "--frozen-selection",
                "--no-cache",
                "--out", str(out_prefix),
            ]
        )
        rc = await eval_cli_run(args, transport=FakeLLM().transport())
        assert rc == 0
    finally:
        get_settings.cache_clear()

    data = json.loads(out_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    meta = data["metadata"]
    assert meta["cache_enabled"] is False
    assert meta["cache_hits"] == 0
    assert meta["index_hash"] == retriever.index_hash
    assert meta["metric_version"] == METRIC_VERSION


def test_baseline_archive_and_audit_report_exist():
    if not Path("Dockerfile").exists() and not Path("reports/hardening_baseline.md").exists():
        pytest.skip("host baseline reports directory excluded from standalone container image")
    assert Path("reports/hardening_baseline.md").exists()
    archive = Path("reports/baseline_2026-12-16")
    assert archive.is_dir()
    assert (archive / "selected.yaml").exists()
    assert (archive / "eval.md").exists()
    assert (archive / "eval_dev.md").exists()
