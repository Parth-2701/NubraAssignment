from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.config import load_models
from app.evaluation.cli import load_frozen_selected
from app.evaluation.judge import METRIC_VERSION
from app.retrieval.index import Retriever


def test_frozen_selected_and_no_cache_eval_reproducibility(shared_index):
    if not Path("Dockerfile").exists() and not Path("reports/eval.json").exists():
        pytest.skip("host evaluation reports excluded from standalone container image")

    models = load_models(Path("config/models.yaml"))
    retriever = Retriever.load(shared_index)
    assert retriever.index_hash
    assert retriever.parser_version == "v2"

    sel_path = Path("config/selected.yaml")
    sel_raw = yaml.safe_load(sel_path.read_text(encoding="utf-8"))
    opt_meta = sel_raw["optimized"]
    assert opt_meta["index_hash"] == retriever.index_hash
    assert opt_meta["metric_version"] == METRIC_VERSION
    assert opt_meta["pass"] is True

    selected = load_frozen_selected(sel_path, models, index_hash=retriever.index_hash)
    assert selected.steps["draft"] == "gemini-flash-lite"

    dev_data = json.loads(Path("reports/eval_dev.json").read_text(encoding="utf-8"))
    held_data = json.loads(Path("reports/eval.json").read_text(encoding="utf-8"))
    for data, bar in ((dev_data, 0.82), (held_data, 0.80)):
        meta = data["metadata"]
        summary = data["summary"]
        assert meta["cache_enabled"] is False
        assert meta["cache_hits"] == 0
        assert meta["frozen_selection"] is True
        assert meta["metric_version"] == METRIC_VERSION
        assert meta["scorer"] == "llm_judge"
        assert meta["index_hash"] == retriever.index_hash
        assert summary["failed"] == 0
        assert summary["quality"] >= bar
        assert summary["citation_precision"] == pytest.approx(1.0)

    # Baseline archive snapshot stays intact alongside fresh hardened reports.
    assert Path("reports/baseline_2026-12-16/eval.json").exists()
    assert Path("reports/baseline_2026-12-16/eval_dev.json").exists()
    assert Path("reports/baseline_2026-12-16/selected.yaml").exists()
