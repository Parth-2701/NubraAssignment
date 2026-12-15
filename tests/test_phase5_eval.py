from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from app.config import ModelsFile, SelectedFile, models_config_hash
from app.evaluation.caching import CachingGateway, cache_key
from app.evaluation.cli import load_frozen_selected, parse_args, run as eval_cli_run
from app.evaluation.judge import METRIC_VERSION, Judge, JudgeVerdict, judge_messages, judge_prompt_version
from app.evaluation.runner import PASS_GATE_QUALITY, run_eval, score
from app.evaluation.scenarios import load_scenarios
from app.llm.budget import BudgetLedger, RequestBudget
from app.llm.types import LLMResult, Message
from app.pipeline.steps import prompt_version_hash
from app.retrieval.index import Retriever
from app.schemas import Citation, PlanResponse, PlanStep, Usage
from tests.fake_llm import FakeLLM
from tests.test_service import MODELS, make_settings


class CountingStubGateway:
    def __init__(self, models: ModelsFile | None = None, text: str = '{"ok": true}'):
        self.models = models
        self.text = text
        self.calls = 0

    async def complete(self, **kwargs):
        self.calls += 1
        chain = kwargs["chain"]
        return LLMResult(
            text=self.text,
            model_id=chain[0],
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.002,
            latency_ms=15,
        )

    def is_available(self, model) -> bool:
        return True

    def stats(self):
        return {}

    async def aclose(self) -> None:
        return None


def test_heldout_dataset_is_balanced_disjoint_and_quote_verified():
    dev = load_scenarios(Path("eval/scenarios.jsonl"))
    held = load_scenarios(Path("eval/heldout.jsonl"))

    assert len(held) >= 8
    by_cat = {cat: [s for s in held if s.category == cat] for cat in ("plan", "not_allowed", "unsettled", "amended")}
    for cat, items in by_cat.items():
        assert len(items) == 2, f"expected 2 held-out scenarios in category {cat}, got {len(items)}"

    assert not ({s.id for s in dev} & {s.id for s in held})
    assert not ({s.scenario.strip().lower() for s in dev} & {s.scenario.strip().lower() for s in held})

    retriever = Retriever.load(Path("data/index.json"))
    for s in held:
        assert s.key_points, f"{s.id} must define key_points"
        for cite in s.expected_citations:
            assert retriever.quote_on_page(cite.document, cite.page, cite.quote), (
                f"held-out citation mismatch for {s.id}: {cite.document} p.{cite.page} -> {cite.quote}"
            )


def test_empty_response_cannot_game_quality_or_citations():
    retriever = Retriever.load(Path("data/index.json"))
    held = load_scenarios(Path("eval/heldout.jsonl"))
    plan_scenario = next(s for s in held if s.category == "plan")
    empty_resp = PlanResponse(
        plan=[],
        not_allowed=[],
        open_questions=[],
        usage=Usage(cost_usd=0.0, input_tokens=0, output_tokens=0, latency_ms=1, models=[]),
    )
    verdict = JudgeVerdict(
        key_points=[False] * len(plan_scenario.key_points),
        not_allowed=[],
        open_questions=[],
        claims={},
    )
    res = score(plan_scenario, empty_resp, verdict, retriever)
    assert res.quality == 0.0
    assert res.key_point_coverage == 0.0
    assert res.expectation_score == 0.0
    assert res.citation_recall == 0.0
    assert res.citation_precision == 0.0
    assert res.claims == 0


def test_judge_is_blinded_and_metric_version_is_frozen():
    assert METRIC_VERSION == "v1"
    assert len(judge_prompt_version()) == 16

    retriever = Retriever.load(Path("data/index.json"))
    held = load_scenarios(Path("eval/heldout.jsonl"))
    s = held[0]
    cite = s.expected_citations[0]
    resp = PlanResponse(
        plan=[
            PlanStep(
                step="Register research analyst AI tool disclosure",
                why="Comply with RA master circular.",
                citations=[Citation(document=cite.document, page=cite.page, quote=cite.quote)],
            )
        ],
        not_allowed=[],
        open_questions=[],
        usage=Usage(cost_usd=0.0, input_tokens=0, output_tokens=0, latency_ms=1, models=[]),
    )
    msgs = judge_messages(s, resp, retriever)
    joined = "\n".join(m.content.lower() for m in msgs)
    for forbidden in ("groq-gpt", "gemini-31", "openrouter", "model_id", "assigned_model"):
        assert forbidden not in joined


async def test_deterministic_fallback_scorer_labeled_and_advisory_only(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "k")
    settings = make_settings(tmp_path, index_path=shared_index)
    fake = FakeLLM()
    from app.bootstrap import build_offline_stack

    stack = build_offline_stack(settings, transport=fake.transport())
    stack.judge.use_llm = False
    scenarios = load_scenarios(Path("eval/heldout.jsonl"))[:2]
    selected = SelectedFile(steps={"decompose": "cheap", "draft": "cheap", "verify": "cheap"})
    ledger = BudgetLedger(settings.total_budget_usd, settings.ledger_path, stage="evaluate", stage_budget_usd=1.0)
    try:
        summary = await run_eval(
            stack.planner,
            stack.judge,
            scenarios,
            selected,
            ledger,
            cap_usd=0.25,
            concurrency=2,
        )
    finally:
        await stack.gateway.aclose()
        ledger.close()

    assert summary.scorer == "deterministic_fallback"
    assert summary.judge_cost_usd == 0.0
    assert summary.gate_passed is False
    assert any("advisory only" in reason for reason in summary.gate_reasons)
    assert all(r.scorer == "deterministic_fallback" for r in summary.results if r.ok)


async def test_persistent_cache_hits_across_instances_and_respects_no_cache(tmp_path):
    db_path = tmp_path / "eval_cache.db"
    models = ModelsFile.model_validate(MODELS)
    stub1 = CountingStubGateway(models=models)
    gw1 = CachingGateway(stub1, enabled=True, db_path=db_path, prompt_version="hash-a")
    req = dict(
        step="draft",
        chain=["cheap"],
        messages=[Message("user", "test query")],
        budget=None,
        max_output_tokens=100,
        json_mode=True,
        temperature=0.0,
    )
    r1 = await gw1.complete(**req)
    await gw1.aclose()
    assert stub1.calls == 1
    assert gw1.hits == 0

    stub2 = CountingStubGateway(models=models)
    gw2 = CachingGateway(stub2, enabled=True, db_path=db_path, prompt_version="hash-a")
    r2 = await gw2.complete(**req)
    assert r2.text == r1.text
    assert stub2.calls == 0
    assert gw2.hits == 1

    # Prompt version or json_mode/temperature change misses persistent cache
    r3 = await gw2.complete(**{**req, "temperature": 0.2})
    assert r3.text == r1.text
    assert stub2.calls == 1
    await gw2.aclose()

    # --no-cache bypasses persistent DB completely
    stub3 = CountingStubGateway(models=models)
    gw3 = CachingGateway(stub3, enabled=False, db_path=db_path, prompt_version="hash-a")
    await gw3.complete(**req)
    await gw3.aclose()
    assert stub3.calls == 1
    assert gw3.hits == 0

    k1 = cache_key("cheap", [Message("user", "hi")], 10, json_mode=True, temperature=0.0, prompt_version="p1", model_hash="m1")
    k2 = cache_key("cheap", [Message("user", "hi")], 10, json_mode=False, temperature=0.0, prompt_version="p1", model_hash="m1")
    k3 = cache_key("cheap", [Message("user", "hi")], 10, json_mode=True, temperature=0.0, prompt_version="p2", model_hash="m1")
    assert len({k1, k2, k3}) == 3


def test_frozen_selection_rejects_missing_or_stale_hashes(tmp_path):
    models = ModelsFile.model_validate(MODELS)
    sel_path = tmp_path / "selected.yaml"

    with pytest.raises(SystemExit, match="does not exist"):
        load_frozen_selected(sel_path, models)

    valid_payload = {
        "steps": {"decompose": "cheap", "draft": "cheap", "verify": "strong"},
        "fallbacks": {},
        "optimized": {
            "models_hash": models_config_hash(models),
            "prompt_hash": prompt_version_hash(),
        },
    }
    sel_path.write_text(yaml.safe_dump(valid_payload), encoding="utf-8")
    loaded = load_frozen_selected(sel_path, models)
    assert loaded.steps["verify"] == "strong"

    stale_models = dict(valid_payload)
    stale_models["optimized"] = {"models_hash": "deadbeef00000000", "prompt_hash": prompt_version_hash()}
    sel_path.write_text(yaml.safe_dump(stale_models), encoding="utf-8")
    with pytest.raises(SystemExit, match="stale models_hash"):
        load_frozen_selected(sel_path, models)

    stale_prompt = dict(valid_payload)
    stale_prompt["optimized"] = {"models_hash": models_config_hash(models), "prompt_hash": "deadbeef11111111"}
    sel_path.write_text(yaml.safe_dump(stale_prompt), encoding="utf-8")
    with pytest.raises(SystemExit, match="stale prompt_hash"):
        load_frozen_selected(sel_path, models)


async def test_evaluate_cli_writes_rich_json_and_markdown_reports(tmp_path, monkeypatch, shared_index):
    monkeypatch.setenv("FAKE_KEY", "k")
    monkeypatch.setenv("INDEX_PATH", str(shared_index))
    monkeypatch.setenv("LEDGER_PATH", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("IDEMPOTENCY_DB_PATH", str(tmp_path / "idempotency.db"))

    models_path = tmp_path / "models.yaml"
    models_path.write_text(yaml.safe_dump(MODELS), encoding="utf-8")
    models = ModelsFile.model_validate(MODELS)

    sel_path = tmp_path / "selected.yaml"
    sel_path.write_text(
        yaml.safe_dump(
            {
                "steps": {"decompose": "cheap", "draft": "strong", "verify": "cheap"},
                "fallbacks": {"draft": ["cheap"]},
                "optimized": {
                    "models_hash": models_config_hash(models),
                    "prompt_hash": prompt_version_hash(),
                },
            }
        ),
        encoding="utf-8",
    )

    out_prefix = tmp_path / "reports" / "heldout_eval"
    args = parse_args(
        [
            "--eval", "eval/heldout.jsonl",
            "--models", str(models_path),
            "--selected", str(sel_path),
            "--only", "h01", "h03", "h05", "h07",
            "--frozen-selection",
            "--out", str(out_prefix),
        ]
    )
    fake = FakeLLM()
    rc = await eval_cli_run(args, transport=fake.transport())
    assert rc == 0

    data = json.loads(out_prefix.with_suffix(".json").read_text(encoding="utf-8"))
    md = out_prefix.with_suffix(".md").read_text(encoding="utf-8")

    meta = data["metadata"]
    assert meta["metric_version"] == METRIC_VERSION
    assert meta["scorer"] == "llm_judge"
    assert meta["frozen_selection"] is True
    assert meta["models_hash"] == models_config_hash(models)
    assert meta["prompt_hash"] == prompt_version_hash()
    assert len(meta["dataset_hash"]) == 16

    summary = data["summary"]
    assert summary["n"] == 4
    assert summary["failed"] == 0
    assert summary["quality"] >= PASS_GATE_QUALITY
    assert summary["gate_passed"] is True
    assert set(summary["by_category"].keys()) == {"plan", "not_allowed", "unsettled", "amended"}

    assert "## Breakdown by category" in md
    assert "## Breakdown by scenario" in md
    assert "citation precision" in md
