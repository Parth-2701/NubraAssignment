from __future__ import annotations

import csv
import json

from app.bootstrap import build_offline_stack
from app.evaluation.scenarios import load_scenarios
from app.optimize.search import ModelSearch, write_csv
from tests.fake_llm import FakeLLM
from tests.test_service import make_settings


def model(id_, name, api, price_in, price_out):
    base = "https://fake-anthropic.test" if api == "anthropic" else "https://fake-openai.test/v1"
    return {"id": id_, "api": api, "base_url": base, "api_key_env": "FAKE_KEY", "model": name,
            "price_per_million_tokens": {"input": price_in, "output": price_out},
            "limits": {"requests_per_minute": 5000, "tokens_per_minute": 50_000_000}}


MODELS = {"judge": "big", "models": [
    model("tiny", "bad-tiny", "openai", 0.05, 0.1),
    model("mid", "mid-model", "openai", 0.3, 0.6),
    model("big", "big-model", "anthropic", 3.0, 15.0),
]}
SCENARIOS = [
    {"id": f"t{i}", "scenario": text, "category": cat, "key_points": ["a", "b"],
     "expected_open_questions": ["fees"] if cat == "unsettled" else []}
    for i, (text, cat) in enumerate([
        ("A stockbroker wants to let retail clients run their own Python strategies through its API.", "plan"),
        ("A research analyst wants to sell a black box strategy that places orders automatically.", "plan"),
        ("A fintech app with no registration wants to place orders with one shared API key.", "not_allowed"),
        ("A broker wants to know if static IP rules apply to clients who place few orders per second.", "unsettled"),
    ])
]


def write_inputs(tmp_path):
    eval_path = tmp_path / "scenarios.jsonl"
    eval_path.write_text("\n".join(json.dumps(s) for s in SCENARIOS), encoding="utf-8")
    return eval_path


async def run_search(tmp_path, monkeypatch, shared_index, budget_usd, fake=None):
    monkeypatch.setenv("FAKE_KEY", "k")
    settings = make_settings(tmp_path, index_path=shared_index, models=MODELS)
    fake = fake or FakeLLM()
    stack = build_offline_stack(settings, transport=fake.transport())
    search = ModelSearch(
        stack.planner, stack.judge, stack.models, stack.available, load_scenarios(write_inputs(tmp_path)),
        min_quality=0.8, budget_usd=budget_usd, per_answer_cap_usd=0.5, screen_size=3, log=lambda *_: None,
    )
    try:
        chosen, trials = await search.run()
    finally:
        await stack.gateway.aclose()
    return search, chosen, trials, stack


async def test_search_picks_cheapest_passing_combo(tmp_path, monkeypatch, shared_index):
    search, chosen, trials, stack = await run_search(tmp_path, monkeypatch, shared_index, budget_usd=5.0)
    assert chosen == {"decompose": "tiny", "draft": "mid", "verify": "tiny"}
    assert any(t.assignment["draft"] == "tiny" and not t.passed for t in trials)
    assert len(trials) < 3 ** 3
    assert search.state.ledger.spent_usd <= 5.0
    assert stack.gateway.hits > 0
    report = tmp_path / "optimize.csv"
    write_csv(report, trials, search.state.ledger)
    rows = list(csv.DictReader(report.open(encoding="utf-8")))
    assert {"quality", "hallucination_rate", "cost_per_answer_usd", "p50_latency_ms", "p95_latency_ms"} <= set(rows[0])
    fallbacks = search.fallbacks(chosen)
    assert fallbacks["draft"][0] in {"big"} and "mid" not in fallbacks["draft"]


async def test_search_respects_budget(tmp_path, monkeypatch, shared_index):
    search, chosen, trials, _ = await run_search(tmp_path, monkeypatch, shared_index, budget_usd=0.0005)
    assert search.state.ledger.spent_usd <= 0.0005
    assert chosen is None
    assert all(t.summary is None for t in trials)
    assert any(t.note.startswith(("skipped", "stopped")) for t in trials)


async def test_search_moves_anchor_when_strongest_model_is_down(tmp_path, monkeypatch, shared_index):
    fake = FakeLLM(fail_models={"big-model"}, fail_status=401)
    search, chosen, trials, _ = await run_search(tmp_path, monkeypatch, shared_index, budget_usd=5.0, fake=fake)
    assert trials[0].assignment["draft"] == "big" and "top error" in trials[0].note
    assert chosen is not None and "big" not in chosen.values()
    assert chosen["draft"] == "mid"
