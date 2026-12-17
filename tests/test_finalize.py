from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("finalize", ROOT / "scripts" / "finalize.py")
finalize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finalize)

README = "# Title\n\n## Measured Results\n\nold numbers\n\n---\n\n## Next\n"
CHOSEN = {"decompose": "m-a", "draft": "m-b", "verify": "m-b"}


def summary(quality: float, cost: float) -> dict:
    return {
        "summary": {
            "n": 5,
            "failed": 0,
            "quality": quality,
            "accuracy": 0.7,
            "hallucination_rate": 0.01,
            "citation_recall": 0.6,
            "citation_precision": 1.0,
            "cost_per_answer_usd": cost,
            "p50_latency_ms": 12000,
            "p95_latency_ms": 20000,
        }
    }


def make_base(tmp_path: Path, skip: tuple[str, ...] = ()) -> Path:
    base = tmp_path / "repo"
    (base / "reports").mkdir(parents=True)
    (base / "docs").mkdir()
    (base / "config").mkdir()
    shutil.copy(ROOT / "docs" / "writeup.template.html", base / "docs" / "writeup.template.html")
    (base / "README.md").write_text(README, encoding="utf-8")
    reports = base / "reports"
    files = {
        "optimize.json": json.dumps(
            {"metadata": {"min_quality": 0.8, "spent_usd": 1.5, "cache_hits": 3}, "chosen": CHOSEN, "trials": []}
        ),
        "eval_before.json": json.dumps(summary(0.5, 0.001)),
        "eval_dev.json": json.dumps(summary(0.85, 0.003)),
        "eval_heldout.json": json.dumps(summary(0.83, 0.0025)),
        "eval_heldout2.json": json.dumps(summary(0.82, 0.0026)),
        "load_test.txt": (
            "[REAL-PROVIDER LOAD TEST]\nrequests: 25 in parallel, wall time 90.5s\nstatus: {'200': 25}\n"
            "latency p50 40000 ms, p95 80000 ms\ncost reported by responses $0.07; ledger delta $0.070000; "
            "total ledger $1.0 / $5.00; match=True\n"
        ),
        "hang_test.txt": (
            "wall time: 30.0s (request deadline 180s)\nstatus: 200\n"
            'models per step: {"decompose": "m-a", "draft": "m-b", "verify": "m-b"}\nHANG TEST: PASS\n'
        ),
    }
    for name, content in files.items():
        if name not in skip:
            (reports / name).write_text(content, encoding="utf-8")
    if "optimize.csv" not in skip:
        with (reports / "optimize.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["combo", "model_decompose", "model_draft", "model_verify", "phase", "n_scenarios", "quality",
                 "accuracy", "hallucination_rate", "citation_recall", "cost_per_answer_usd", "passed"]
            )
            writer.writerow(["c1", "m-a", "m-b", "m-b", "full", 5, 0.85, 0.7, 0.01, 0.6, 0.003, True])
            writer.writerow(["c2", "m-c", "m-b", "m-b", "screen", 3, 0.7, 0.6, 0.02, 0.5, 0.002, False])
    (base / "config" / "selected.yaml").write_text(
        yaml.safe_dump(
            {
                "steps": CHOSEN,
                "fallbacks": {"decompose": ["m-c"], "draft": ["m-c"], "verify": ["m-c"]},
                "optimized": {
                    "date": "2026-12-17",
                    "quality": 0.85,
                    "hallucination_rate": 0.01,
                    "cost_per_answer_usd": 0.003,
                    "meets_quality_bar": True,
                },
            }
        ),
        encoding="utf-8",
    )
    return base


def test_placeholders_are_filled(tmp_path: Path) -> None:
    base = make_base(tmp_path)
    assert finalize.run(base, pdf=False) == 0
    page = (base / "docs" / "writeup.html").read_text(encoding="utf-8")
    assert "{{" not in page and "n/a (run" not in page
    assert "<b>25 of 25</b>" in page and "SELECTED" in page and "0.850" in page
    readme = (base / "README.md").read_text(encoding="utf-8")
    assert finalize.README_START in readme and "25 of 25" in readme and "old numbers" not in readme
    assert (base / "reports" / "final_scorecard.md").exists()


def test_missing_report_gives_na_and_nonzero_exit(tmp_path: Path) -> None:
    base = make_base(tmp_path, skip=("load_test.txt", "optimize.csv"))
    assert finalize.run(base, pdf=False) == 1
    page = (base / "docs" / "writeup.html").read_text(encoding="utf-8")
    assert finalize.NA in page
    assert "<b>25 of 25</b>" not in page


def test_check_detects_mismatch(tmp_path: Path) -> None:
    base = make_base(tmp_path)
    assert finalize.run(base, pdf=False) == 0
    assert finalize.run(base, check_only=True) == 0
    readme = base / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("0.850", "0.999"), encoding="utf-8")
    assert finalize.run(base, check_only=True) == 1
    assert finalize.run(base, pdf=False) == 0
    page = base / "docs" / "writeup.html"
    page.write_text(page.read_text(encoding="utf-8").replace("0.850", "0.999"), encoding="utf-8")
    assert finalize.run(base, check_only=True) == 1


def test_check_fails_when_report_changes(tmp_path: Path) -> None:
    base = make_base(tmp_path)
    assert finalize.run(base, pdf=False) == 0
    (base / "reports" / "eval_dev.json").write_text(json.dumps(summary(0.9, 0.003)), encoding="utf-8")
    assert finalize.run(base, check_only=True) == 1
