from __future__ import annotations

import argparse
import ast
import csv
import html
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
NA = "n/a (run scripts/run_proofs.sh)"
README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"
DEFAULT_FONT_PT = 8.4
MIN_FONT_PT = 7.2
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)
EVAL_RUNS = (
    ("BEFORE", "Baseline before optimisation", "eval_before.json", True),
    ("DEV", "Dev, frozen selection, no cache", "eval_dev.json", True),
    ("HELD", "Held-out, frozen selection, no cache", "eval_heldout.json", True),
    ("HELD2", "Held-out 2, frozen selection, no cache", "eval_heldout2.json", False),
)


class Reports:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.reports = base / "reports"
        self.missing: list[str] = []

    def note_missing(self, name: str) -> None:
        if name not in self.missing:
            self.missing.append(name)

    def json(self, name: str, required: bool = True) -> dict[str, Any] | None:
        path = self.reports / name
        if not path.exists():
            if required:
                self.note_missing(f"reports/{name}")
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def text(self, name: str, required: bool = True) -> str | None:
        path = self.reports / name
        if not path.exists():
            if required:
                self.note_missing(f"reports/{name}")
            return None
        return path.read_text(encoding="utf-8")

    def csv(self, name: str) -> list[dict[str, str]] | None:
        path = self.reports / name
        if not path.exists():
            self.note_missing(f"reports/{name}")
            return None
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def selected(self) -> dict[str, Any] | None:
        path = self.base / "config" / "selected.yaml"
        if not path.exists():
            self.note_missing("config/selected.yaml")
            return None
        return yaml.safe_load(path.read_text(encoding="utf-8"))


def num(value: Any, spec: str, scale: float = 1.0, prefix: str = "", suffix: str = "") -> str:
    if value is None or value == "":
        return NA
    return f"{prefix}{float(value) * scale:{spec}}{suffix}"


def count(value: Any) -> str:
    return NA if value is None else str(int(value))


def secs(ms: Any) -> str:
    return num(ms, ".1f", 0.001, suffix="s")


def parse_load(text: str | None) -> dict[str, Any] | None:
    if text is None:
        return None
    wall = re.search(r"requests: (\d+) in parallel, wall time ([\d.]+)s", text)
    status = re.search(r"^status: (\{.*\})$", text, re.M)
    latency = re.search(r"latency p50 (\d+) ms, p95 (\d+) ms", text)
    cost = re.search(r"ledger delta \$([\d.]+)", text)
    match = re.search(r"match=(\S+)", text)
    if not (wall and status and latency and cost):
        return None
    counts = ast.literal_eval(status.group(1))
    return {
        "requests": int(wall.group(1)),
        "wall_s": float(wall.group(2)),
        "ok": int(counts.get("200", 0)),
        "status": ", ".join(f"{k}: {v}" for k, v in counts.items()),
        "p50_ms": int(latency.group(1)),
        "p95_ms": int(latency.group(2)),
        "cost": float(cost.group(1)),
        "match": match.group(1) if match else "n/a",
    }


def parse_hang(text: str | None) -> dict[str, Any] | None:
    if text is None:
        return None
    wall = re.search(r"wall time: ([\d.]+)s \(request deadline (\d+)s\)", text)
    status = re.search(r"^status: (\d+)", text, re.M)
    models = re.search(r"models per step: (\{.*\})", text)
    verdict = re.search(r"HANG TEST: (PASS|FAIL)", text)
    if not (wall and status and models and verdict):
        return None
    return {
        "wall_s": float(wall.group(1)),
        "deadline_s": int(wall.group(2)),
        "status": int(status.group(1)),
        "models": ", ".join(f"{k}={v}" for k, v in json.loads(models.group(1)).items()),
        "verdict": verdict.group(1),
    }


def eval_values(prefix: str, data: dict[str, Any] | None) -> dict[str, str]:
    s = (data or {}).get("summary") or {}
    return {
        f"{prefix}_N": count(s.get("n")),
        f"{prefix}_QUALITY": num(s.get("quality"), ".3f"),
        f"{prefix}_ACCURACY": num(s.get("accuracy"), ".3f"),
        f"{prefix}_HALLUC": num(s.get("hallucination_rate"), ".1f", 100, suffix="%"),
        f"{prefix}_CITE_RECALL": num(s.get("citation_recall"), ".3f"),
        f"{prefix}_CITE_PREC": num(s.get("citation_precision"), ".3f") if "citation_precision" in s else "-",
        f"{prefix}_COST": num(s.get("cost_per_answer_usd"), ".5f", prefix="$"),
        f"{prefix}_P50": secs(s.get("p50_latency_ms")),
        f"{prefix}_P95": secs(s.get("p95_latency_ms")),
        f"{prefix}_FAILED": count(s.get("failed")),
    }


def combo_row(row: dict[str, str], chosen: dict[str, str] | None) -> str:
    models = (row["model_decompose"], row["model_draft"], row["model_verify"])
    is_chosen = chosen is not None and row["phase"] == "full" and models == (chosen["decompose"], chosen["draft"], chosen["verify"])
    if is_chosen:
        outcome = "SELECTED"
    elif row.get("passed", "").lower() == "true":
        outcome = "meets bar"
    else:
        outcome = "below bar"
    cells = [
        *(html.escape(m) for m in models),
        f"{row['phase']} ({row['n_scenarios']})",
        num(row["quality"], ".3f"),
        num(row["accuracy"], ".3f"),
        num(row["hallucination_rate"], ".1f", 100, suffix="%"),
        num(row["cost_per_answer_usd"], ".5f", prefix="$"),
        outcome,
    ]
    classes = ["", "", "", "", "n", "n", "n", "n", ""]
    tds = "".join(f'<td class="{c}">{v}</td>' if c else f"<td>{v}</td>" for c, v in zip(classes, cells))
    if is_chosen:
        tds = tds.replace("<td", "<td style=\"font-weight:bold\"")
    return f"<tr>{tds}</tr>"


def optimize_table(rows: list[dict[str, str]] | None, chosen: dict[str, str] | None) -> str:
    if rows is None:
        return f"<p>{NA}</p>"
    ranked = sorted(rows, key=lambda r: (r["phase"] != "full", -float(r["quality"])))[:6]
    head = (
        "<tr><th>decompose</th><th>draft</th><th>verify</th><th>Phase (n)</th>"
        '<th class="n">Quality</th><th class="n">Accuracy</th><th class="n">Halluc.</th>'
        '<th class="n">Cost/Ans</th><th>Outcome</th></tr>'
    )
    return "<table>" + head + "".join(combo_row(r, chosen) for r in ranked) + "</table>"


def eval_table_html(runs: list[tuple[str, str, dict[str, str]]]) -> str:
    head = (
        '<tr><th>Run</th><th class="n">n</th><th class="n">Quality</th><th class="n">Accuracy</th>'
        '<th class="n">Halluc.</th><th class="n">Cite Rec / Prec</th><th class="n">$/Ans</th>'
        '<th class="n">p50 / p95</th></tr>'
    )
    body = ""
    for prefix, label, v in runs:
        body += (
            f"<tr><td>{html.escape(label)}</td><td class=\"n\">{v[prefix + '_N']}</td>"
            f"<td class=\"n\">{v[prefix + '_QUALITY']}</td><td class=\"n\">{v[prefix + '_ACCURACY']}</td>"
            f"<td class=\"n\">{v[prefix + '_HALLUC']}</td>"
            f"<td class=\"n\">{v[prefix + '_CITE_RECALL']} / {v[prefix + '_CITE_PREC']}</td>"
            f"<td class=\"n\">{v[prefix + '_COST']}</td>"
            f"<td class=\"n\">{v[prefix + '_P50']} / {v[prefix + '_P95']}</td></tr>"
        )
    return "<table>" + head + body + "</table>"


def collect(base: Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    r = Reports(base)
    optimize = r.json("optimize.json")
    rows = r.csv("optimize.csv")
    selected = r.selected()
    load = parse_load(r.text("load_test.txt"))
    hang = parse_hang(r.text("hang_test.txt"))
    if r.text("load_test.txt", required=False) is not None and load is None:
        r.note_missing("reports/load_test.txt (unreadable)")
    if r.text("hang_test.txt", required=False) is not None and hang is None:
        r.note_missing("reports/hang_test.txt (unreadable)")

    meta = (optimize or {}).get("metadata", {})
    chosen = (optimize or {}).get("chosen")
    sel_opt = (selected or {}).get("optimized", {})
    values: dict[str, str] = {
        "SEL_DECOMPOSE": (selected or {}).get("steps", {}).get("decompose", NA),
        "SEL_DRAFT": (selected or {}).get("steps", {}).get("draft", NA),
        "SEL_VERIFY": (selected or {}).get("steps", {}).get("verify", NA),
        "OPT_MIN_QUALITY": num(meta.get("min_quality"), ".2f"),
        "OPT_SPEND": num(meta.get("spent_usd"), ".4f", prefix="$"),
        "OPT_CACHE_HITS": count(meta.get("cache_hits")),
        "OPT_COMBOS": str(len(rows)) if rows is not None else NA,
        "OPT_QUALITY": num(sel_opt.get("quality"), ".3f"),
        "OPT_COST": num(sel_opt.get("cost_per_answer_usd"), ".5f", prefix="$"),
        "OPT_HALLUC": num(sel_opt.get("hallucination_rate"), ".1f", 100, suffix="%"),
        "OPT_MEETS_BAR": ("yes" if sel_opt.get("meets_quality_bar") else "no") if sel_opt else NA,
        "OPTIMIZE_TABLE": optimize_table(rows, chosen),
    }
    fallbacks = (selected or {}).get("fallbacks")
    values["SEL_FALLBACKS"] = (
        "; ".join(f"<code>{html.escape(k)}</code> &rarr; {html.escape(', '.join(v))}" for k, v in fallbacks.items())
        if fallbacks
        else NA
    )

    runs: list[tuple[str, str, dict[str, str]]] = []
    for prefix, label, filename, required in EVAL_RUNS:
        data = r.json(filename, required=required)
        v = eval_values(prefix, data)
        values.update(v)
        if data is not None or required:
            runs.append((prefix, label, v))
    before = r.json("eval_before.json", required=False)
    dev = r.json("eval_dev.json", required=False)
    ratio = NA
    if before and dev:
        b = before["summary"]["cost_per_answer_usd"]
        d = dev["summary"]["cost_per_answer_usd"]
        ratio = f"{d / b:.1f}x" if b else NA
    values["COST_RATIO"] = ratio
    values["EVAL_TABLE"] = eval_table_html(runs)

    values.update(
        {
            "LOAD_REQUESTS": str(load["requests"]) if load else NA,
            "LOAD_OK": str(load["ok"]) if load else NA,
            "LOAD_WALL": num(load["wall_s"], ".1f", suffix="s") if load else NA,
            "LOAD_P50": secs(load["p50_ms"]) if load else NA,
            "LOAD_P95": secs(load["p95_ms"]) if load else NA,
            "LOAD_COST": num(load["cost"], ".4f", prefix="$") if load else NA,
            "LOAD_STATUS": html.escape(load["status"]) if load else NA,
            "LOAD_MATCH": load["match"] if load else NA,
            "LOAD_VERDICT": ("PASS" if load["ok"] == load["requests"] else "FAIL") if load else NA,
            "HANG_VERDICT": hang["verdict"] if hang else NA,
            "HANG_WALL": num(hang["wall_s"], ".1f", suffix="s") if hang else NA,
            "HANG_DEADLINE": f"{hang['deadline_s']}s" if hang else NA,
            "HANG_STATUS": str(hang["status"]) if hang else NA,
            "HANG_MODELS": html.escape(hang["models"]) if hang else NA,
        }
    )
    stamp = r.reports / "optimize.json"
    fallback = datetime.fromtimestamp(stamp.stat().st_mtime, timezone.utc).date().isoformat() if stamp.exists() else NA
    values["DATE"] = str(sel_opt.get("date") or fallback)

    extra = {
        "min_quality": "" if meta.get("min_quality") is None else str(meta["min_quality"]),
        "spent": "" if meta.get("spent_usd") is None else str(meta["spent_usd"]),
    }
    return values, extra, r.missing


def strip_tags(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value))


def md_eval_table(values: dict[str, str]) -> str:
    lines = [
        "| Run | n | Quality | Accuracy | Halluc. | Cite Recall / Prec | Cost / Ans | p50 / p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for prefix, label, _, required in EVAL_RUNS:
        if not required and values[f"{prefix}_N"] == NA:
            continue
        lines.append(
            f"| {label} | {values[prefix + '_N']} | {values[prefix + '_QUALITY']} | {values[prefix + '_ACCURACY']} "
            f"| {values[prefix + '_HALLUC']} | {values[prefix + '_CITE_RECALL']} / {values[prefix + '_CITE_PREC']} "
            f"| {values[prefix + '_COST']} | {values[prefix + '_P50']} / {values[prefix + '_P95']} |"
        )
    return "\n".join(lines)


def readme_block(values: dict[str, str]) -> str:
    v = {k: strip_tags(x) for k, x in values.items()}
    return "\n".join(
        [
            README_START,
            f"- **Selected configuration ([config/selected.yaml](config/selected.yaml)):** `decompose={v['SEL_DECOMPOSE']}`, "
            f"`draft={v['SEL_DRAFT']}`, `verify={v['SEL_VERIFY']}`.",
            f"- **Optimiser (`optimize --eval eval/scenarios.jsonl --min-quality {v['OPT_MIN_QUALITY']} --budget-usd 5`):** "
            f"{v['OPT_COMBOS']} combinations, quality {v['OPT_QUALITY']}, cost per answer {v['OPT_COST']}, "
            f"search spend {v['OPT_SPEND']}, meets quality bar: {v['OPT_MEETS_BAR']} "
            "([reports/optimize.csv](reports/optimize.csv)).",
            "",
            md_eval_table(values),
            "",
            f"- **Load test ([reports/load_test.txt](reports/load_test.txt)):** {v['LOAD_OK']} of {v['LOAD_REQUESTS']} parallel "
            f"requests answered in {v['LOAD_WALL']} ({v['LOAD_VERDICT']}); p50 {v['LOAD_P50']}, p95 {v['LOAD_P95']}; "
            f"ledger delta {v['LOAD_COST']}; statuses: {v['LOAD_STATUS']}.",
            f"- **Hung main model ([reports/hang_test.txt](reports/hang_test.txt)):** {v['HANG_VERDICT']}; status {v['HANG_STATUS']} "
            f"in {v['HANG_WALL']} (deadline {v['HANG_DEADLINE']}); answered by {v['HANG_MODELS']}.",
            "- Final scorecard: [reports/final_scorecard.md](reports/final_scorecard.md). "
            "This block is generated by `python scripts/finalize.py`; do not edit it by hand.",
            README_END,
        ]
    )


def gate(ok: bool | None) -> str:
    return "n/a" if ok is None else ("PASS" if ok else "FAIL")


def scorecard(values: dict[str, str], extra: dict[str, str]) -> str:
    v = {k: strip_tags(x) for k, x in values.items()}

    def quality_gate(prefix: str) -> str:
        raw = v[f"{prefix}_QUALITY"]
        bar = extra["min_quality"]
        if raw == NA or not bar:
            return "n/a"
        return gate(float(raw) >= float(bar))

    spent_ok = None if not extra["spent"] else float(extra["spent"]) <= 5.0
    rows = [
        ("Dev quality", f">= {v['OPT_MIN_QUALITY']}", v["DEV_QUALITY"], quality_gate("DEV")),
        ("Held-out quality", f">= {v['OPT_MIN_QUALITY']}", v["HELD_QUALITY"], quality_gate("HELD")),
        ("Held-out 2 quality", f">= {v['OPT_MIN_QUALITY']}", v["HELD2_QUALITY"], quality_gate("HELD2")),
        ("Optimiser spend", "<= $5.00", v["OPT_SPEND"], gate(spent_ok)),
        ("Real load, all requests answered", "all", f"{v['LOAD_OK']} of {v['LOAD_REQUESTS']}", v["LOAD_VERDICT"]),
        ("Hung main model gets full answer", "PASS", v["HANG_VERDICT"], v["HANG_VERDICT"]),
    ]
    lines = [
        "# Final Scorecard",
        "",
        f"Generated by scripts/finalize.py from the files in reports/. Optimiser date: {v['DATE']}",
        "",
        "| Gate | Target | Measured | Status |",
        "|---|---|---:|---|",
        *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows],
        "",
        f"Selected: decompose={v['SEL_DECOMPOSE']}, draft={v['SEL_DRAFT']}, verify={v['SEL_VERIFY']}",
        "",
        md_eval_table(values),
        "",
    ]
    return "\n".join(lines)


def render_template(template: str, values: dict[str, str], font_pt: float) -> str:
    merged = {**values, "BASE_FONT_PT": f"{font_pt:g}"}

    def fill(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in merged:
            raise KeyError(f"template placeholder {key} has no value")
        value = merged[key]
        if "<" in value or key == "BASE_FONT_PT":
            return value
        return html.escape(value, quote=False)

    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", fill, template)


def replace_readme(text: str, block: str) -> str:
    if README_START in text and README_END in text:
        head, rest = text.split(README_START, 1)
        _, tail = rest.split(README_END, 1)
        return head + block + tail
    match = re.search(r"(## Measured Results[^\n]*\n)(.*?)(\n---\n)", text, re.S)
    if not match:
        raise SystemExit("README has no Measured Results section")
    return text[: match.start()] + "## Measured Results\n\n" + block + "\n" + text[match.start(3) :]


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    return None


def export_pdf(html_path: Path, pdf_path: Path) -> bool:
    chrome = find_chrome()
    if chrome is None:
        print("no Chrome/Chromium found; install one to export the PDF", file=sys.stderr)
        return False
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--no-pdf-header-footer",
            "--disable-gpu",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return pdf_path.exists()


def pdf_pages(pdf_path: Path) -> int:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        return doc.page_count


def build_pdf(base: Path, template: str, values: dict[str, str]) -> tuple[bool, int]:
    html_path = base / "docs" / "writeup.html"
    pdf_path = base / "docs" / "writeup.pdf"
    font = DEFAULT_FONT_PT
    pages = 0
    while True:
        html_path.write_text(render_template(template, values, font), encoding="utf-8")
        if not export_pdf(html_path, pdf_path):
            return False, 0
        pages = pdf_pages(pdf_path)
        if pages <= 2 or font <= MIN_FONT_PT:
            return pages <= 2, pages
        font = round(font - 0.5, 2)


def existing_font(path: Path) -> float:
    match = re.search(r"<!--fs=([\d.]+)-->", path.read_text(encoding="utf-8")) if path.exists() else None
    return float(match.group(1)) if match else DEFAULT_FONT_PT


def check(base: Path, values: dict[str, str], template: str) -> list[str]:
    problems: list[str] = []
    readme = base / "README.md"
    expected_block = readme_block(values)
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if README_START not in text or README_END not in text:
        problems.append("README.md has no RESULTS markers")
    else:
        current = README_START + text.split(README_START, 1)[1].split(README_END, 1)[0] + README_END
        if current != expected_block:
            problems.append("README.md results block differs from reports/")
    writeup = base / "docs" / "writeup.html"
    if not writeup.exists():
        problems.append("docs/writeup.html missing")
    elif writeup.read_text(encoding="utf-8") != render_template(template, values, existing_font(writeup)):
        problems.append("docs/writeup.html differs from reports/")
    return problems


def run(base: Path, check_only: bool = False, pdf: bool = True) -> int:
    values, extra, missing = collect(base)
    template_path = base / "docs" / "writeup.template.html"
    template = template_path.read_text(encoding="utf-8")
    code = 0
    if check_only:
        problems = check(base, values, template)
        for item in missing:
            problems.append(f"missing report: {item}")
        for p in problems:
            print(f"CHECK FAIL: {p}")
        print("CHECK PASS" if not problems else f"CHECK FAILED ({len(problems)} problems)")
        return 1 if problems else 0

    (base / "reports").mkdir(exist_ok=True)
    (base / "reports" / "final_scorecard.md").write_text(scorecard(values, extra), encoding="utf-8")
    readme = base / "README.md"
    readme.write_text(replace_readme(readme.read_text(encoding="utf-8"), readme_block(values)), encoding="utf-8")
    (base / "docs").mkdir(exist_ok=True)
    if pdf:
        ok, pages = build_pdf(base, template, values)
        print(f"docs/writeup.pdf pages: {pages}")
        if not ok:
            print("write-up PDF is missing or longer than 2 pages", file=sys.stderr)
            code = 1
    else:
        (base / "docs" / "writeup.html").write_text(render_template(template, values, DEFAULT_FONT_PT), encoding="utf-8")
    if missing:
        print("MISSING REPORTS (shown as n/a):", file=sys.stderr)
        for item in missing:
            print(f"  {item}  -> run scripts/run_proofs.sh", file=sys.stderr)
        code = 1
    print("finalize done" if code == 0 else "finalize finished WITH PROBLEMS")
    return code


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate scorecard, README results and write-up from reports/.")
    parser.add_argument("--base", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true", help="fail if README/write-up differ from reports")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)
    sys.exit(run(args.base, check_only=args.check, pdf=not args.no_pdf))


if __name__ == "__main__":
    main()
