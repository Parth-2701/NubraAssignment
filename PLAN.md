# Hand-off plan: produce the proofs with paid keys

Goal: run the real evidence (optimiser, evaluations, 25-request load test, hung-model test), then commit the generated files so the README and the 2-page write-up match the reports. Everything is one command per step.

## 1. Prerequisites (once)

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e . && pip install -e "./client[dev]"
pip install pymupdf
brew install tesseract          # Linux: apt install tesseract-ocr
docker compose version          # Docker must be running (or use SKIP_DOCKER=1, see 5)
cp .env.example .env            # then put your keys in .env
```

Chrome (or Chromium) must be installed: the write-up PDF is exported with headless Chrome.

Add your paid models to `config/models.yaml` with only the four-point-one fields (example):

```yaml
  - id: my-model
    api: openai                  # openai | anthropic
    base_url: https://api.openai.com/v1
    api_key_env: MY_MODEL_KEY    # variable name in .env
    model: gpt-4.1
    price_per_million_tokens: {input: 3.00, output: 15.00}
    limits: {requests_per_minute: 500, tokens_per_minute: 2000000}
```

State the limits honestly: they are the real limits of your key. The optimiser reads this list and picks the models, so no code change is needed.

## 2. Free keys may not give a clean 25/25

On free keys (about 15 requests per minute) 25 parallel real requests may not all finish inside the 180 s deadline; our own earlier real run answered 19 of 25. For the load step a paid key with higher limits is recommended. The result is saved as it is, whatever it is; the write-up reports it as measured.

## 3. Run the proofs

```bash
bash scripts/run_proofs.sh --quick    # about 5 minutes: 3 examples, 5-request load test, hang test (saved in reports/quick/)
bash scripts/run_proofs.sh            # full run, about 60-120 minutes
```

Run `--quick` first. If it shows no FAIL, run the full run. Do not run the two at once.

## 4. What each step makes

| Step | Command it runs | Makes | Time |
|---|---|---|---|
| keys | checks `.env` | list of usable models | seconds |
| build-index | `build-index` (only if `data/index.json` is missing) | `data/index.json` | 2-5 min |
| optimize | `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` | `config/selected.yaml`, `reports/optimize.csv`, `reports/optimize.json` | 30-60 min |
| eval-dev | `evaluate --eval eval/scenarios.jsonl --out reports/eval_dev --no-cache` | `reports/eval_dev.json/.md` | 10-20 min |
| eval-heldout | `evaluate --eval eval/heldout.jsonl --out reports/eval_heldout --no-cache` | `reports/eval_heldout.json/.md` | 5-10 min |
| eval-heldout2 | same with `eval/heldout2.jsonl` (skipped with a warning if the file is missing) | `reports/eval_heldout2.json/.md` | 5-10 min |
| examples | `evaluate --only s01 s02 s03 --out reports/examples/run` | `reports/examples/run.*` | 2-3 min |
| load-25 | `docker compose up -d --build`, then `scripts/load_test.py --provider real --requests 25`, then `docker compose down` | `reports/load_test.txt` | 5-10 min |
| hang | `python scripts/hang_test.py` | `reports/hang_test.txt` | 1-3 min |
| finalize | `python scripts/finalize.py` | `reports/final_scorecard.md`, README results block, `docs/writeup.html`, `docs/writeup.pdf` | under 1 min |

A failing step does not stop the run; the summary at the end lists the failed steps and the script exits 1.

## 5. Read PASS/FAIL and re-run one step

- `reports/hang_test.txt`: last line `HANG TEST: PASS` (status 200, non-empty answer, backup answered every step, wall time below the deadline) or `HANG TEST: FAIL` with the line marked `NO`.
- `reports/load_test.txt`: line `status: {'200': 25}` means all 25 answered. Any `504` or other status means that many did not.
- `reports/final_scorecard.md`: one table with PASS/FAIL/n/a per gate.
- Evaluations: `gate_passed` in `eval_*.json` and the quality line in `eval_*.md`.

Re-run one step by hand (from the repo root, venv active):

```bash
optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
evaluate --eval eval/heldout.jsonl --out reports/eval_heldout --no-cache
docker compose up -d --build && python scripts/load_test.py --provider real --requests 25 --out reports/load_test.txt; docker compose down
python scripts/hang_test.py            # add --dry to only check the setup, no model calls
python scripts/finalize.py
```

No Docker: `SKIP_DOCKER=1 bash scripts/run_proofs.sh` starts a local `uvicorn` instead.

Check that the documents match the reports at any time:

```bash
python scripts/finalize.py --check      # exit 0 = README and write-up match reports/
```

## 6. Commit and push the generated files

```bash
git status
git add reports/ config/selected.yaml README.md docs/writeup.html docs/writeup.pdf docs/writeup.template.html scripts/ tests/test_finalize.py
git commit -m "Add real proof runs: optimize, evaluations, 25-request load test, hang test, final write-up"
git push origin HEAD
```

`PLAN.md` is not committed (it is in `.git/info/exclude`).

## 7. Move our commits onto the real clone

Our work sits on top of the baseline commit `f38fbf1`.

```bash
git format-patch f38fbf1..HEAD -o /tmp/patches
cd /path/to/real/clone
git am /tmp/patches/*.patch
```

If `git am` stops, fix the conflict, `git add` the files, `git am --continue`.

## 8. Reviewer sheet mapped to commands

| # | Reviewer point | Command or file that proves it |
|---|---|---|
| MUST 1 | The exact command `optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5` runs and stays within $5; saved results come from it | run_proofs step "optimize"; `reports/optimize.csv`, `reports/optimize.json`, `config/selected.yaml` |
| MUST 2 | Nubra's own paid models work with only the section 4.1 fields and default settings | add the model to `config/models.yaml` (section 1 above), re-run the optimize step; `pytest tests/test_model_compat.py tests/test_budget_split.py` |
| MUST 3 | Correct, complete answers to the 3 example scenarios | `reports/examples/run.*` and `reports/examples/README.md` (every key point checked against the documents) |
| MUST 4 | Real test: all 25 requests answered, no limit crossed | `reports/load_test.txt` (`status: {'200': 25}`) |
| MUST 5 | A hung main model still gets a full answer from the backup in time | `reports/hang_test.txt` (`HANG TEST: PASS`); `pytest tests/test_gateway_hang.py` |
| MUST 6 | Prompts hold only general instructions; quality shown on scenarios never used for tuning | `reports/eval_heldout.*`, `reports/eval_heldout2.*`; `pytest tests/test_prompt_general.py` |
| MUST 7 | Open questions list only real gaps in the documents | `pytest tests/test_open_questions.py`; open questions in `reports/examples/` |
| MUST 8 | Final 2-page write-up PDF matches the reports | `docs/writeup.pdf`; `python scripts/finalize.py --check` |
| SHOULD 9 | README numbers match the reports; README shows adding a model, optimize and evaluation | README "Measured Results" block; `python scripts/finalize.py --check` |
| SHOULD 10 | Search triggers match whole words only | `pytest tests/test_triggers.py` |
