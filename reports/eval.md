# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval\heldout.jsonl` (hash `07bde55bce2774ca`) | Metric `v1` | Scorer `llm_judge` | Gate `PASS`
Provenance: commit `941338c`, prompts `2ad93d6c8f768bae`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)

| metric | value |
|---|---|
| scenarios | 8 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.884 |
| accuracy (key-point coverage) | 0.854 |
| hallucination rate | 0.017 |
| citation recall | 0.729 |
| citation precision | 1.000 |
| cost per answer | $0.00237 |
| latency p50 / p95 | 17239 / 28923 ms |
| judge cost (not in cost per answer) | $0.0035 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 2 | 0 | 0.867 | 0.833 | 0.000 | 0.667 | 1.000 |
| not_allowed | 2 | 0 | 0.867 | 0.833 | 0.000 | 0.667 | 1.000 |
| plan | 2 | 0 | 0.828 | 0.750 | 0.050 | 0.750 | 1.000 |
| unsettled | 2 | 0 | 0.975 | 1.000 | 0.000 | 0.833 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| h01 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/12 | $0.0024 |  |
| h02 | plan | 0.66 | 0.50 | 1.00 | 0.50 | 1.00 | 1/8 | $0.0028 |  |
| h03 | not_allowed | 0.90 | 1.00 | 1.00 | 0.33 | 1.00 | 0/6 | $0.0021 |  |
| h04 | not_allowed | 0.83 | 0.67 | 1.00 | 1.00 | 1.00 | 0/8 | $0.0023 |  |
| h05 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/10 | $0.0027 |  |
| h06 | unsettled | 0.95 | 1.00 | 1.00 | 0.67 | 1.00 | 0/11 | $0.0027 |  |
| h07 | amended | 0.95 | 1.00 | 1.00 | 0.67 | 1.00 | 0/3 | $0.0020 |  |
| h08 | amended | 0.78 | 0.67 | 1.00 | 0.67 | 1.00 | 0/2 | $0.0018 |  |

## Sample outputs

### Verified passing example: `h01` (plan, quality=1.00)
- First step: Comply with RA Regulations (specifically Regulation 24(7) introduced in force, superseding the superseded 2025 regulations) ensuring sole responsibility for security, confidentiali
- Counts: plan=10, not_allowed=2, open_questions=1, dropped=0

### Partial / flagged example: `h02` (plan, quality=0.66)
- First step: Comply with Consolidated Circular for Non-Neat Frontend (NNF) Facility Ref No: NSE/INVG/73992 dated April 30, 2026, which replaces earlier consolidated circular NSE/MSD/67753 dated
- Counts: plan=6, not_allowed=2, open_questions=1, dropped=0
