# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval/scenarios.jsonl` (hash `1067519ee4640fe0`) | Metric `v1` | Scorer `llm_judge` | Gate `FAIL`
Provenance: commit `unknown`, prompts `9eab10e3d6c95f86`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)
Gate notes: quality 0.7400 < 0.80

| metric | value |
|---|---|
| scenarios | 3 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.740 |
| accuracy (key-point coverage) | 0.667 |
| hallucination rate | 0.000 |
| citation recall | 0.600 |
| citation precision | 1.000 |
| cost per answer | $0.00984 |
| latency p50 / p95 | 21444 / 27306 ms |
| judge cost (not in cost per answer) | $0.0031 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| not_allowed | 1 | 0 | 0.970 | 1.000 | 0.000 | 0.800 | 1.000 |
| plan | 2 | 0 | 0.625 | 0.500 | 0.000 | 0.500 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.70 | 0.50 | 1.00 | 0.67 | 1.00 | 0/22 | $0.0079 |  |
| s02 | plan | 0.55 | 0.50 | 0.50 | 0.33 | 1.00 | 0/7 | $0.0059 |  |
| s03 | not_allowed | 0.97 | 1.00 | 1.00 | 0.80 | 1.00 | 0/33 | $0.0157 |  |

## Sample outputs

### Verified passing example: `s03` (not_allowed, quality=0.97)
- First step: Fintech startup must apply for and obtain empanelment as an Algo Provider with the Stock Exchange.
- Counts: plan=27, not_allowed=6, open_questions=0, dropped=20

### Partial / flagged example: `s01` (plan, quality=0.70)
- First step: The discount broker must ensure it complies with the retail algorithmic trading framework, which was implemented with effect from April 1, 2026.
- Counts: plan=18, not_allowed=4, open_questions=0, dropped=0
