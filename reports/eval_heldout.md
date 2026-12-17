# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval/heldout.jsonl` (hash `07bde55bce2774ca`) | Metric `v1` | Scorer `llm_judge` | Gate `FAIL`
Provenance: commit `unknown`, prompts `9eab10e3d6c95f86`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)
Gate notes: quality 0.7323 < 0.80

| metric | value |
|---|---|
| scenarios | 8 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.732 |
| accuracy (key-point coverage) | 0.708 |
| hallucination rate | 0.000 |
| citation recall | 0.479 |
| citation precision | 0.875 |
| cost per answer | $0.00871 |
| latency p50 / p95 | 19309 / 41589 ms |
| judge cost (not in cost per answer) | $0.0050 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 2 | 0 | 0.867 | 0.833 | 0.000 | 0.667 | 1.000 |
| not_allowed | 2 | 0 | 0.425 | 0.500 | 0.000 | 0.000 | 0.500 |
| plan | 2 | 0 | 0.963 | 1.000 | 0.000 | 0.750 | 1.000 |
| unsettled | 2 | 0 | 0.675 | 0.500 | 0.000 | 0.500 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| h01 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/32 | $0.0157 |  |
| h02 | plan | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/28 | $0.0170 |  |
| h03 | not_allowed | 0.85 | 1.00 | 1.00 | 0.00 | 1.00 | 0/10 | $0.0065 |  |
| h04 | not_allowed | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0/0 | $0.0043 |  |
| h05 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/9 | $0.0066 |  |
| h06 | unsettled | 0.35 | 0.00 | 1.00 | 0.00 | 1.00 | 0/13 | $0.0078 |  |
| h07 | amended | 0.95 | 1.00 | 1.00 | 0.67 | 1.00 | 0/3 | $0.0062 |  |
| h08 | amended | 0.78 | 0.67 | 1.00 | 0.67 | 1.00 | 0/3 | $0.0057 |  |

## Sample outputs

### Verified passing example: `h01` (plan, quality=1.00)
- First step: Research Analyst must obtain and maintain a certificate of registration from the Board under the RA Regulations before acting as a research analyst.
- Counts: plan=31, not_allowed=1, open_questions=0, dropped=13

### Partial / flagged example: `h04` (not_allowed, quality=0.00)
- First step: (none)
- Counts: plan=0, not_allowed=0, open_questions=1, dropped=8
