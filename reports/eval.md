# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval\heldout.jsonl` (hash `07bde55bce2774ca`) | Metric `v1` | Scorer `llm_judge` | Gate `PASS`
Provenance: commit `9480ec8`, prompts `2ad93d6c8f768bae`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)

| metric | value |
|---|---|
| scenarios | 8 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.873 |
| accuracy (key-point coverage) | 0.860 |
| hallucination rate | 0.036 |
| citation recall | 0.729 |
| citation precision | 1.000 |
| cost per answer | $0.00247 |
| latency p50 / p95 | 76902 / 127779 ms |
| judge cost (not in cost per answer) | $0.0036 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 2 | 0 | 0.783 | 0.667 | 0.000 | 0.667 | 1.000 |
| not_allowed | 2 | 0 | 0.952 | 1.000 | 0.100 | 1.000 | 1.000 |
| plan | 2 | 0 | 0.850 | 0.775 | 0.000 | 0.750 | 1.000 |
| unsettled | 2 | 0 | 0.906 | 1.000 | 0.077 | 0.500 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| h01 | plan | 0.90 | 0.80 | 1.00 | 1.00 | 1.00 | 0/12 | $0.0029 |  |
| h02 | plan | 0.80 | 0.75 | 1.00 | 0.50 | 1.00 | 0/13 | $0.0032 |  |
| h03 | not_allowed | 0.93 | 1.00 | 0.67 | 1.00 | 1.00 | 0/5 | $0.0022 |  |
| h04 | not_allowed | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1/5 | $0.0020 |  |
| h05 | unsettled | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1/4 | $0.0024 |  |
| h06 | unsettled | 0.85 | 1.00 | 1.00 | 0.00 | 1.00 | 0/9 | $0.0028 |  |
| h07 | amended | 0.78 | 0.67 | 1.00 | 0.67 | 1.00 | 0/4 | $0.0022 |  |
| h08 | amended | 0.78 | 0.67 | 1.00 | 0.67 | 1.00 | 0/4 | $0.0020 |  |

## Sample outputs

### Verified passing example: `h03` (not_allowed, quality=0.93)
- First step: Ensure all orders are offered to the market for matching and refrain from crossing client orders internally inside the OMS.
- Counts: plan=3, not_allowed=2, open_questions=1, dropped=1

### Partial / flagged example: `h01` (plan, quality=0.90)
- First step: Ensure sole responsibility for AI tool usage, security, and compliance: A research analyst or research entity using Artificial Intelligence tools, irrespective of the scale and sce
- Counts: plan=9, not_allowed=3, open_questions=1, dropped=0
