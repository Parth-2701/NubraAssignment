# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval\scenarios.jsonl` (hash `f878a1009b3d5b41`) | Metric `v1` | Scorer `llm_judge` | Gate `PASS`
Provenance: commit `9480ec8`, prompts `2ad93d6c8f768bae`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)

| metric | value |
|---|---|
| scenarios | 26 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.835 |
| accuracy (key-point coverage) | 0.818 |
| hallucination rate | 0.004 |
| citation recall | 0.602 |
| citation precision | 1.000 |
| cost per answer | $0.00280 |
| latency p50 / p95 | 78171 / 131782 ms |
| judge cost (not in cost per answer) | $0.0137 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 4 | 0 | 0.958 | 0.950 | 0.000 | 0.887 | 1.000 |
| not_allowed | 6 | 0 | 0.822 | 0.833 | 0.000 | 0.533 | 1.000 |
| plan | 11 | 0 | 0.785 | 0.702 | 0.000 | 0.559 | 1.000 |
| unsettled | 5 | 0 | 0.863 | 0.950 | 0.028 | 0.550 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.62 | 0.33 | 1.00 | 0.67 | 1.00 | 0/13 | $0.0061 |  |
| s02 | plan | 0.82 | 0.83 | 1.00 | 0.33 | 1.00 | 0/9 | $0.0028 |  |
| s03 | not_allowed | 0.69 | 0.50 | 1.00 | 0.60 | 1.00 | 0/10 | $0.0026 |  |
| s04 | not_allowed | 0.94 | 1.00 | 1.00 | 0.60 | 1.00 | 0/10 | $0.0027 |  |
| s05 | not_allowed | 0.45 | 0.50 | 0.25 | 0.00 | 1.00 | 0/5 | $0.0024 |  |
| s06 | not_allowed | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/8 | $0.0029 |  |
| s07 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/11 | $0.0025 |  |
| s08 | not_allowed | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/12 | $0.0032 |  |
| s09 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/5 | $0.0017 |  |
| s10 | unsettled | 0.70 | 1.00 | 0.00 | 0.50 | 1.00 | 1/6 | $0.0022 |  |
| s11 | unsettled | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/7 | $0.0024 |  |
| s12 | unsettled | 0.84 | 0.75 | 1.00 | 0.75 | 1.00 | 0/12 | $0.0031 |  |
| s13 | unsettled | 0.85 | 1.00 | 1.00 | 0.00 | 1.00 | 0/6 | $0.0019 |  |
| s14 | amended | 0.96 | 1.00 | 1.00 | 0.75 | 1.00 | 0/8 | $0.0028 |  |
| s15 | amended | 0.90 | 0.80 | 1.00 | 1.00 | 1.00 | 0/7 | $0.0019 |  |
| s16 | amended | 0.97 | 1.00 | 1.00 | 0.80 | 1.00 | 0/6 | $0.0022 |  |
| s17 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/9 | $0.0028 |  |
| s18 | plan | 0.66 | 0.50 | 1.00 | 0.40 | 1.00 | 0/10 | $0.0030 |  |
| s19 | plan | 0.77 | 0.60 | 1.00 | 0.80 | 1.00 | 0/17 | $0.0036 |  |
| s20 | plan | 0.87 | 0.80 | 1.00 | 0.80 | 1.00 | 0/12 | $0.0035 |  |
| s21 | plan | 0.78 | 0.60 | 1.00 | 0.83 | 1.00 | 0/9 | $0.0028 |  |
| s22 | plan | 0.90 | 0.80 | 1.00 | 1.00 | 1.00 | 0/15 | $0.0034 |  |
| s23 | plan | 0.95 | 1.00 | 1.00 | 0.67 | 1.00 | 0/13 | $0.0033 |  |
| s24 | plan | 0.66 | 0.50 | 1.00 | 0.40 | 1.00 | 0/4 | $0.0019 |  |
| s25 | plan | 0.72 | 0.75 | 1.00 | 0.00 | 1.00 | 0/7 | $0.0023 |  |
| s26 | plan | 0.89 | 1.00 | 1.00 | 0.25 | 1.00 | 0/11 | $0.0029 |  |

## Sample outputs

### Verified passing example: `s07` (not_allowed, quality=1.00)
- First step: Ensure compliance with SEBI Research Analyst regulations currently in force under SEBI (Research Analysts) Regulations, 2014, as amended up to October 10, 2026 (superseding the sup
- Counts: plan=7, not_allowed=4, open_questions=2, dropped=1

### Partial / flagged example: `s01` (plan, quality=0.62)
- First step: Verify that the client qualifies as a 'Tech-savvy Retail Investor' by confirming they develop their own algorithms using programming knowledge.
- Counts: plan=10, not_allowed=3, open_questions=2, dropped=0
