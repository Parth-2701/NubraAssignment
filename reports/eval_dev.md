# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval\scenarios.jsonl` (hash `f878a1009b3d5b41`) | Metric `v1` | Scorer `llm_judge` | Gate `PASS`
Provenance: commit `9165a0f`, prompts `2ad93d6c8f768bae`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=104 (saved $0.0857)

| metric | value |
|---|---|
| scenarios | 26 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.844 |
| accuracy (key-point coverage) | 0.786 |
| hallucination rate | 0.004 |
| citation recall | 0.680 |
| citation precision | 1.000 |
| cost per answer | $0.00274 |
| latency p50 / p95 | 14503 / 23464 ms |
| judge cost (not in cost per answer) | $0.0000 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 4 | 0 | 0.804 | 0.688 | 0.000 | 0.738 | 1.000 |
| not_allowed | 6 | 0 | 0.847 | 0.792 | 0.000 | 0.672 | 1.000 |
| plan | 11 | 0 | 0.817 | 0.744 | 0.000 | 0.632 | 1.000 |
| unsettled | 5 | 0 | 0.932 | 0.950 | 0.022 | 0.750 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.62 | 0.33 | 1.00 | 0.67 | 1.00 | 0/16 | $0.0037 |  |
| s02 | plan | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/11 | $0.0031 |  |
| s03 | not_allowed | 0.81 | 0.75 | 1.00 | 0.60 | 1.00 | 0/10 | $0.0025 |  |
| s04 | not_allowed | 0.94 | 1.00 | 1.00 | 0.60 | 1.00 | 0/8 | $0.0028 |  |
| s05 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/9 | $0.0029 |  |
| s06 | not_allowed | 0.68 | 0.50 | 1.00 | 0.50 | 1.00 | 0/6 | $0.0026 |  |
| s07 | not_allowed | 0.72 | 0.50 | 1.00 | 0.83 | 1.00 | 0/6 | $0.0022 |  |
| s08 | not_allowed | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/13 | $0.0032 |  |
| s09 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/8 | $0.0021 |  |
| s10 | unsettled | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/10 | $0.0029 |  |
| s11 | unsettled | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/10 | $0.0028 |  |
| s12 | unsettled | 0.96 | 1.00 | 1.00 | 0.75 | 1.00 | 0/11 | $0.0029 |  |
| s13 | unsettled | 0.85 | 0.75 | 1.00 | 1.00 | 1.00 | 1/6 | $0.0022 |  |
| s14 | amended | 0.71 | 0.50 | 1.00 | 0.75 | 1.00 | 0/4 | $0.0020 |  |
| s15 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/9 | $0.0021 |  |
| s16 | amended | 0.97 | 1.00 | 1.00 | 0.80 | 1.00 | 0/9 | $0.0028 |  |
| s17 | amended | 0.54 | 0.25 | 1.00 | 0.40 | 1.00 | 0/3 | $0.0018 |  |
| s18 | plan | 0.66 | 0.50 | 1.00 | 0.40 | 1.00 | 0/11 | $0.0031 |  |
| s19 | plan | 0.87 | 0.80 | 1.00 | 0.80 | 1.00 | 0/14 | $0.0032 |  |
| s20 | plan | 0.87 | 0.80 | 1.00 | 0.80 | 1.00 | 0/14 | $0.0036 |  |
| s21 | plan | 0.62 | 0.40 | 1.00 | 0.50 | 1.00 | 0/4 | $0.0020 |  |
| s22 | plan | 0.87 | 0.80 | 1.00 | 0.80 | 1.00 | 0/18 | $0.0039 |  |
| s23 | plan | 0.88 | 0.80 | 1.00 | 0.83 | 1.00 | 0/14 | $0.0034 |  |
| s24 | plan | 0.79 | 0.75 | 1.00 | 0.40 | 1.00 | 0/6 | $0.0023 |  |
| s25 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/10 | $0.0025 |  |
| s26 | plan | 0.89 | 1.00 | 1.00 | 0.25 | 1.00 | 0/11 | $0.0030 |  |

## Sample outputs

### Verified passing example: `s05` (not_allowed, quality=1.00)
- First step: Verify that retail investors who develop their own algorithms using programming knowledge are classified as tech-savvy retail investors under SEBI guidelines.
- Counts: plan=7, not_allowed=2, open_questions=1, dropped=0

### Partial / flagged example: `s01` (plan, quality=0.62)
- First step: Act as the principal while the retail client or any associated algo provider acts as your agent while using the API provided.
- Counts: plan=12, not_allowed=4, open_questions=2, dropped=2
