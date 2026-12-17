# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval/scenarios.jsonl` (hash `1067519ee4640fe0`) | Metric `v1` | Scorer `llm_judge` | Gate `FAIL`
Provenance: commit `unknown`, prompts `9eab10e3d6c95f86`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)
Gate notes: quality 0.7930 < 0.80

| metric | value |
|---|---|
| scenarios | 26 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.793 |
| accuracy (key-point coverage) | 0.803 |
| hallucination rate | 0.005 |
| citation recall | 0.640 |
| citation precision | 0.962 |
| cost per answer | $0.00853 |
| latency p50 / p95 | 28574 / 46373 ms |
| judge cost (not in cost per answer) | $0.0184 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 4 | 0 | 0.952 | 0.938 | 0.000 | 0.887 | 1.000 |
| not_allowed | 6 | 0 | 0.852 | 0.833 | 0.000 | 0.681 | 1.000 |
| plan | 11 | 0 | 0.769 | 0.738 | 0.006 | 0.615 | 0.909 |
| unsettled | 5 | 0 | 0.647 | 0.800 | 0.020 | 0.450 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.78 | 0.67 | 1.00 | 0.67 | 1.00 | 0/25 | $0.0069 |  |
| s02 | plan | 0.55 | 0.50 | 0.50 | 0.33 | 1.00 | 0/4 | $0.0055 |  |
| s03 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/37 | $0.0169 |  |
| s04 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/24 | $0.0143 |  |
| s05 | not_allowed | 0.75 | 1.00 | 0.50 | 0.00 | 1.00 | 0/12 | $0.0072 |  |
| s06 | not_allowed | 0.68 | 0.50 | 1.00 | 0.50 | 1.00 | 0/5 | $0.0042 |  |
| s07 | not_allowed | 0.72 | 0.50 | 1.00 | 0.83 | 1.00 | 0/6 | $0.0041 |  |
| s08 | not_allowed | 0.96 | 1.00 | 1.00 | 0.75 | 1.00 | 0/16 | $0.0070 |  |
| s09 | unsettled | 0.90 | 1.00 | 0.50 | 1.00 | 1.00 | 0/6 | $0.0123 |  |
| s10 | unsettled | 0.65 | 1.00 | 0.00 | 0.00 | 1.00 | 0/8 | $0.0068 |  |
| s11 | unsettled | 0.30 | 0.25 | 0.00 | 0.50 | 1.00 | 1/3 | $0.0046 |  |
| s12 | unsettled | 0.64 | 0.75 | 0.00 | 0.75 | 1.00 | 0/7 | $0.0044 |  |
| s13 | unsettled | 0.75 | 1.00 | 0.50 | 0.00 | 1.00 | 0/25 | $0.0112 |  |
| s14 | amended | 0.84 | 0.75 | 1.00 | 0.75 | 1.00 | 0/6 | $0.0074 |  |
| s15 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/10 | $0.0048 |  |
| s16 | amended | 0.97 | 1.00 | 1.00 | 0.80 | 1.00 | 0/24 | $0.0191 |  |
| s17 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/8 | $0.0093 |  |
| s18 | plan | 0.84 | 0.75 | 1.00 | 0.80 | 1.00 | 0/26 | $0.0164 |  |
| s19 | plan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0/0 | $0.0073 |  |
| s20 | plan | 0.77 | 0.60 | 1.00 | 0.80 | 1.00 | 0/9 | $0.0048 |  |
| s21 | plan | 0.80 | 0.60 | 1.00 | 1.00 | 1.00 | 0/11 | $0.0069 |  |
| s22 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/47 | $0.0162 |  |
| s23 | plan | 0.95 | 1.00 | 1.00 | 0.67 | 1.00 | 0/14 | $0.0061 |  |
| s24 | plan | 0.84 | 1.00 | 1.00 | 0.00 | 1.00 | 1/12 | $0.0063 |  |
| s25 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/13 | $0.0068 |  |
| s26 | plan | 0.93 | 1.00 | 1.00 | 0.50 | 1.00 | 0/10 | $0.0051 |  |

## Sample outputs

### Verified passing example: `s03` (not_allowed, quality=1.00)
- First step: Fintech startup must apply for and obtain empanelment as an Algo Provider with each stock exchange where algorithms are intended to trade, including meeting eligibility requirement
- Counts: plan=31, not_allowed=6, open_questions=1, dropped=0

### Partial / flagged example: `s01` (plan, quality=0.78)
- First step: Discount Broker must ensure that all retail clients who write and run their own Python trading strategies qualify as 'Tech-savvy Retail Investors' by verifying that they develop th
- Counts: plan=22, not_allowed=3, open_questions=0, dropped=3
