# Evaluation report

Models: decompose=groq-gpt-oss-120b, draft=gemini-flash-lite, verify=gemini-flash-lite
Dataset: `eval/heldout2.jsonl` (hash `52f49f2820cdb25e`) | Metric `v1` | Scorer `llm_judge` | Gate `PASS`
Provenance: commit `unknown`, prompts `9eab10e3d6c95f86`, models `1eab7a6ad18a8ed2`, as_of `latest`, cache hits=0 (saved $0.0000)

| metric | value |
|---|---|
| scenarios | 12 (failed 0) |
| scorer | llm_judge (metric v1) |
| quality (composite) | 0.846 |
| accuracy (key-point coverage) | 0.817 |
| hallucination rate | 0.000 |
| citation recall | 0.806 |
| citation precision | 1.000 |
| cost per answer | $0.00594 |
| latency p50 / p95 | 19124 / 24641 ms |
| judge cost (not in cost per answer) | $0.0059 |

## Breakdown by category

| category | n | failed | quality | accuracy | hallucination | cite recall | cite precision |
|---|---|---|---|---|---|---|---|
| amended | 2 | 0 | 0.787 | 0.625 | 0.000 | 0.833 | 1.000 |
| not_allowed | 3 | 0 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| plan | 4 | 0 | 0.938 | 0.950 | 0.000 | 0.750 | 1.000 |
| unsettled | 3 | 0 | 0.608 | 0.583 | 0.000 | 0.667 | 1.000 |

## Breakdown by scenario

| id | category | quality | key points | expectations | cite recall | cite prec | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|---|
| h201 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/13 | $0.0071 |  |
| h202 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/5 | $0.0054 |  |
| h203 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/8 | $0.0041 |  |
| h204 | plan | 0.85 | 1.00 | 1.00 | 0.00 | 1.00 | 0/17 | $0.0075 |  |
| h205 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/15 | $0.0054 |  |
| h206 | plan | 0.90 | 0.80 | 1.00 | 1.00 | 1.00 | 0/6 | $0.0073 |  |
| h207 | unsettled | 0.55 | 0.50 | 0.00 | 1.00 | 1.00 | 0/9 | $0.0069 |  |
| h208 | unsettled | 0.28 | 0.25 | 0.00 | 0.00 | 1.00 | 0/4 | $0.0055 |  |
| h209 | unsettled | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/13 | $0.0069 |  |
| h210 | plan | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/13 | $0.0061 |  |
| h211 | amended | 0.57 | 0.25 | 1.00 | 0.67 | 1.00 | 0/2 | $0.0041 |  |
| h212 | amended | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/9 | $0.0050 |  |

## Sample outputs

### Verified passing example: `h201` (not_allowed, quality=1.00)
- First step: The research analyst firm must obtain and maintain a valid certificate of registration from SEBI to act as a research analyst before providing any research services.
- Counts: plan=9, not_allowed=4, open_questions=0, dropped=1

### Partial / flagged example: `h206` (plan, quality=0.90)
- First step: Individual research analyst must conduct an annual compliance audit in respect of compliance with the RA Regulations from a member of the Institute of Chartered Accountants of Indi
- Counts: plan=6, not_allowed=0, open_questions=0, dropped=0
