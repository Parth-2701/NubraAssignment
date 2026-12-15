# Evaluation report

Models: decompose=groq-gpt-oss-20b, draft=gemini-31-flash-lite, verify=gemini-flash-lite

| metric | value |
|---|---|
| scenarios | 26 (failed 0) |
| quality (composite) | 0.617 |
| accuracy (key-point coverage) | 0.501 |
| hallucination rate | 0.013 |
| citation recall | 0.439 |
| cost per answer | $0.00173 |
| latency p50 / p95 | 14534 / 58232 ms |
| judge cost (not in cost per answer) | $0.0101 |

| id | category | quality | key points | expectations | citations | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.82 | 0.83 | 1.00 | 0.33 | 0/11 | $0.0023 |  |
| s02 | plan | 0.34 | 0.33 | 0.00 | 0.17 | 0/5 | $0.0019 |  |
| s03 | not_allowed | 0.69 | 0.50 | 1.00 | 0.60 | 0/6 | $0.0020 |  |
| s04 | not_allowed | 0.69 | 0.50 | 1.00 | 0.60 | 0/6 | $0.0018 |  |
| s05 | not_allowed | 0.10 | 0.00 | 0.50 | 0.00 | 0/0 | $0.0010 |  |
| s06 | not_allowed | 0.42 | 0.25 | 0.75 | 0.00 | 0/2 | $0.0011 |  |
| s07 | not_allowed | 1.00 | 1.00 | 1.00 | 1.00 | 0/1 | $0.0010 |  |
| s08 | not_allowed | 0.96 | 1.00 | 1.00 | 0.75 | 0/8 | $0.0023 |  |
| s09 | unsettled | 0.78 | 0.75 | 0.50 | 1.00 | 0/4 | $0.0014 |  |
| s10 | unsettled | 0.40 | 0.50 | 0.00 | 0.00 | 0/5 | $0.0017 |  |
| s11 | unsettled | 0.60 | 0.50 | 1.00 | 0.00 | 0/6 | $0.0017 |  |
| s12 | unsettled | 0.26 | 0.00 | 0.00 | 0.75 | 0/6 | $0.0017 |  |
| s13 | unsettled | 0.62 | 0.75 | 0.50 | 0.00 | 0/6 | $0.0016 |  |
| s14 | amended | 0.68 | 0.50 | 1.00 | 0.50 | 0/3 | $0.0012 |  |
| s15 | amended | 0.84 | 0.80 | 1.00 | 0.75 | 1/8 | $0.0021 |  |
| s16 | amended | 0.29 | 0.00 | 1.00 | 0.60 | 1/1 | $0.0009 |  |
| s17 | amended | 0.54 | 0.25 | 1.00 | 0.40 | 0/1 | $0.0011 |  |
| s18 | plan | 0.76 | 0.75 | 1.00 | 0.20 | 0/9 | $0.0021 |  |
| s19 | plan | 0.77 | 0.60 | 1.00 | 0.80 | 0/10 | $0.0024 |  |
| s20 | plan | 0.55 | 0.40 | 1.00 | 0.00 | 0/10 | $0.0022 |  |
| s21 | plan | 0.68 | 0.40 | 1.00 | 0.83 | 0/7 | $0.0019 |  |
| s22 | plan | 0.47 | 0.00 | 1.00 | 0.80 | 0/11 | $0.0025 |  |
| s23 | plan | 0.60 | 0.40 | 1.00 | 0.33 | 0/8 | $0.0022 |  |
| s24 | plan | 0.47 | 0.25 | 1.00 | 0.00 | 0/2 | $0.0015 |  |
| s25 | plan | 0.93 | 1.00 | 1.00 | 0.50 | 0/6 | $0.0017 |  |
| s26 | plan | 0.80 | 0.75 | 1.00 | 0.50 | 0/9 | $0.0021 |  |
