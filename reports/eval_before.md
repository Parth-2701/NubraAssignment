# Evaluation report

Models: decompose=gemini-flash-lite, draft=gemini-flash-lite, verify=gemini-flash-lite

| metric | value |
|---|---|
| scenarios | 26 (failed 0) |
| quality (composite) | 0.575 |
| accuracy (key-point coverage) | 0.433 |
| hallucination rate | 0.061 |
| citation recall | 0.347 |
| cost per answer | $0.00117 |
| latency p50 / p95 | 61542 / 121693 ms |
| judge cost (not in cost per answer) | $0.0070 |

| id | category | quality | key points | expectations | citations | unsupported / claims | cost | error |
|---|---|---|---|---|---|---|---|---|
| s01 | plan | 0.38 | 0.00 | 1.00 | 0.17 | 0/7 | $0.0015 |  |
| s02 | plan | 0.36 | 0.17 | 0.50 | 0.17 | 0/4 | $0.0013 |  |
| s03 | not_allowed | 0.63 | 0.50 | 1.00 | 0.20 | 0/3 | $0.0011 |  |
| s04 | not_allowed | 0.78 | 0.75 | 1.00 | 0.60 | 1/4 | $0.0013 |  |
| s05 | not_allowed | 0.35 | 0.25 | 0.75 | 0.00 | 1/2 | $0.0014 |  |
| s06 | not_allowed | 0.42 | 0.25 | 0.75 | 0.00 | 0/1 | $0.0006 |  |
| s07 | not_allowed | 0.33 | 0.00 | 1.00 | 0.83 | 1/1 | $0.0007 |  |
| s08 | not_allowed | 0.68 | 0.50 | 1.00 | 0.50 | 0/3 | $0.0011 |  |
| s09 | unsettled | 0.65 | 0.50 | 0.50 | 1.00 | 0/2 | $0.0008 |  |
| s10 | unsettled | 0.60 | 0.75 | 0.00 | 0.50 | 0/3 | $0.0010 |  |
| s11 | unsettled | 0.69 | 0.75 | 1.00 | 0.00 | 1/4 | $0.0014 |  |
| s12 | unsettled | 0.71 | 0.50 | 1.00 | 0.75 | 0/3 | $0.0009 |  |
| s13 | unsettled | 0.50 | 0.50 | 0.50 | 0.00 | 0/4 | $0.0011 |  |
| s14 | amended | 0.49 | 0.25 | 1.00 | 0.75 | 2/3 | $0.0009 |  |
| s15 | amended | 0.66 | 0.40 | 1.00 | 0.75 | 0/4 | $0.0011 |  |
| s16 | amended | 0.20 | 0.00 | 1.00 | 0.00 | 0/0 | $0.0008 |  |
| s17 | amended | 0.69 | 0.50 | 1.00 | 0.60 | 0/4 | $0.0015 |  |
| s18 | plan | 0.63 | 0.50 | 1.00 | 0.20 | 0/6 | $0.0013 |  |
| s19 | plan | 0.71 | 0.60 | 1.00 | 0.40 | 0/6 | $0.0014 |  |
| s20 | plan | 0.75 | 0.80 | 1.00 | 0.00 | 0/8 | $0.0017 |  |
| s21 | plan | 0.45 | 0.20 | 1.00 | 0.00 | 0/3 | $0.0010 |  |
| s22 | plan | 0.67 | 0.40 | 1.00 | 0.80 | 0/7 | $0.0016 |  |
| s23 | plan | 0.47 | 0.20 | 1.00 | 0.17 | 0/4 | $0.0012 |  |
| s24 | plan | 0.66 | 0.50 | 1.00 | 0.40 | 0/4 | $0.0012 |  |
| s25 | plan | 0.60 | 0.50 | 1.00 | 0.00 | 0/2 | $0.0008 |  |
| s26 | plan | 0.89 | 1.00 | 1.00 | 0.25 | 0/6 | $0.0014 |  |
