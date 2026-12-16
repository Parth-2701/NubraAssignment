# Optimization report

Status: `PASS` | Min quality `0.82` | Spent `$1.2018` | Trials `16`
Dataset: `eval\scenarios.jsonl` (hash `f878a1009b3d5b41`) | Metric `v1` | Cache hits `409` (saved `$0.3133`)

Selected: decompose=groq-gpt-oss-120b | draft=gemini-flash-lite | verify=gemini-flash-lite

| phase | decompose | draft | verify | n | quality | halluc | cite recall | cost/answer | passed | note |
|---|---|---|---|---|---|---|---|---|---|---|
| screen | gemini-31-flash-lite | gemini-31-flash-lite | gemini-31-flash-lite | 8 | 0.786 | 0.000 | 0.633 | $0.00265 | False | 29s |
| screen | gemini-31-flash-lite | gemini-flash-lite | gemini-31-flash-lite | 8 | 0.797 | 0.000 | 0.731 | $0.00270 | False | 29s |
| screen | gemini-31-flash-lite | gemini-flash-lite | groq-gpt-oss-120b | 8 | 0.846 | 0.000 | 0.731 | $0.00238 | False | 144s; verifier_unavailable (4/8) |
| screen | gemini-31-flash-lite | gemini-flash-lite | groq-gpt-oss-20b | 8 | 0.857 | 0.012 | 0.731 | $0.00215 | False | 141s; verifier_unavailable (4/8) |
| screen | gemini-31-flash-lite | gemini-flash-lite | gemini-flash-lite | 8 | 0.823 | 0.000 | 0.731 | $0.00263 | True | 39s |
| screen | groq-gpt-oss-120b | gemini-flash-lite | gemini-flash-lite | 8 | 0.867 | 0.000 | 0.702 | $0.00264 | True | 72s |
| screen | groq-gpt-oss-20b | gemini-flash-lite | gemini-flash-lite | 8 | 0.826 | 0.000 | 0.698 | $0.00241 | True | 76s |
| screen | gemini-31-flash-lite | gemini-31-flash-lite | groq-gpt-oss-120b | 8 | 0.784 | 0.000 | 0.725 | $0.00282 | False | 71s |
| screen | gemini-31-flash-lite | gemini-31-flash-lite | groq-gpt-oss-20b | 8 | 0.809 | 0.000 | 0.725 | $0.00237 | False | 74s |
| screen | gemini-31-flash-lite | gemini-31-flash-lite | gemini-flash-lite | 8 | 0.809 | 0.000 | 0.725 | $0.00258 | False | 30s |
| screen | groq-gpt-oss-120b | gemini-31-flash-lite | gemini-31-flash-lite | 8 | 0.813 | 0.000 | 0.721 | $0.00279 | False | 44s |
| screen | groq-gpt-oss-20b | gemini-31-flash-lite | gemini-31-flash-lite | 8 | 0.795 | 0.014 | 0.752 | $0.00264 | False | 55s |
| screen | gemini-flash-lite | gemini-31-flash-lite | gemini-31-flash-lite | 8 | 0.823 | 0.014 | 0.675 | $0.00267 | True | 61s |
| full | groq-gpt-oss-20b | gemini-flash-lite | gemini-flash-lite | 26 | 0.790 | 0.004 | 0.628 | $0.00258 | False | 205s |
| full | gemini-31-flash-lite | gemini-flash-lite | gemini-flash-lite | 26 | 0.816 | 0.008 | 0.644 | $0.00271 | False | 192s |
| full | groq-gpt-oss-120b | gemini-flash-lite | gemini-flash-lite | 26 | 0.844 | 0.004 | 0.680 | $0.00274 | True | 223s |
