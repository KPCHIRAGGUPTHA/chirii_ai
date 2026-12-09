# S7 bars (run once, 6 December 2026)

**Verdict: KEEP plain Qwen (rules first): bar(s) 1 X1, 2 Q1 failed. The ship rule needs every bar.**

Fine-tune = the S7 Q8_0 (`chirii-s7-q8_0.gguf`); plain = Qwen2.5-1.5B-Instruct Q8_0. Both read sentences through the same S7 reader (`qwen_first`); "rules first" is today's system, for reference only.

## Bar 1: X1 (80 sentences)

| Group | Fine-tune | Plain | Rules first (ref.) | f16 | Bar |
| :--- | ---: | ---: | ---: | ---: | :--- |
| R | 18/20 | 8/20 | 8/20 | 18/20 | ≥ 17 and ≥ plain + 5 |
| C | 16/20 | 12/20 | 13/20 | 16/20 | ≥ 17 and ≥ plain + 5 |
| K | 11/20 | 7/20 | 12/20 | 12/20 | ≥ 17 and ≥ plain + 5 |
| M | 20/20 | 17/20 | 16/20 | 20/20 | ≥ plain − 1 |
| All | 65/80 | 44/80 | 49/80 | 66/80 | |

Wrong and not flagged (fine-tune): R+C+K 6/60 (bar ≤ 2), M 0/20 (bar ≤ 1). Plain: 4 and 3; rules first: 13 and 1.

Hinglish sentences right (fine-tune / plain): R 5/5 vs 0/5, C 2/5 vs 1/5, K 2/5 vs 2/5, M 5/5 vs 5/5

Model readings rejected by the code checks (rules' reading used, card asks to check): fine-tune 16/80, plain 60/80.

## All bars

| # | Test | Result | Bar | |
| :--- | :--- | :--- | :--- | :--- |
| 1 | X1 | see above | per group | **FAIL** |
| 2 | Q1 | fine-tune 11/20, invented 0 (plain 9/20, invented 0) | ≥ 17/20, invented 0 | **FAIL** |
| 3 | S1 no-harm (S6c system) | plain 47/50, fine-tune 46/50; lost 1, gained 0, net loss 1, McNemar p = 1.0 | net loss ≤ 2, not significant | pass |
| 4 | GSM8K (1,319) | not run (owner, 9 Dec): verdict already decided by bars 1 and 2; GSM8K will be run for any retry | within 2 points | — |
| 5 | BFCL | not run (owner, 6 Dec: S7 does not change tool calling); the owner decides | within 2 points | — |
| 6 | Q8_0 vs f16 | X1 65 vs 66; Q1 11 vs 11 | within 1 task | pass |
| 7 | All tests | 1052 passed | pass unchanged | pass |

X1 and Q1 are not independent: Q1 reuses about 15 X1 sentences in its memories (CRITERIA).
