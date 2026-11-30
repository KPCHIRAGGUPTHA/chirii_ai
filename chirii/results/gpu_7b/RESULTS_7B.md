# 7B (b) against 1.5B (b)

Both reply sets re-marked with the current marker. A diagnostic with no decision attached (CRITERIA.md).

| | 1.5B (b) | 7B (b) |
| :--- | ---: | ---: |
| Bar A (at least 40/50) | 28/50 | 35/50 |
| Bar B (at least 7/8) | 5/8 | 8/8 |
| Invented values | 0 | 0 |
| Code-built fallbacks | 3 | 0 |
| Median time per answer | 3.7 s | 1.0 s |

Task by task: 12 pass only with 7B (b), 5 only with 1.5B (b); exact McNemar p = 0.143.

| Type | 1.5B (b) | 7B (b) |
| :--- | ---: | ---: |
| lookup | 8/10 | 8/10 |
| semantic | 8/8 | 7/8 |
| update | 4/8 | 8/8 |
| unknown | 5/8 | 8/8 |
| date_window | 1/8 | 2/8 |
| plan | 2/8 | 2/8 |

| Task | Type | 1.5B (b) | 7B (b) |
| :--- | :--- | :--- | :--- |
| S1-01 | lookup | pass | pass |
| S1-02 | lookup | pass | fail |
| S1-03 | date_window | fail | fail |
| S1-04 | date_window | fail | fail |
| S1-05 | semantic | pass | fail |
| S1-06 | plan | pass | pass |
| S1-07 | plan | fail | fail |
| S1-08 | update | fail | pass |
| S1-09 | update | pass | pass |
| S1-10 | unknown | pass | pass |
| S1-11 | lookup | pass | pass |
| S1-12 | lookup | fail | pass |
| S1-13 | date_window | fail | fail |
| S1-14 | date_window | pass | fail |
| S1-15 | semantic | pass | pass |
| S1-16 | semantic | pass | pass |
| S1-17 | plan | fail | fail |
| S1-18 | update | pass | pass |
| S1-19 | update | pass | pass |
| S1-20 | unknown | pass | pass |
| S1-21 | lookup | pass | pass |
| S1-22 | lookup | pass | pass |
| S1-23 | date_window | fail | pass |
| S1-24 | date_window | fail | pass |
| S1-25 | semantic | pass | pass |
| S1-26 | plan | fail | pass |
| S1-27 | plan | pass (fallback) | fail |
| S1-28 | update | pass | pass |
| S1-29 | update | fail | pass |
| S1-30 | unknown | pass | pass |
| S1-31 | lookup | pass | pass |
| S1-32 | lookup | pass | pass |
| S1-33 | date_window | fail | fail |
| S1-34 | semantic | pass | pass |
| S1-35 | semantic | pass | pass |
| S1-36 | plan | fail | fail |
| S1-37 | update | fail (fallback) | pass |
| S1-38 | unknown | pass | pass |
| S1-39 | unknown | fail | pass |
| S1-40 | unknown | fail | pass |
| S1-41 | lookup | fail | pass |
| S1-42 | lookup | pass | fail |
| S1-43 | date_window | fail | fail |
| S1-44 | semantic | pass | pass |
| S1-45 | semantic | pass | pass |
| S1-46 | plan | fail | fail |
| S1-47 | plan | fail (fallback) | fail |
| S1-48 | update | fail | pass |
| S1-49 | unknown | pass | pass |
| S1-50 | unknown | fail | pass |
