# S7 training data: groups against targets

Targets: shares from 100,000 draws of the committed sampler (no model), times the plan's sizes (3000 reader examples, 1000 Hinglish answers); answers one third each for when / what time / how much. Rebalancing only cut groups above 1.5x their target; a group below 0.5x is a known gap and nothing more was generated for it. Reader tables count the main sentence of each example; the earlier sentences that changes refer to (715 kept) are extra examples, not in these counts. Replay examples (plain Qwen answers) are not rebalanced. Code-template sentences (monthly bills and income, written without the 7B) are in these counts, are cut first when a group is over its cap, and are kept to at most 10% of the reader's main sentences: 295 kept.

**Reader examples by type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| repeat_daily | 9.1% | 272 | 362 | 362 | 10.6% | 1.33 |  |
| receivable | 7.1% | 214 | 208 | 208 | 6.1% | 0.97 |  |
| deadline | 6.9% | 208 | 264 | 264 | 7.8% | 1.27 |  |
| range | 6.0% | 179 | 198 | 198 | 5.8% | 1.10 |  |
| repeat_weekdays | 5.9% | 178 | 206 | 206 | 6.1% | 1.16 |  |
| update_moved_date | 5.1% | 154 | 152 | 152 | 4.5% | 0.98 |  |
| keep_ready | 5.0% | 151 | 133 | 133 | 3.9% | 0.88 |  |
| repeat_monthly | 5.0% | 149 | 254 | 224 | 6.6% | 1.50 | cut by 30 |
| owe_by_me | 5.0% | 149 | 94 | 94 | 2.8% | 0.63 |  |
| repeat_weekday_range | 4.9% | 148 | 193 | 193 | 5.7% | 1.30 |  |
| appointment | 4.5% | 134 | 136 | 136 | 4.0% | 1.02 |  |
| someone_comes | 4.5% | 134 | 148 | 148 | 4.4% | 1.11 |  |
| plain_bill | 3.7% | 112 | 126 | 126 | 3.7% | 1.12 |  |
| update_instead | 3.6% | 109 | 130 | 130 | 3.8% | 1.20 |  |
| update_done | 3.6% | 107 | 137 | 137 | 4.0% | 1.28 |  |
| update_cancelled | 3.5% | 106 | 126 | 126 | 3.7% | 1.19 |  |
| income | 3.0% | 91 | 161 | 136 | 4.0% | 1.50 | cut by 25 |
| update_moved_time | 2.2% | 66 | 63 | 63 | 1.9% | 0.95 |  |
| note | 2.0% | 60 | 60 | 60 | 1.8% | 0.99 |  |
| update_paid | 1.4% | 43 | 34 | 34 | 1.0% | 0.79 |  |
| update_part_paid | 1.4% | 41 | 36 | 36 | 1.1% | 0.88 |  |
| update_changed_amount | 1.4% | 41 | 37 | 37 | 1.1% | 0.91 |  |
| dated_important_date | 1.3% | 39 | 47 | 47 | 1.4% | 1.19 |  |
| dated_travel | 1.3% | 39 | 66 | 58 | 1.7% | 1.50 | cut by 8 |
| plain_appointment | 1.2% | 37 | 43 | 43 | 1.3% | 1.15 |  |
| dated_exam | 0.9% | 26 | 42 | 38 | 1.1% | 1.49 | cut by 4 |
| dated_shift | 0.5% | 14 | 11 | 11 | 0.3% | 0.78 |  |

**Reader examples by item kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| update | 22.2% | 667 | 715 | 715 | 21.0% | 1.07 |  |
| bill | 18.7% | 561 | 607 | 577 | 17.0% | 1.03 | cut by 30 |
| routine | 14.5% | 434 | 522 | 522 | 15.4% | 1.20 |  |
| appointment | 12.1% | 364 | 389 | 389 | 11.4% | 1.07 |  |
| receivable | 7.1% | 214 | 208 | 208 | 6.1% | 0.97 |  |
| task | 6.9% | 208 | 264 | 264 | 7.8% | 1.27 |  |
| medicine | 5.5% | 164 | 239 | 239 | 7.0% | 1.46 |  |
| important_date | 3.4% | 101 | 113 | 113 | 3.3% | 1.12 |  |
| income | 3.0% | 91 | 161 | 136 | 4.0% | 1.50 | cut by 25 |
| exam | 2.1% | 64 | 85 | 81 | 2.4% | 1.27 | cut by 4 |
| note | 2.0% | 60 | 60 | 60 | 1.8% | 0.99 |  |
| travel | 1.3% | 39 | 66 | 58 | 1.7% | 1.50 | cut by 8 |
| shift | 1.1% | 34 | 38 | 38 | 1.1% | 1.12 |  |

**Reader examples by repeat kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| daily | 9.1% | 272 | 362 | 362 | 27.4% | 1.33 |  |
| date range | 6.0% | 179 | 198 | 198 | 15.0% | 1.10 |  |
| weekdays | 5.9% | 178 | 206 | 206 | 15.6% | 1.16 |  |
| monthly | 5.0% | 149 | 254 | 224 | 17.0% | 1.50 | cut by 30 |
| weekday range | 4.9% | 148 | 193 | 193 | 14.6% | 1.30 |  |
| monthly income | 3.0% | 91 | 161 | 136 | 10.3% | 1.50 | cut by 25 |

**Reader examples by change action**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| moved_date | 5.1% | 154 | 152 | 152 | 21.3% | 0.98 |  |
| instead | 3.6% | 109 | 130 | 130 | 18.2% | 1.20 |  |
| done | 3.6% | 107 | 137 | 137 | 19.2% | 1.28 |  |
| cancelled | 3.5% | 106 | 126 | 126 | 17.6% | 1.19 |  |
| moved_time | 2.2% | 66 | 63 | 63 | 8.8% | 0.95 |  |
| paid | 1.4% | 43 | 34 | 34 | 4.8% | 0.79 |  |
| part_paid | 1.4% | 41 | 36 | 36 | 5.0% | 0.88 |  |
| changed_amount | 1.4% | 41 | 37 | 37 | 5.2% | 0.91 |  |

**Reader examples by language (hi = Hinglish)**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| en | 45.0% | 1350 | 1722 | 1686 | 49.6% | 1.25 | cut by 36 |
| in | 35.1% | 1053 | 1321 | 1299 | 38.2% | 1.23 | cut by 22 |
| hi | 19.9% | 597 | 424 | 415 | 12.2% | 0.70 | cut by 9 |

**Hinglish answers by question type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| how much | 33.3% | 333 | 334 | 322 | 33.4% | 0.97 | cut by 12 |
| when | 33.3% | 333 | 265 | 265 | 27.5% | 0.80 |  |
| what time | 33.3% | 333 | 670 | 377 | 39.1% | 1.13 | cut by 293 |

**Hinglish answers by item kind asked about**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| bill | 27.6% | 276 | 260 | 260 | 27.0% | 0.94 |  |
| appointment | 21.4% | 214 | 93 | 90 | 9.3% | 0.42 | cut by 3, **gap** (below half) |
| routine | 16.4% | 164 | 417 | 247 | 25.6% | 1.50 | cut by 170 |
| receivable | 8.1% | 81 | 133 | 121 | 12.6% | 1.50 | cut by 12 |
| task | 7.9% | 79 | 66 | 62 | 6.4% | 0.79 | cut by 4 |
| medicine | 6.2% | 62 | 209 | 93 | 9.6% | 1.50 | cut by 116 |
| important_date | 3.8% | 38 | 22 | 22 | 2.3% | 0.58 |  |
| income | 3.4% | 34 | 6 | 6 | 0.6% | 0.18 | **gap** (below half) |
| exam | 2.4% | 24 | 30 | 30 | 3.1% | 1.24 |  |
| travel | 1.5% | 15 | 14 | 14 | 1.5% | 0.95 |  |
| shift | 1.3% | 13 | 19 | 19 | 2.0% | 1.48 |  |

**Known gaps**

- Hinglish answers by item kind asked about: appointment 90 of 214
- Hinglish answers by item kind asked about: income 6 of 34
