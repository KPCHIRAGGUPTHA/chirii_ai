# S7 training data: groups against targets

Targets: shares from 100,000 draws of the committed sampler (no model), times the plan's sizes (3000 reader examples, 1000 Hinglish answers); answers one third each for when / what time / how much. Rebalancing only cut groups above 1.5x their target; a group below 0.5x is a known gap and nothing more was generated for it. Reader tables count the main sentence of each example; the earlier sentences that changes refer to (713 kept) are extra examples, not in these counts. Replay examples (plain Qwen answers) are not rebalanced. Code-template sentences (monthly bills and income, written without the 7B) are in these counts, are cut first when a group is over its cap, and are kept to at most 10% of the reader's main sentences: 296 kept.

**Reader examples by type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| repeat_daily | 9.1% | 272 | 280 | 280 | 8.7% | 1.03 |  |
| receivable | 7.1% | 214 | 208 | 208 | 6.4% | 0.97 |  |
| deadline | 6.9% | 208 | 264 | 264 | 8.2% | 1.27 |  |
| range | 6.0% | 179 | 172 | 172 | 5.3% | 0.96 |  |
| repeat_weekdays | 5.9% | 178 | 177 | 177 | 5.5% | 1.00 |  |
| update_moved_date | 5.1% | 154 | 152 | 152 | 4.7% | 0.98 |  |
| keep_ready | 5.0% | 151 | 133 | 133 | 4.1% | 0.88 |  |
| repeat_monthly | 5.0% | 149 | 254 | 224 | 6.9% | 1.50 | cut by 30 |
| owe_by_me | 5.0% | 149 | 94 | 94 | 2.9% | 0.63 |  |
| repeat_weekday_range | 4.9% | 148 | 168 | 168 | 5.2% | 1.13 |  |
| appointment | 4.5% | 134 | 136 | 136 | 4.2% | 1.02 |  |
| someone_comes | 4.5% | 134 | 148 | 148 | 4.6% | 1.11 |  |
| plain_bill | 3.7% | 112 | 126 | 126 | 3.9% | 1.12 |  |
| update_instead | 3.6% | 109 | 128 | 128 | 4.0% | 1.18 |  |
| update_done | 3.6% | 107 | 137 | 137 | 4.2% | 1.28 |  |
| update_cancelled | 3.5% | 106 | 126 | 126 | 3.9% | 1.19 |  |
| income | 3.0% | 91 | 160 | 136 | 4.2% | 1.50 | cut by 24 |
| update_moved_time | 2.2% | 66 | 63 | 63 | 1.9% | 0.95 |  |
| note | 2.0% | 60 | 60 | 60 | 1.9% | 0.99 |  |
| update_paid | 1.4% | 43 | 34 | 34 | 1.1% | 0.79 |  |
| update_part_paid | 1.4% | 41 | 36 | 36 | 1.1% | 0.88 |  |
| update_changed_amount | 1.4% | 41 | 37 | 37 | 1.1% | 0.91 |  |
| dated_important_date | 1.3% | 39 | 44 | 44 | 1.4% | 1.12 |  |
| dated_travel | 1.3% | 39 | 66 | 58 | 1.8% | 1.50 | cut by 8 |
| plain_appointment | 1.2% | 37 | 43 | 43 | 1.3% | 1.15 |  |
| dated_exam | 0.9% | 26 | 42 | 38 | 1.2% | 1.49 | cut by 4 |
| dated_shift | 0.5% | 14 | 11 | 11 | 0.3% | 0.78 |  |

**Reader examples by item kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| update | 22.2% | 667 | 713 | 713 | 22.1% | 1.07 |  |
| bill | 18.7% | 561 | 607 | 577 | 17.8% | 1.03 | cut by 30 |
| routine | 14.5% | 434 | 429 | 429 | 13.3% | 0.99 |  |
| appointment | 12.1% | 364 | 388 | 388 | 12.0% | 1.07 |  |
| receivable | 7.1% | 214 | 208 | 208 | 6.4% | 0.97 |  |
| task | 6.9% | 208 | 264 | 264 | 8.2% | 1.27 |  |
| medicine | 5.5% | 164 | 196 | 196 | 6.1% | 1.20 |  |
| important_date | 3.4% | 101 | 92 | 92 | 2.8% | 0.91 |  |
| income | 3.0% | 91 | 160 | 136 | 4.2% | 1.50 | cut by 24 |
| exam | 2.1% | 64 | 84 | 80 | 2.5% | 1.25 | cut by 4 |
| note | 2.0% | 60 | 60 | 60 | 1.9% | 0.99 |  |
| travel | 1.3% | 39 | 66 | 58 | 1.8% | 1.50 | cut by 8 |
| shift | 1.1% | 34 | 32 | 32 | 1.0% | 0.94 |  |

**Reader examples by repeat kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| daily | 9.1% | 272 | 280 | 280 | 24.2% | 1.03 |  |
| date range | 6.0% | 179 | 172 | 172 | 14.9% | 0.96 |  |
| weekdays | 5.9% | 178 | 177 | 177 | 15.3% | 1.00 |  |
| monthly | 5.0% | 149 | 254 | 224 | 19.4% | 1.50 | cut by 30 |
| weekday range | 4.9% | 148 | 168 | 168 | 14.5% | 1.13 |  |
| monthly income | 3.0% | 91 | 160 | 136 | 11.8% | 1.50 | cut by 24 |

**Reader examples by change action**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| moved_date | 5.1% | 154 | 152 | 152 | 21.3% | 0.98 |  |
| instead | 3.6% | 109 | 128 | 128 | 18.0% | 1.18 |  |
| done | 3.6% | 107 | 137 | 137 | 19.2% | 1.28 |  |
| cancelled | 3.5% | 106 | 126 | 126 | 17.7% | 1.19 |  |
| moved_time | 2.2% | 66 | 63 | 63 | 8.8% | 0.95 |  |
| paid | 1.4% | 43 | 34 | 34 | 4.8% | 0.79 |  |
| part_paid | 1.4% | 41 | 36 | 36 | 5.0% | 0.88 |  |
| changed_amount | 1.4% | 41 | 37 | 37 | 5.2% | 0.91 |  |

**Reader examples by language (hi = Hinglish)**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| en | 45.0% | 1350 | 1635 | 1598 | 49.4% | 1.18 | cut by 37 |
| in | 35.1% | 1053 | 1253 | 1231 | 38.1% | 1.17 | cut by 22 |
| hi | 19.9% | 597 | 411 | 404 | 12.5% | 0.68 | cut by 7 |

**Hinglish answers by question type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| what time | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| when | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| how much | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |

**Hinglish answers by item kind asked about**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| bill | 27.6% | 276 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| appointment | 21.4% | 214 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| routine | 16.4% | 164 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| receivable | 8.1% | 81 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| task | 7.9% | 79 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| medicine | 6.2% | 62 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| important_date | 3.8% | 38 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| income | 3.4% | 34 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| exam | 2.4% | 24 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| travel | 1.5% | 15 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| shift | 1.3% | 13 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |

**Known gaps**

- Hinglish answers by question type: what time 0 of 333
- Hinglish answers by question type: when 0 of 333
- Hinglish answers by question type: how much 0 of 333
- Hinglish answers by item kind asked about: bill 0 of 276
- Hinglish answers by item kind asked about: appointment 0 of 214
- Hinglish answers by item kind asked about: routine 0 of 164
- Hinglish answers by item kind asked about: receivable 0 of 81
- Hinglish answers by item kind asked about: task 0 of 79
- Hinglish answers by item kind asked about: medicine 0 of 62
- Hinglish answers by item kind asked about: important_date 0 of 38
- Hinglish answers by item kind asked about: income 0 of 34
- Hinglish answers by item kind asked about: exam 0 of 24
- Hinglish answers by item kind asked about: travel 0 of 15
- Hinglish answers by item kind asked about: shift 0 of 13
