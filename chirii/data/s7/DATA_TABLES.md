# S7 training data: groups against targets

Targets: shares from 100,000 draws of the committed sampler (no model), times the plan's sizes (3000 reader examples, 1000 Hinglish answers); answers one third each for when / what time / how much. Rebalancing only cut groups above 1.5x their target; a group below 0.5x is a known gap and nothing more was generated for it. Reader tables count the main sentence of each example; the earlier sentences that changes refer to (686 kept) are extra examples, not in these counts. Replay examples (plain Qwen answers) are not rebalanced. Code-template sentences (monthly bills and income, written without the 7B) are in these counts, are cut first when a group is over its cap, and are kept to at most 10% of the reader's main sentences: 281 kept. Every Hinglish reader sentence is also a code template now (the 7B's Hinglish was replaced on the same items, chirii/s7/hinglish.py): 363 kept; these are not under the 10% cap.

**Reader examples by type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| repeat_daily | 9.1% | 272 | 288 | 288 | 9.1% | 1.06 |  |
| receivable | 7.1% | 214 | 203 | 203 | 6.4% | 0.95 |  |
| deadline | 6.9% | 208 | 264 | 264 | 8.3% | 1.27 |  |
| range | 6.0% | 179 | 172 | 172 | 5.4% | 0.96 |  |
| repeat_weekdays | 5.9% | 178 | 179 | 179 | 5.6% | 1.01 |  |
| update_moved_date | 5.1% | 154 | 152 | 152 | 4.8% | 0.98 |  |
| keep_ready | 5.0% | 151 | 133 | 133 | 4.2% | 0.88 |  |
| repeat_monthly | 5.0% | 149 | 254 | 214 | 6.7% | 1.43 | cut by 40 |
| owe_by_me | 5.0% | 149 | 94 | 94 | 3.0% | 0.63 |  |
| repeat_weekday_range | 4.9% | 148 | 169 | 169 | 5.3% | 1.14 |  |
| appointment | 4.5% | 134 | 112 | 112 | 3.5% | 0.84 |  |
| someone_comes | 4.5% | 134 | 148 | 148 | 4.7% | 1.11 |  |
| plain_bill | 3.7% | 112 | 126 | 126 | 4.0% | 1.12 |  |
| update_instead | 3.6% | 109 | 130 | 130 | 4.1% | 1.20 |  |
| update_done | 3.6% | 107 | 111 | 111 | 3.5% | 1.03 |  |
| update_cancelled | 3.5% | 106 | 123 | 123 | 3.9% | 1.16 |  |
| income | 3.0% | 91 | 160 | 131 | 4.1% | 1.45 | cut by 29 |
| update_moved_time | 2.2% | 66 | 63 | 63 | 2.0% | 0.95 |  |
| note | 2.0% | 60 | 60 | 60 | 1.9% | 0.99 |  |
| update_paid | 1.4% | 43 | 34 | 34 | 1.1% | 0.79 |  |
| update_part_paid | 1.4% | 41 | 36 | 36 | 1.1% | 0.88 |  |
| update_changed_amount | 1.4% | 41 | 37 | 37 | 1.2% | 0.91 |  |
| dated_important_date | 1.3% | 39 | 44 | 44 | 1.4% | 1.12 |  |
| dated_travel | 1.3% | 39 | 66 | 58 | 1.8% | 1.50 | cut by 8 |
| plain_appointment | 1.2% | 37 | 43 | 43 | 1.4% | 1.15 |  |
| dated_exam | 0.9% | 26 | 42 | 38 | 1.2% | 1.49 | cut by 4 |
| dated_shift | 0.5% | 14 | 11 | 11 | 0.3% | 0.78 |  |

**Reader examples by item kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| update | 22.2% | 667 | 686 | 686 | 21.6% | 1.03 |  |
| bill | 18.7% | 561 | 607 | 567 | 17.9% | 1.01 | cut by 40 |
| routine | 14.5% | 434 | 434 | 434 | 13.7% | 1.00 |  |
| appointment | 12.1% | 364 | 364 | 364 | 11.5% | 1.00 |  |
| receivable | 7.1% | 214 | 203 | 203 | 6.4% | 0.95 |  |
| task | 6.9% | 208 | 264 | 264 | 8.3% | 1.27 |  |
| medicine | 5.5% | 164 | 202 | 202 | 6.4% | 1.23 |  |
| important_date | 3.4% | 101 | 92 | 92 | 2.9% | 0.91 |  |
| income | 3.0% | 91 | 160 | 131 | 4.1% | 1.45 | cut by 29 |
| exam | 2.1% | 64 | 84 | 80 | 2.5% | 1.25 | cut by 4 |
| note | 2.0% | 60 | 60 | 60 | 1.9% | 0.99 |  |
| travel | 1.3% | 39 | 66 | 58 | 1.8% | 1.50 | cut by 8 |
| shift | 1.1% | 34 | 32 | 32 | 1.0% | 0.94 |  |

**Reader examples by repeat kind**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| daily | 9.1% | 272 | 288 | 288 | 25.0% | 1.06 |  |
| date range | 6.0% | 179 | 172 | 172 | 14.9% | 0.96 |  |
| weekdays | 5.9% | 178 | 179 | 179 | 15.5% | 1.01 |  |
| monthly | 5.0% | 149 | 254 | 214 | 18.6% | 1.43 | cut by 40 |
| weekday range | 4.9% | 148 | 169 | 169 | 14.7% | 1.14 |  |
| monthly income | 3.0% | 91 | 160 | 131 | 11.4% | 1.45 | cut by 29 |

**Reader examples by change action**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| moved_date | 5.1% | 154 | 152 | 152 | 22.2% | 0.98 |  |
| instead | 3.6% | 109 | 130 | 130 | 19.0% | 1.20 |  |
| done | 3.6% | 107 | 111 | 111 | 16.2% | 1.03 |  |
| cancelled | 3.5% | 106 | 123 | 123 | 17.9% | 1.16 |  |
| moved_time | 2.2% | 66 | 63 | 63 | 9.2% | 0.95 |  |
| paid | 1.4% | 43 | 34 | 34 | 5.0% | 0.79 |  |
| part_paid | 1.4% | 41 | 36 | 36 | 5.2% | 0.88 |  |
| changed_amount | 1.4% | 41 | 37 | 37 | 5.4% | 0.91 |  |

**Reader examples by language (hi = Hinglish)**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| en | 45.0% | 1350 | 1599 | 1552 | 48.9% | 1.15 | cut by 47 |
| in | 35.1% | 1053 | 1232 | 1207 | 38.0% | 1.15 | cut by 25 |
| hi | 19.9% | 597 | 423 | 414 | 13.0% | 0.69 | cut by 9 |

**Hinglish answers by question type**

| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| when | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| how much | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |
| what time | 33.3% | 333 | 0 | 0 | 0.0% | 0.00 | **gap** (below half) |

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

- Hinglish answers by question type: when 0 of 333
- Hinglish answers by question type: how much 0 of 333
- Hinglish answers by question type: what time 0 of 333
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
