# Builder's final check of 50 (5 Dec, before training): third draw

Drawn from the data that will be trained (reader + replay; answers left out), stratified by family (at least 6 each), none from an earlier sample (rounds 1-2 and draws 1-2 of this check). Includes the new Hinglish templates (6) and the monthly/income templates (6). Checked by hand by the builder.

**Result: 0 of 50 wrong (0%). Per family: change 0/13, dated or note 0/6, event 0/6, hinglish template 0/6, money 0/6, repeat 0/7, template 0/6.** Limit: 5% overall and per family.

How we got here (nothing hidden): draw 1 had 1 wrong (r1796, a done change written as "payment done"; CHECK_BUILDER_FINAL_50_draw1.md), draw 2 had 3 wrong (r1857 and r547 "fasting" for a bank or passport visit, r3326 "Got ... refund" for money still due; CHECK_BUILDER_FINAL_50_draw2.md). Each time the verifier got a rule for the whole class, all data was re-verified (43, then 30 more sentences dropped), and the 50 were drawn again from what was left. Caveat: with 6 to 13 per family, one error is already 8-17% of a family; 0 of 50 means the error rate is probably below about 6% overall (95% upper bound), not that it is zero.

| # | id | family | type | lang | sentence | item | verdict |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | r1922 | change | update_moved_time | in | team call is now at 11 am, same day. | `{"kind": "update", "time": "11:00", "action": "moved"}` | ok |
| 2 | r1812e | change | plain_appointment | en | Plumber visit scheduled for 23rd February at 8:15 am. | `{"kind": "appointment", "date": "2029-02-23", "time": "08:15"}` | ok |
| 3 | r1986e | change | plain_appointment | in | I have a music class on 8 Apr at 8:15 am. | `{"kind": "appointment", "date": "2027-04-08", "time": "08:15"}` | ok |
| 4 | r3506e | change | plain_appointment | in | Plumber visit scheduled for 12th Aug at 6:15 pm. | `{"kind": "appointment", "date": "2029-08-12", "time": "18:15"}` | ok |
| 5 | r1304e | change | plain_appointment | in | I need to drop my daughter off for the dance recital on 11th February at 7:15 am. | `{"kind": "appointment", "date": "2029-02-11", "time": "07:15"}` | ok |
| 6 | r2531e | change | plain_appointment | en | I need the car service on April 11 at 10:30 am. | `{"kind": "appointment", "date": "2028-04-11", "time": "10:30"}` | ok |
| 7 | r1131 | change | update_instead | in | Society maintenance is now on 14th December, instead. | `{"kind": "update", "date": "2027-12-14", "action": "moved"}` | ok |
| 8 | r2269e | change | plain_appointment | en | Project review on July 28 at 12:45 pm. | `{"kind": "appointment", "date": "2029-07-28", "time": "12:45"}` | ok |
| 9 | r1926e | change | plain_bill | en | Gas cylinder bill ₹2,750 due 20th May. | `{"kind": "bill", "date": "2028-05-20", "amount": 2750}` | ok |
| 10 | r1062e | change | plain_bill | hi | Gas cylinder bill Rs. 1550 due 29th Jan. | `{"kind": "bill", "date": "2026-01-29", "amount": 1550}` | ok |
| 11 | r3603 | change | update_done | in | The car service is done already. | `{"kind": "update", "action": "done"}` | ok |
| 12 | r2511e | change | plain_appointment | en | Parent-teacher meeting on 17 August at 9:30 am. | `{"kind": "appointment", "date": "2027-08-17", "time": "09:30"}` | ok |
| 13 | r2028e | change | plain_bill | in | My health insurance premium of Rs. 7400 is due on 7 March. | `{"kind": "bill", "date": "2026-03-07", "amount": 7400}` | ok |
| 14 | r946 | dated or note | dated_travel | in | Flight to Delhi on 17th March. | `{"kind": "travel", "date": "2028-03-17"}` | ok |
| 15 | r2830 | dated or note | dated_important_date | en | My sister Deepa's birthday is on November 27. | `{"kind": "important_date", "date": "2027-11-27"}` | ok |
| 16 | r1650 | dated or note | dated_important_date | in | Nisha's wedding anniversary on 9 December. | `{"kind": "important_date", "date": "2028-12-09"}` | ok |
| 17 | r3487 | dated or note | dated_exam | in | Unit test on October 19. | `{"kind": "exam", "date": "2027-10-19"}` | ok |
| 18 | r3922 | dated or note | dated_travel | in | Flight to Delhi on July 4. | `{"kind": "travel", "date": "2028-07-04"}` | ok |
| 19 | r1219 | dated or note | note | in | Locker number at bank with Murali. | `{"kind": "note"}` | ok |
| 20 | r2928 | event | deadline | en | I must submit the scholarship form by 13 October. | `{"kind": "task", "date": "2029-10-13"}` | ok |
| 21 | r1900 | event | deadline | in | Must submit the project report before June 6. | `{"kind": "task", "date": "2026-06-06"}` | ok |
| 22 | r3548 | event | deadline | in | Must submit the scholarship form by March 1. | `{"kind": "task", "date": "2028-03-01"}` | ok |
| 23 | r3310 | event | deadline | in | The last date to send the documents to the bank is 15th Apr. | `{"kind": "task", "date": "2027-04-15"}` | ok |
| 24 | r3584 | event | deadline | in | Must upload the assignment before 28th March. | `{"kind": "task", "date": "2026-03-28"}` | ok |
| 25 | r130 | event | appointment | en | I have a physiotherapy session on 6 Dec at 4:30 pm. | `{"kind": "appointment", "date": "2026-12-06", "time": "16:30"}` | ok |
| 26 | r3490 | hinglish template | update_instead | hi | Temple visit ab May 28 ko instead. | `{"kind": "update", "date": "2029-05-28", "action": "moved"}` | ok |
| 27 | r2114 | hinglish template | update_instead | hi | Property tax pehle wale din nahi, 2nd May ko. | `{"kind": "update", "date": "2028-05-02", "action": "moved"}` | ok |
| 28 | r1709 | hinglish template | repeat_weekday_range | hi | Har Tuesday se Saturday dopahar 1:15 baje swimming jaana hai. | `{"kind": "routine", "time": "13:15", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` | ok |
| 29 | r4149 | hinglish template | receivable | hi | 16.6k refund Flipkart se 27th February tak aana hai. | `{"kind": "receivable", "date": "2027-02-27", "amount": 16600}` | ok |
| 30 | r3789 | hinglish template | dated_important_date | hi | Kiran ki wedding anniversary 21st August ko pada hai. | `{"kind": "important_date", "date": "2026-08-21"}` | ok |
| 31 | r3271 | hinglish template | update_instead | hi | Property tax instead 16th January ko karenge. | `{"kind": "update", "date": "2030-01-16", "action": "moved"}` | ok |
| 32 | r885 | money | receivable | en | I will receive a refund of ₹17100 from the insurance company by 6 May. | `{"kind": "receivable", "date": "2027-05-06", "amount": 17100}` | ok |
| 33 | r2432 | money | plain_bill | in | Rs 3,200 gym membership due 23rd January. | `{"kind": "bill", "date": "2029-01-23", "amount": 3200}` | ok |
| 34 | r1181 | money | keep_ready | en | Keep 1.1k cash ready for the gas cylinder delivery tomorrow. | `{"kind": "bill", "date": "2026-02-11", "amount": 1100}` | ok |
| 35 | r2023 | money | keep_ready | in | Keep Rs 1,650 cash ready to pay maid's advance on 6 August. | `{"kind": "bill", "date": "2026-08-06", "amount": 1650}` | ok |
| 36 | r124 | money | plain_bill | in | Electricity bill of Rs. 2250 due 14th April. | `{"kind": "bill", "date": "2028-04-14", "amount": 2250}` | ok |
| 37 | r4564 | money | owe_by_me | in | I need to pay Zoya Rs. 600 by 7th Jan. | `{"kind": "bill", "date": "2030-01-07", "amount": 600}` | ok |
| 38 | r3541 | repeat | repeat_daily | in | feed the dog daily at 9 am and 4.15 pm | `{"kind": "routine", "time": "09:00", "extra_times": ["16:15"], "every_day": true}` | ok |
| 39 | r1585 | repeat | repeat_weekdays | en | I have badminton coaching every Thursday at 7:45 am. | `{"kind": "routine", "time": "07:45", "weekdays": ["Thursday"]}` | ok |
| 40 | r212 | repeat | repeat_daily | in | Telmisartan 40 daily at 1 pm and 2 pm. | `{"kind": "medicine", "time": "13:00", "extra_times": ["14:00"], "every_day": true}` | ok |
| 41 | r2344 | repeat | repeat_weekday_range | en | I swim every Mon-Fri at 7:15 am. | `{"kind": "routine", "time": "07:15", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}` | ok |
| 42 | r1474 | repeat | repeat_weekdays | en | I go to the gym every Saturday at 8 am. | `{"kind": "routine", "time": "08:00", "weekdays": ["Saturday"]}` | ok |
| 43 | r839 | repeat | repeat_daily | en | Metformin 500 daily at 10 am. | `{"kind": "medicine", "time": "10:00", "every_day": true}` | ok |
| 44 | r3797 | repeat | repeat_weekday_range | en | I attend yoga class every Tue-Sat at 6:30 pm. | `{"kind": "routine", "time": "18:30", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` | ok |
| 45 | trep36 | template | repeat_monthly | en | my chit fund is Rs. 3600 n its due on the 10th of every month | `{"kind": "bill", "amount": 3600, "day_of_month": 10}` | ok |
| 46 | trep133 | template | repeat_monthly | in | Set aside ₹23,100 for cook's salary on the 15th of every month. | `{"kind": "bill", "amount": 23100, "day_of_month": 15}` | ok |
| 47 | trep128 | template | repeat_monthly | in | SIP 19.4k gets debited every month on the 28th. | `{"kind": "bill", "amount": 19400, "day_of_month": 28}` | ok |
| 48 | trep185 | template | repeat_monthly | hi | SIP ka 17.8k every month 28th ko dena hai. | `{"kind": "bill", "amount": 17800, "day_of_month": 28}` | ok |
| 49 | trep58 | template | repeat_monthly | en | Society maintenance: Rs. 22100, on the 2nd of each month. | `{"kind": "bill", "amount": 22100, "day_of_month": 2}` | ok |
| 50 | trep115 | template | repeat_monthly | en | note: chit fund 9.9k every month on the 5th | `{"kind": "bill", "amount": 9900, "day_of_month": 5}` | ok |
