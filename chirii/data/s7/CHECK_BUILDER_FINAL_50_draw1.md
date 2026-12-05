# Builder's final check of 50, first draw (5 Dec, before training)

Stratified by family (at least 6 each), none from an earlier sample. Checked by hand by the builder.

**Result: 1 of 50 wrong (2%).** Change family 1 of 14 (7%), above the 5% limit, so the verifier was fixed and the 50 drawn again (CHECK_BUILDER_FINAL_50.md).

| # | id | family | type | lang | sentence | item | verdict |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | r2844e | change | plain_bill | in | My tuition fees of Rs 26,100 are due on Apr 10. | `{"kind": "bill", "date": "2026-04-10", "amount": 26100}` | ok |
| 2 | r765 | change | update_instead | in | The property tax is due instead on Jul 22. | `{"kind": "update", "date": "2026-07-22", "action": "moved"}` | ok |
| 3 | r1764e | change | plain_appointment | in | I need to go for a blood test at the lab on June 8 at 5.45 pm. | `{"kind": "appointment", "date": "2026-06-08", "time": "17:45"}` | ok |
| 4 | r2123e | change | plain_bill | hi | Health insurance premium 9.1k due June 8. | `{"kind": "bill", "date": "2028-06-08", "amount": 9100}` | ok |
| 5 | r3273e | change | plain_bill | hi | Lakshmi Traders bill of 58.6k due 26 December. | `{"kind": "bill", "date": "2029-12-26", "amount": 58600}` | ok |
| 6 | r318 | change | update_moved_time | in | Vaccination for the baby is now at 12 pm, same day. | `{"kind": "update", "time": "12:00", "action": "moved"}` | ok |
| 7 | r339e | change | plain_appointment | en | I need to visit the bank on 12th Sep at 4 pm. | `{"kind": "appointment", "date": "2026-09-12", "time": "16:00"}` | ok |
| 8 | r634e | change | plain_bill | en | Property tax ₹37,100 due 28 January. | `{"kind": "bill", "date": "2029-01-28", "amount": 37100}` | ok |
| 9 | r1796 | change | update_done | in | Annapurna Flour Mill payment done today. | `{"kind": "update", "action": "done"}` | WRONG: labelled done, but "payment done today" reads as paid (the 7B wrote payment words for a done change; 26 such in the data) |
| 10 | r1903e | change | plain_bill | en | The exam fee of 29100 rs is due on November 21. | `{"kind": "bill", "date": "2026-11-21", "amount": 29100}` | ok |
| 11 | r714 | change | update_instead | en | The baby's vaccination is scheduled for November 27 instead. | `{"kind": "update", "date": "2026-11-27", "action": "moved"}` | ok |
| 12 | r2809e | change | plain_appointment | in | Music class on August 12 at 5:15 pm. | `{"kind": "appointment", "date": "2027-08-12", "time": "17:15"}` | ok |
| 13 | r729 | change | update_done | in | The music class is done already. | `{"kind": "update", "action": "done"}` | ok |
| 14 | r2468 | change | update_moved_date | in | Water bill is now on 2 April. | `{"kind": "update", "date": "2028-04-02", "action": "moved"}` | ok |
| 15 | r1261 | dated or note | note | en | The spare key is with my neighbour. | `{"kind": "note"}` | ok |
| 16 | r18 | dated or note | dated_exam | en | My semester exam is on 1 Aug. | `{"kind": "exam", "date": "2029-08-01"}` | ok |
| 17 | r809 | dated or note | dated_travel | in | Train to Chennai on 26 April. | `{"kind": "travel", "date": "2028-04-26"}` | ok |
| 18 | r3693 | dated or note | dated_important_date | en | Rahul's birthday is on 1 October. | `{"kind": "important_date", "date": "2026-10-01"}` | ok |
| 19 | r3949 | dated or note | dated_exam | in | Unit test on 27 May. | `{"kind": "exam", "date": "2027-05-27"}` | ok |
| 20 | r577 | dated or note | dated_exam | en | I have a unit test on 17th July. | `{"kind": "exam", "date": "2029-07-17"}` | ok |
| 21 | r791 | event | someone_comes | en | The pest control team will visit my house on Oct 20 at 7:15 pm. | `{"kind": "appointment", "date": "2029-10-20", "time": "19:15"}` | ok |
| 22 | r2095 | event | someone_comes | en | The electrician comes to the house on Aug 25 at 11 am. | `{"kind": "appointment", "date": "2028-08-25", "time": "11:00"}` | ok |
| 23 | r4112 | event | plain_appointment | en | I need car service on 20th December at 1:30 pm. | `{"kind": "appointment", "date": "2026-12-20", "time": "13:30"}` | ok |
| 24 | r242 | event | someone_comes | in | The pest control team comes to the house on 6 March at 7:15 pm. | `{"kind": "appointment", "date": "2028-03-06", "time": "19:15"}` | ok |
| 25 | r3517 | event | deadline | en | I must renew my passport by May 16. | `{"kind": "task", "date": "2028-05-16"}` | ok |
| 26 | r2611 | event | someone_comes | en | The gas delivery man comes to the house on 28th Oct at 4 pm. | `{"kind": "appointment", "date": "2028-10-28", "time": "16:00"}` | ok |
| 27 | r486 | hinglish template | deadline | hi | Certificate attest karwana hai, last date February 4. | `{"kind": "task", "date": "2028-02-04"}` | ok |
| 28 | r2252 | hinglish template | update_instead | hi | Plan badla: LIC premium 19th September ko instead. | `{"kind": "update", "date": "2028-09-19", "action": "moved"}` | ok |
| 29 | r3017 | hinglish template | repeat_weekdays | hi | Har hafte Tuesday aur Saturday 3:15 pm badminton coaching, yaad rakhna. | `{"kind": "routine", "time": "15:15", "weekdays": ["Tuesday", "Saturday"]}` | ok |
| 30 | r3172 | hinglish template | update_cancelled | hi | Physiotherapy session nahi ho raha. | `{"kind": "update", "action": "cancelled"}` | ok |
| 31 | r2350 | hinglish template | repeat_daily | hi | Rozana subah 6:30 baje aur shaam 4:45 baje pe yoga karna hai. | `{"kind": "routine", "time": "06:30", "extra_times": ["16:45"], "every_day": true}` | ok |
| 32 | r3000 | hinglish template | update_moved_time | hi | Electrician visit din wahi, time raat 8:45 baje. | `{"kind": "update", "time": "20:45", "action": "moved"}` | ok |
| 33 | r2773 | money | keep_ready | en | Keep ₹2950 cash ready to pay for grocery delivery on 26 June. | `{"kind": "bill", "date": "2026-06-26", "amount": 2950}` | ok |
| 34 | r3287 | money | plain_bill | en | My electricity bill of Rs. 1350 is due on March 28. | `{"kind": "bill", "date": "2027-03-28", "amount": 1350}` | ok |
| 35 | r2099 | money | receivable | in | Kavya will return ₹15700 to me on 14th August. | `{"kind": "receivable", "date": "2028-08-14", "amount": 15700}` | ok |
| 36 | r2140 | money | plain_bill | en | Bus pass of Rs 3,950 is due on August 17. | `{"kind": "bill", "date": "2028-08-17", "amount": 3950}` | ok |
| 37 | r3871 | money | owe_by_me | en | I must pay Govind Kulkarni Rs 1,350 by 4th February. | `{"kind": "bill", "date": "2027-02-04", "amount": 1350}` | ok |
| 38 | r2553 | money | plain_bill | en | My property tax of ₹22,900 is due on Feb 26. | `{"kind": "bill", "date": "2029-02-26", "amount": 22900}` | ok |
| 39 | r3792 | repeat | repeat_weekdays | en | Music class every Monday at 6 am. | `{"kind": "routine", "time": "06:00", "weekdays": ["Monday"]}` | ok |
| 40 | r2640 | repeat | repeat_weekday_range | en | Cricket practice every Tue-Sat at 10:30 am. | `{"kind": "routine", "time": "10:30", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` | ok |
| 41 | r3921 | repeat | repeat_weekday_range | en | I have college lectures every Tuesday to Saturday at 10.15 am. | `{"kind": "routine", "time": "10:15", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` | ok |
| 42 | r4029 | repeat | repeat_daily | en | Atorvastatin 10, every morning, at 11 am. | `{"kind": "medicine", "time": "11:00", "every_day": true}` | ok |
| 43 | r3159 | repeat | range | in | From 19 to 21 April, exams, no holidays. | `{"kind": "exam", "date": "2029-04-19", "end_date": "2029-04-21"}` | ok |
| 44 | r4578 | repeat | repeat_monthly | en | Society maintenance of ₹7600 due on the 15th of every month. | `{"kind": "bill", "amount": 7600, "day_of_month": 15}` | ok |
| 45 | tinc34 | template | income | hi | FD interest: Rs 29,900, every month 30th ko lena hai. | `{"kind": "income", "amount": 29900, "day_of_month": 30}` | ok |
| 46 | trep132 | template | repeat_monthly | in | Rs. 7000 for SIP, on the 15th of every month. | `{"kind": "bill", "amount": 7000, "day_of_month": 15}` | ok |
| 47 | trep156 | template | repeat_monthly | in | 10.4k tuition fees every month on the 1st. | `{"kind": "bill", "amount": 10400, "day_of_month": 1}` | ok |
| 48 | tinc130 | template | income | en | Tuition income (₹5,600) comes on the 5th of each month. | `{"kind": "income", "amount": 5600, "day_of_month": 5}` | ok |
| 49 | trep37 | template | repeat_monthly | in | my driver's salary is 17.1k n its due on the 7th of each month | `{"kind": "bill", "amount": 17100, "day_of_month": 7}` | ok |
| 50 | trep35 | template | repeat_monthly | en | Insurance premium is Rs. 27300, to be paid every month on the 10th. | `{"kind": "bill", "amount": 27300, "day_of_month": 10}` | ok |
