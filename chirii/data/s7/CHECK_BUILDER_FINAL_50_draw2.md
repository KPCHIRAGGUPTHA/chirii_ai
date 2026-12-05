# Builder's final check of 50, second draw (5 Dec, before training)

Drawn after the payment-word fix, stratified by family (at least 6 each), none from an earlier sample (rounds 1-2, draw 1). Checked by hand by the builder.

**Result: 3 of 50 wrong (6%).** By family: change 0/13, dated or note 0/6, event 2/6, hinglish template 0/6, money 1/6, repeat 0/7, template 0/6. Event and money are above 5%, so the verifier was fixed again and the 50 drawn a third time (CHECK_BUILDER_FINAL_50.md).

| # | id | family | type | lang | sentence | item | verdict |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | r1978e | change | plain_bill | in | Tuition fees ₹23800 due 26th Apr. | `{"kind": "bill", "date": "2027-04-26", "amount": 23800}` | ok |
| 2 | r2471e | change | plain_appointment | en | I need to be at the lab for a blood test on 29th October at 8:15 pm. | `{"kind": "appointment", "date": "2027-10-29", "time": "20:15"}` | ok |
| 3 | r304 | change | update_cancelled | in | The haircut is called off. | `{"kind": "update", "action": "cancelled"}` | ok |
| 4 | r1130 | change | update_done | in | The project review is done already. | `{"kind": "update", "action": "done"}` | ok |
| 5 | r601e | change | plain_bill | hi | Krishna Oil Depot payment of ₹15,000 due by 17th May. | `{"kind": "bill", "date": "2026-05-17", "amount": 15000}` | ok |
| 6 | r3689 | change | update_moved_date | in | Property tax is now on 8 Sep. | `{"kind": "update", "date": "2028-09-08", "action": "moved"}` | ok |
| 7 | r700e | change | plain_bill | en | The exam fee of 8500 rs is due on 5th Jan. | `{"kind": "bill", "date": "2028-01-05", "amount": 8500}` | ok |
| 8 | r1122 | change | update_cancelled | en | The society meeting is called off today. | `{"kind": "update", "action": "cancelled"}` | ok |
| 9 | r2490 | change | update_moved_time | en | The society meeting is now at 3.30 pm, same day. | `{"kind": "update", "time": "15:30", "action": "moved"}` | ok |
| 10 | r2919e | change | plain_appointment | in | I have a dentist appointment on 25 February at 3:15 pm. | `{"kind": "appointment", "date": "2027-02-25", "time": "15:15"}` | ok |
| 11 | r1764 | change | update_cancelled | in | The blood test at the lab is cancelled. | `{"kind": "update", "action": "cancelled"}` | ok |
| 12 | r3578 | change | update_moved_date | en | School fees are now due on 28 January. | `{"kind": "update", "date": "2029-01-28", "action": "moved"}` | ok |
| 13 | r1149e | change | plain_bill | in | Milk bill of 3.2k due 2nd May. | `{"kind": "bill", "date": "2028-05-02", "amount": 3200}` | ok |
| 14 | r69 | dated or note | note | en | My car insurance documents are in the glovebox. | `{"kind": "note"}` | ok |
| 15 | r4180 | dated or note | dated_exam | in | Semester exam on 16 February. | `{"kind": "exam", "date": "2029-02-16"}` | ok |
| 16 | r3799 | dated or note | note | en | The spare key is with my neighbour. | `{"kind": "note"}` | ok |
| 17 | r2882 | dated or note | dated_travel | en | I have a train to Chennai on December 12. | `{"kind": "travel", "date": "2028-12-12"}` | ok |
| 18 | r536 | dated or note | dated_important_date | in | Pradeep's wedding anniversary on 25th February. | `{"kind": "important_date", "date": "2027-02-25"}` | ok |
| 19 | r539 | dated or note | note | in | Plumber's number saved as Plumber Raju. | `{"kind": "note"}` | ok |
| 20 | r2063 | event | deadline | in | Must file the GST return by 9 October at 11:15 am. | `{"kind": "task", "date": "2027-10-09", "time": "11:15"}` | ok |
| 21 | r159 | event | someone_comes | en | The painter will come to my house on 3 January at 8:15 am. | `{"kind": "appointment", "date": "2029-01-03", "time": "08:15"}` | ok |
| 22 | r435 | event | deadline | in | Must send the documents to the bank before 5 Jan. | `{"kind": "task", "date": "2029-01-05"}` | ok |
| 23 | r2872 | event | deadline | en | I must pay the advance for the hall before 20th Oct. | `{"kind": "task", "date": "2027-10-20"}` | ok |
| 24 | r547 | event | appointment | en | I need to visit the passport office on 6th Oct at 8:15 am and fast. | `{"kind": "appointment", "date": "2028-10-06", "time": "08:15"}` | WRONG: doubtful, counted wrong: "visit the passport office ... and fast" (same fasting add-on) |
| 25 | r1857 | event | appointment | en | I need to visit the bank on Apr 3 at 6:15 pm for fasting. | `{"kind": "appointment", "date": "2029-04-03", "time": "18:15"}` | WRONG: "visit the bank ... for fasting" makes no sense (the sampler adds "fasting" to any appointment; 27 such sentences) |
| 26 | r3009 | hinglish template | repeat_daily | hi | Glimepiride 1 ki tablet rozana subah 7:30 baje khaani hai. | `{"kind": "medicine", "time": "07:30", "every_day": true}` | ok |
| 27 | r205 | hinglish template | receivable | hi | School wala refund 16200 rs, 27 November tak. | `{"kind": "receivable", "date": "2029-11-27", "amount": 16200}` | ok |
| 28 | r2881 | hinglish template | note | hi | Wi-Fi ka password router ke peeche likha hai, bas itna. | `{"kind": "note"}` | ok |
| 29 | r3851 | hinglish template | repeat_monthly | hi | Har mahine 28 tareekh ko 26600 rs home loan EMI ke liye rakhna hai. | `{"kind": "bill", "amount": 26600, "day_of_month": 28}` | ok |
| 30 | r444 | hinglish template | update_instead | hi | Dentist appointment ab January 7 ko instead. | `{"kind": "update", "date": "2029-01-07", "action": "moved"}` | ok |
| 31 | r725 | hinglish template | receivable | hi | Note: Yusuf se ₹17,800 lene hain. | `{"kind": "receivable", "amount": 17800}` | ok |
| 32 | r3326 | money | receivable | in | Got Rs 13,500 refund from Flipkart by 3 Aug. | `{"kind": "receivable", "date": "2028-08-03", "amount": 13500}` | WRONG: "Got Rs 13,500 refund" says the money already came, but the label is a refund still due (6 such) |
| 33 | r2278 | money | receivable | in | Esther will return Rs. 18700 to me on 4th September. | `{"kind": "receivable", "date": "2029-09-04", "amount": 18700}` | ok |
| 34 | r3870 | money | plain_bill | in | 4.9k EMI due Nov 14 | `{"kind": "bill", "date": "2029-11-14", "amount": 4900}` | ok |
| 35 | r2889 | money | receivable | en | I will receive a refund of 18800 rs from the bank by 11th Mar. | `{"kind": "receivable", "date": "2029-03-11", "amount": 18800}` | ok |
| 36 | r1338 | money | receivable | in | Deepa Gowda will return Rs 14,200 on 24th November. | `{"kind": "receivable", "date": "2028-11-24", "amount": 14200}` | ok |
| 37 | r5198 | money | income | in | I get interest from the FD of 48.9k on the 25th of every month. | `{"kind": "income", "amount": 48900, "day_of_month": 25}` | ok |
| 38 | r3892 | repeat | repeat_daily | en | Calcium tablet every night at 6:15 pm. | `{"kind": "medicine", "time": "18:15", "every_day": true}` | ok |
| 39 | r3973 | repeat | repeat_weekday_range | in | Tuition every Monday to Saturday at 9:15 am. | `{"kind": "routine", "time": "09:15", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` | ok |
| 40 | r4136 | repeat | repeat_weekdays | en | Gym every Monday and Thursday at 2:30 pm. | `{"kind": "routine", "time": "14:30", "weekdays": ["Monday", "Thursday"]}` | ok |
| 41 | r2145 | repeat | repeat_weekdays | in | Office cab every Saturday and Sunday at 11.15 am. | `{"kind": "routine", "time": "11:15", "weekdays": ["Saturday", "Sunday"]}` | ok |
| 42 | r2784 | repeat | repeat_daily | en | Amlodipine 5, every night, at 9 pm and 9:30 pm. | `{"kind": "medicine", "time": "21:00", "extra_times": ["21:30"], "every_day": true}` | ok |
| 43 | r1912 | repeat | range | en | My schedule is busy; I have the sports meet from 26 to 31 May. | `{"kind": "appointment", "date": "2026-05-26", "end_date": "2026-05-31"}` | ok |
| 44 | r2827 | repeat | repeat_daily | in | Vitamin D3 every night at 9 pm. | `{"kind": "medicine", "time": "21:00", "every_day": true}` | ok |
| 45 | tinc77 | template | income | en | I get 40k shop rent on the 10th of each month. | `{"kind": "income", "amount": 40000, "day_of_month": 10}` | ok |
| 46 | trep123 | template | repeat_monthly | en | Maid's salary amount ₹4,700, paid every month on the 15th. | `{"kind": "bill", "amount": 4700, "day_of_month": 15}` | ok |
| 47 | trep147 | template | repeat_monthly | en | Driver's salary 2.5k on the 12th of each month, dont forget | `{"kind": "bill", "amount": 2500, "day_of_month": 12}` | ok |
| 48 | trep75 | template | repeat_monthly | en | I give 4.8k for education loan EMI every month on the 3rd. | `{"kind": "bill", "amount": 4800, "day_of_month": 3}` | ok |
| 49 | tinc135 | template | income | in | my tuition income ₹17600 comes every month on the 7th | `{"kind": "income", "amount": 17600, "day_of_month": 7}` | ok |
| 50 | trep76 | template | repeat_monthly | hi | SIP 10200 rs every month 20th ko bharna hai. | `{"kind": "bill", "amount": 10200, "day_of_month": 20}` | ok |
