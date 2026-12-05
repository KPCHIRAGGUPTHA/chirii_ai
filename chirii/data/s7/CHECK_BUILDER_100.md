# S7 data: the builder's stratified 100-example check, round 2 (5 Dec)

Drawn after the rework (stricter verifier, fluency check, template questions, stricter answer checks), from data that still had answers, with none of round 1's 120 examples. At least 2 from every group. An **error** is an example that would teach something wrong: a target that does not match the sentence, a wrong, incomplete or ungrounded answer, or garbled text. Odd but correct wording is noted, not counted.

**Overall: 6 errors in 100 (6%), above the 5% limit.** Answers: 3 of 14 (21%). Reader: 3 of 86 (3.5%), all three in the 7B's Hinglish sentences (3 of the 6 7B Hinglish sentences in the sample); the other reader sentences have none.

| Family | Checked | Errors | Rate | Under 5%? |
| :--- | ---: | ---: | ---: | :--- |
| answer: how much | 4 | 2 | 50% | **no** |
| answer: what time | 7 | 1 | 14% | **no** |
| answer: when | 3 | 0 | 0% | yes |
| change | 31 | 1 | 3% | yes |
| dated or note | 10 | 0 | 0% | yes |
| event | 12 | 0 | 0% | yes |
| money | 12 | 1 | 8% | **no** |
| repeat | 16 | 1 | 6% | **no** |
| template | 5 | 0 | 0% | yes |

**Applied (owner's rule, 5 Dec):** the answers still fail, so they are left out this round; the training data is reader + replay only (`finish --no-answers`). The reader examples checked here are unchanged by that.

Every example:

| # | Id | Group | Example | Verdict |
| ---: | :--- | :--- | :--- | :--- |
| 0 | a4738 | answer: how much | Q: Krishna Oil Depot ke kitne paise dene hain? → A: ₹58,400 is now due on 17 May for Krishna Oil Depot. | ok |
| 1 | a3710 | answer: how much | Q: Mobile recharge kitna hai? → A: /mobile recharge pe due hai ₹3,050. | ERROR: stray '/' at the start of the answer (garbled) |
| 2 | a3915 | answer: how much | Q: Bank ka refund kitne ka hai? → A: ₹18,100 refund will arrive on 15 Jun 2028. | ERROR: the template question did not bring up the refund fact; the answer's ₹18,100 is not in the facts the model was given |
| 3 | a4415 | answer: how much | Q: Milk man's monthly payment ke liye kitne paise chahiye? → A: Rs 750 cash ready to pay the milkman on 8 December 2026. | ok |
| 4 | a545 | answer: what time | Q: Badminton coaching kitne baje? → A: At 8:30 am. | ok |
| 5 | a3010 | answer: what time | Q: Iron tablet kab kab leni hai, kitne baje? → A: You will take the iron tablet at 2:30 pm. | ok |
| 6 | a1739 | answer: what time | Q: Hindi class kitne baje se hai? → A: Hindi class hogi 7:45 am. | ok |
| 7 | a239 | answer: what time | Q: Hindi class kitne baje se hai? → A: Hindi class every Mon-Sat is at 7:45 am. | ok |
| 8 | a1135 | answer: what time | Q: Kitne baje hai abacus class? → A: Abacus class hoeta hai 1:00 pm. | ok (typo 'hoeta') |
| 9 | a3222 | answer: what time | Q: Kitne baje leni hai Calcium tablet? → A: You take the calcium tablet at 7:00 am. | ok |
| 10 | a1812 | answer: what time | Q: Morning walk kis time pe hai? → A: Har din 6:45 pm walk karna hai. | ERROR: the question asks about a 'morning walk' at 6:45 pm (the Hinglish sentence left out 'morning'); question and fact contradict |
| 11 | a776 | answer: when | Q: Kab tak renew the passport? → A: Passport ko renew karna hoga Tuesday 8 May 2029 tak. | ok (awkward question wording) |
| 12 | a3393 | answer: when | Q: Vinayak Packaging kab tak dena hai? → A: Till Thursday 13 April 2028, the amount for Vinayak Packaging bill is ₹19,900. | ok |
| 13 | a949 | answer: when | Q: Training workshop kis din se kis din tak hai? → A: From 24 August 2028 to 27 August 2028. | ok |
| 14 | r2593 | appointment | Parent-teacher meeting on 31st Jul at 9 pm. → `{"kind": "appointment", "date": "2026-07-31", "time": "21:00"}` (in, said 2026-06-30) | ok (9 pm parent-teacher meeting: unusual time) |
| 15 | r2092 | appointment | I need to be at home at 7 am on 10 May for the plumber's visit. → `{"kind": "appointment", "date": "2028-05-10", "time": "07:00"}` (en, said 2028-04-14) | ok |
| 16 | r1135 | dated_exam | Unit test on 30th Jul. → `{"kind": "exam", "date": "2029-07-30"}` (in, said 2029-04-08) | ok |
| 17 | r272 | dated_exam | Semester exam on Apr 6. → `{"kind": "exam", "date": "2027-04-06"}` (en, said 2026-12-08) | ok |
| 18 | r2440 | dated_important_date | Dinesh's naming ceremony on 9 May. → `{"kind": "important_date", "date": "2028-05-09"}` (in, said 2028-04-07) | ok |
| 19 | r3036 | dated_important_date | Kavya's birthday is on 23 October. → `{"kind": "important_date", "date": "2026-10-23"}` (en, said 2026-09-11) | ok |
| 20 | r973 | dated_shift | I start night shift on June 18. → `{"kind": "shift", "date": "2029-06-18"}` (en, said 2029-04-07) | ok |
| 21 | r650 | dated_shift | I have night shift on 13 Jan. → `{"kind": "shift", "date": "2029-01-13"}` (en, said 2028-11-12) | ok |
| 22 | r11 | dated_travel | I need to go to Pune on December 2. → `{"kind": "travel", "date": "2027-12-02"}` (in, said 2027-09-29) | ok |
| 23 | r2240 | dated_travel | I have a train to Chennai on October 1. → `{"kind": "travel", "date": "2026-10-01"}` (en, said 2026-07-02) | ok |
| 24 | r476 | deadline | Must return the library books by 17th Oct, last date. → `{"kind": "task", "date": "2026-10-17"}` (in, said 2026-09-18) | ok |
| 25 | r3661 | deadline | The last date to complete my KYC is 27th Feb. → `{"kind": "task", "date": "2026-02-27"}` (en, said 2026-02-26) | ok |
| 26 | r2894 | deadline | I must submit the project report by 15 September. → `{"kind": "task", "date": "2027-09-15"}` (en, said 2027-08-13) | ok |
| 27 | r3074 | deadline | Must pay the advance for the hall by 7th Aug at 6:45 pm. → `{"kind": "task", "date": "2026-08-07", "time": "18:45"}` (in, said 2026-07-27) | ok |
| 28 | r939 | deadline | The certificate must be attested by Jan 22, which is the last date. → `{"kind": "task", "date": "2030-01-22"}` (en, said 2029-12-26) | ok |
| 29 | r1556e | earlier sentence of a change | Bike insurance ₹44900 due 13th December. → `{"kind": "bill", "date": "2029-12-13", "amount": 44900}` (in, said 2029-11-28) | ok |
| 30 | r1313e | earlier sentence of a change | I need to go for a blood test at the lab on 30th May at 4:15 pm. → `{"kind": "appointment", "date": "2027-05-30", "time": "16:15"}` (en, said 2027-05-21) | ok |
| 31 | r2221e | earlier sentence of a change | My rent of ₹6,500 is due on 3 Apr. → `{"kind": "bill", "date": "2028-04-03", "amount": 6500}` (en, said 2028-02-24) | ok |
| 32 | r3587e | earlier sentence of a change | My home loan EMI of Rs 22,900 is due on April 27. → `{"kind": "bill", "date": "2029-04-27", "amount": 22900}` (in, said 2029-03-25) | ok |
| 33 | r1029e | earlier sentence of a change | Property tax ₹36,600 due 24th July. → `{"kind": "bill", "date": "2026-07-24", "amount": 36600}` (en, said 2026-07-16) | ok |
| 34 | r2684e | earlier sentence of a change | Music class on July 27 at 7 am. → `{"kind": "appointment", "date": "2027-07-27", "time": "07:00"}` (in, said 2027-06-28) | ok |
| 35 | r2709e | earlier sentence of a change | I need to go for an eye check-up on 4 January at 9:30 pm. → `{"kind": "appointment", "date": "2026-01-04", "time": "21:30"}` (in, said 2026-01-01) | ok (9:30 pm eye check-up: unusual time) |
| 36 | r3190e | earlier sentence of a change | Hostel fee of 35.4k is due on 12th Dec. → `{"kind": "bill", "date": "2026-12-12", "amount": 35400}` (en, said 2026-11-06) | ok |
| 37 | r457e | earlier sentence of a change | Car service on 30th Jun at 2:30 pm. → `{"kind": "appointment", "date": "2026-06-30", "time": "14:30"}` (en, said 2026-05-26) | ok |
| 38 | r3836e | earlier sentence of a change | I have a physiotherapy session on June 21 at 7:30 pm. → `{"kind": "appointment", "date": "2029-06-21", "time": "19:30"}` (en, said 2029-05-25) | ok |
| 39 | r2564e | earlier sentence of a change | Ganesh Stores bill of 55.7k due 7 May. → `{"kind": "bill", "date": "2026-05-07", "amount": 55700}` (en, said 2026-04-06) | ok |
| 40 | r1510e | earlier sentence of a change | Water bill of ₹1,900 due 7 Oct. → `{"kind": "bill", "date": "2027-10-07", "amount": 1900}` (en, said 2027-09-23) | ok |
| 41 | r2821e | earlier sentence of a change | School fees 8.6k due April 14. → `{"kind": "bill", "date": "2028-04-14", "amount": 8600}` (en, said 2028-04-02) | ok |
| 42 | r1798e | earlier sentence of a change | Project review on 16 Oct at 6 pm. → `{"kind": "appointment", "date": "2026-10-16", "time": "18:00"}` (in, said 2026-09-18) | ok |
| 43 | r4662 | income | Rent from tenant comes in ₹24300 on the 1st of every month. → `{"kind": "income", "amount": 24300, "day_of_month": 1}` (in, said 2029-09-24) | ok |
| 44 | r4708 | income | I receive ₹36600 on the 1st of every month from my FD interest. → `{"kind": "income", "amount": 36600, "day_of_month": 1}` (en, said 2026-01-10) | ok |
| 45 | r3923 | keep_ready | 19 March ko maid se Rs. 1500 cash ready rakhna hai. → `{"kind": "bill", "date": "2029-03-19", "amount": 1500}` (hi, said 2029-03-12) | ERROR: garbled Hinglish ('maid se ... cash ready rakhna hai': cash from the maid) |
| 46 | r1355 | keep_ready | I need to keep 2.6k cash ready to pay on Jan 21 for COD. → `{"kind": "bill", "date": "2027-01-21", "amount": 2600}` (en, said 2027-01-17) | ok |
| 47 | r2876 | note | Amma prefers the blue saree for the function. → `{"kind": "note"}` (in, said 2029-05-22) | ok |
| 48 | r3941 | note | Spare key with neighbour. → `{"kind": "note"}` (in, said 2029-09-14) | ok |
| 49 | r5169 | owe_by_me | I need to pay Jaya 4.2k by 13 June. → `{"kind": "bill", "date": "2028-06-13", "amount": 4200}` (en, said 2028-06-08) | ok |
| 50 | r2159 | owe_by_me | 1600 rs dena hai Suresh ko. → `{"kind": "bill", "amount": 1600}` (hi, said 2029-01-03) | ok |
| 51 | r338 | plain_appointment | Doctor visit on June 12 at 12 pm. → `{"kind": "appointment", "date": "2027-06-12", "time": "12:00"}` (in, said 2027-05-25) | ok |
| 52 | r2426 | plain_appointment | I have a parent-teacher meeting on 24th June at 7.30 am. → `{"kind": "appointment", "date": "2029-06-24", "time": "07:30"}` (en, said 2029-05-25) | ok |
| 53 | r1921 | plain_bill | My home loan EMI of ₹44,600 is due on 14th October. → `{"kind": "bill", "date": "2027-10-14", "amount": 44600}` (en, said 2027-09-26) | ok |
| 54 | r3146 | plain_bill | Om Enterprises bill of 53400 rs due 19 Nov. → `{"kind": "bill", "date": "2026-11-19", "amount": 53400}` (in, said 2026-11-05) | ok |
| 55 | r3263 | range | My school holidays are from 3 to 6 January. → `{"kind": "important_date", "date": "2029-01-03", "end_date": "2029-01-06"}` (en, said 2028-11-02) | ok |
| 56 | r2038 | range | I will be on an offsite from 28 February to 6 March. → `{"kind": "appointment", "date": "2026-02-28", "end_date": "2026-03-06"}` (en, said 2026-02-09) | ok |
| 57 | r3671 | range | My school holidays are from 15 to 17 February. → `{"kind": "important_date", "date": "2026-02-15", "end_date": "2026-02-17"}` (en, said 2026-01-08) | ok |
| 58 | r2474 | receivable | Suresh will return ₹11,700 to me on Aug 16. → `{"kind": "receivable", "date": "2028-08-16", "amount": 11700}` (in, said 2028-08-06) | ok |
| 59 | r2008 | receivable | Anil will return ₹19900 to me on 8 December. → `{"kind": "receivable", "date": "2026-12-08", "amount": 19900}` (in, said 2026-11-22) | ok |
| 60 | r1646 | receivable | Lalitha Bhat will return Rs 17,900 on March 27. → `{"kind": "receivable", "date": "2029-03-27", "amount": 17900}` (in, said 2029-03-07) | ok |
| 61 | r1348 | receivable | I will receive Rs. 19800 refund from Flipkart by January 1. → `{"kind": "receivable", "date": "2030-01-01", "amount": 19800}` (en, said 2029-12-23) | ok |
| 62 | r1132 | repeat_daily | Glimepiride 1, every day, at 10:30 am and 1 pm. → `{"kind": "medicine", "time": "10:30", "extra_times": ["13:00"], "every_day": true}` (en, said 2026-01-12) | ok |
| 63 | r3740 | repeat_daily | Daily dog feed karana hai 3 pm se tak. → `{"kind": "routine", "time": "15:00", "every_day": true}` (hi, said 2027-11-16) | ERROR: garbled Hinglish ('3 pm se tak') |
| 64 | r830 | repeat_daily | Amlodipine 5 every day at 3:45 pm and 9 pm. → `{"kind": "medicine", "time": "15:45", "extra_times": ["21:00"], "every_day": true}` (in, said 2029-11-28) | ok |
| 65 | r1475 | repeat_daily | Water the plants daily at 10:30 am and 10:45 am. → `{"kind": "routine", "time": "10:30", "extra_times": ["10:45"], "every_day": true}` (in, said 2026-09-27) | ok (two close times) |
| 66 | r2175 | repeat_daily | Atorvastatin 10, every night, at 9 pm and 9:30 pm. → `{"kind": "medicine", "time": "21:00", "extra_times": ["21:30"], "every_day": true}` (in, said 2029-03-25) | ok |
| 67 | r4772 | repeat_monthly | Tuition fees of Rs 27,100, dena hai every month 3rd ko. → `{"kind": "bill", "amount": 27100, "day_of_month": 3}` (hi, said 2028-02-29) | ok |
| 68 | r4705 | repeat_monthly | Society maintenance of ₹6700 on the 10th of every month. → `{"kind": "bill", "amount": 6700, "day_of_month": 10}` (en, said 2027-11-21) | ok |
| 69 | r1631 | repeat_weekday_range | I need to attend evening classes every Mon-Fri at 4:15 pm. → `{"kind": "routine", "time": "16:15", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}` (en, said 2027-01-09) | ok |
| 70 | r2840 | repeat_weekday_range | office cab every Tue-Sat at 3:45 pm → `{"kind": "routine", "time": "15:45", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` (in, said 2026-11-08) | ok |
| 71 | r1754 | repeat_weekday_range | I go to gym every Tue-Sat at 4 pm. → `{"kind": "routine", "time": "16:00", "weekdays": ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` (en, said 2028-09-11) | ok |
| 72 | r3858 | repeat_weekdays | Cricket practice every Wednesday and Thursday at 8:45 am. → `{"kind": "routine", "time": "08:45", "weekdays": ["Wednesday", "Thursday"]}` (en, said 2026-08-13) | ok |
| 73 | r3389 | repeat_weekdays | Cricket practice every Wednesday and Sunday at 9 am. → `{"kind": "routine", "time": "09:00", "weekdays": ["Wednesday", "Sunday"]}` (en, said 2027-04-09) | ok |
| 74 | r2307 | repeat_weekdays | abacus class every Monday and Wednesday at 9 pm. → `{"kind": "routine", "time": "21:00", "weekdays": ["Monday", "Wednesday"]}` (in, said 2027-05-25) | ok |
| 75 | r660 | someone_comes | The cable guy comes to the house on 22nd Dec at 10 am. → `{"kind": "appointment", "date": "2026-12-22", "time": "10:00"}` (in, said 2026-11-28) | ok |
| 76 | r3081 | someone_comes | The electrician comes to the house on 7th May at 12 noon. → `{"kind": "appointment", "date": "2028-05-07", "time": "12:00"}` (in, said 2028-04-30) | ok |
| 77 | r164 | someone_comes | The electrician will come to my house on 14th Jun at 12 noon. → `{"kind": "appointment", "date": "2027-06-14", "time": "12:00"}` (en, said 2027-06-03) | ok |
| 78 | tinc143 | template: income | I receive Rs 22,100 as tuition income every month on the 10th. → `{"kind": "income", "amount": 22100, "day_of_month": 10}` (in, said 2029-08-28) | ok |
| 79 | tinc44 | template: income | Shop rent Rs. 36900 hai, har mahine ki 1 tareekh ko aata hai. → `{"kind": "income", "amount": 36900, "day_of_month": 1}` (hi, said 2029-03-11) | ok |
| 80 | trep93 | template: repeat_monthly | Cook's salary Rs. 18200 hai, every month 28th ko. → `{"kind": "bill", "amount": 18200, "day_of_month": 28}` (hi, said 2027-10-09) | ok |
| 81 | trep129 | template: repeat_monthly | Internet bill (₹900) every month on the 28th. → `{"kind": "bill", "amount": 900, "day_of_month": 28}` (en, said 2028-07-29) | ok |
| 82 | trep104 | template: repeat_monthly | I pay Rs. 12000 chit fund on the 2nd of every month. → `{"kind": "bill", "amount": 12000, "day_of_month": 2}` (in, said 2027-08-15) | ok |
| 83 | r3398 | update_cancelled | The electrician visit is cancelled. → `{"kind": "update", "action": "cancelled"}` (en, said 2027-03-03) | ok |
| 84 | r2965 | update_cancelled | The passport office visit is cancelled. → `{"kind": "update", "action": "cancelled"}` (in, said 2027-11-18) | ok |
| 85 | r3802 | update_changed_amount | Exam fee revised to 21.5k, same due date. → `{"kind": "update", "amount": 21500, "action": "changed"}` (in, said 2028-12-10) | ok |
| 86 | r588 | update_changed_amount | The tuition fees amount was revised to 40.4k, due on the same date. → `{"kind": "update", "amount": 40400, "action": "changed"}` (en, said 2028-02-04) | ok |
| 87 | r2096 | update_done | My physiotherapy session is completed today. → `{"kind": "update", "action": "done"}` (en, said 2026-02-16) | ok |
| 88 | r1939 | update_done | Haircut done already. → `{"kind": "update", "action": "done"}` (in, said 2029-03-22) | ok |
| 89 | r1909 | update_instead | The broadband bill is now due on February 7 instead. → `{"kind": "update", "date": "2027-02-07", "action": "moved"}` (in, said 2027-01-26) | ok |
| 90 | r64 | update_instead | The society maintenance is now on Apr 8 instead. → `{"kind": "update", "date": "2026-04-08", "action": "moved"}` (in, said 2026-03-07) | ok |
| 91 | r30 | update_moved_date | The gas cylinder delivery is rescheduled to July 7. → `{"kind": "update", "date": "2026-07-07", "action": "moved"}` (en, said 2026-06-16) | ok |
| 92 | r2528 | update_moved_date | Society maintenance is now on 23 November. → `{"kind": "update", "date": "2028-11-23", "action": "moved"}` (in, said 2028-11-01) | ok |
| 93 | r2548 | update_moved_date | The interview is now on 14 April, same time. → `{"kind": "update", "date": "2026-04-14", "action": "moved"}` (in, said 2026-04-01) | ok |
| 94 | r2487 | update_moved_time | Ab bank visit 2 pm se hai. → `{"kind": "update", "time": "14:00", "action": "moved"}` (hi, said 2029-02-26) | ok |
| 95 | r3438 | update_moved_time | The society meeting is now at 8 am, same day. → `{"kind": "update", "time": "08:00", "action": "moved"}` (in, said 2028-02-02) | ok |
| 96 | r178 | update_paid | I paid the DTH recharge in full today. → `{"kind": "update", "action": "paid"}` (en, said 2028-01-31) | ok |
| 97 | r1081 | update_paid | I paid the society maintenance in full today. → `{"kind": "update", "action": "paid"}` (en, said 2029-12-14) | ok |
| 98 | r3612 | update_part_paid | paid ₹150 of the bus pass today, rest later → `{"kind": "update", "amount": 150, "action": "part_paid"}` (in, said 2026-08-31) | ok |
| 99 | r3453 | update_part_paid | Paid ₹7,400 of bike insurance ko, remaining later karna hai. → `{"kind": "update", "amount": 7400, "action": "part_paid"}` (hi, said 2029-09-07) | ERROR: garbled Hinglish ('of bike insurance ko') |
