# S7 data: the builder's stratified 100-example check (5 Dec)

Stratified: at least 2 examples from every group (33 groups), the rest in proportion. An **error** is an example that would teach the model something wrong: a target that does not match the sentence, or an answer that is wrong, incomplete for what was asked, or garbled. Odd but correct wording is noted, not counted.

**Overall: 5 errors in 100 (5.0%), at the 5% limit (the plan's rule: above 5%, generation is fixed first).**

| Part | Checked | Errors | Rate |
| :--- | ---: | ---: | ---: |
| answers | 18 | 5 | 28% |
| reader (7B) | 77 | 0 | 0% |
| template sentences | 5 | 0 | 0% |

Per group:

| Group | Checked | Errors |
| :--- | ---: | ---: |
| answer: how much | 6 | 1 |
| answer: what time | 7 | 3 |
| answer: when | 5 | 1 |
| appointment | 2 | 0 |
| dated_exam | 2 | 0 |
| dated_important_date | 2 | 0 |
| dated_shift | 2 | 0 |
| dated_travel | 2 | 0 |
| deadline | 4 | 0 |
| earlier sentence of a change | 13 | 0 |
| income | 2 | 0 |
| keep_ready | 2 | 0 |
| note | 2 | 0 |
| owe_by_me | 2 | 0 |
| plain_appointment | 2 | 0 |
| plain_bill | 2 | 0 |
| range | 3 | 0 |
| receivable | 3 | 0 |
| repeat_daily | 6 | 0 |
| repeat_monthly | 2 | 0 |
| repeat_weekday_range | 3 | 0 |
| repeat_weekdays | 3 | 0 |
| someone_comes | 2 | 0 |
| template: income | 2 | 0 |
| template: repeat_monthly | 3 | 0 |
| update_cancelled | 2 | 0 |
| update_changed_amount | 2 | 0 |
| update_done | 2 | 0 |
| update_instead | 2 | 0 |
| update_moved_date | 2 | 0 |
| update_moved_time | 2 | 0 |
| update_paid | 2 | 0 |
| update_part_paid | 2 | 0 |

Every example:

| # | Id | Group | Example | Verdict |
| ---: | :--- | :--- | :--- | :--- |
| 0 | a4129 | answer: how much | Q: Kitna money mujhe 26 Jul se kitni baad refund milega? → A: Refund of ₹6,300 will be received on Wednesday 26 July 2028. | ok answer; garbled question |
| 1 | a4438 | answer: how much | Q: Kitna rupay mobile recharge ki tarah seekh chuka hoon main? → A: You have said a mobile recharge of ₹2,950 is due. | ok answer; garbled question |
| 2 | a4369 | answer: how much | Q: Kitna money Sanjay Pillai owe me? → A: Sanjay Pillai owes you ₹5,400. | ok |
| 3 | a1159 | answer: how much | Q: kitna money due Jul 15 le aaya hai shree dairy ke? → A: The Shree Dairy bill of ₹47,000 is due on Friday 13 July 2029, not Jul 15 as you mentioned. | ok; the answer corrects a wrong date in the question |
| 4 | a3619 | answer: how much | Q: kitna cash ready karana hoga us din? → A: Rs 2,300 cash is ready to be paid on Wednesday 16 September 2026. | ok (says the cash 'is ready' rather than 'keep it ready') |
| 5 | a4717 | answer: how much | Q: Kitna money pe 1 kaal tak milne chahiye Rs 68,000 se? → A: Rs 68,000 milne chahiye 1 kaal tak. | ERROR: answer is garbled ('milne chahiye 1 kaal tak') instead of 'on the 1st of every month' |
| 6 | a1132 | answer: what time | Q: Kitne baje Vitamin D3 ka daily dose dete hain? → A: Vitamin D3 ka daily dose 2:15 pm pe dete hain. | ERROR: leaves out the second time (8 pm); the app's 'Current details' line shows only the first time |
| 7 | a3534 | answer: what time | Q: Kitne baje dog ko feed karna hai? → A: Dog ko feed karna hai 1:45 pm par. | ok |
| 8 | a264 | answer: what time | Q: Kitne baje Thyronorm 50 lete hain? → A: Thyronorm 50 lete hain aankhon se 7:45 am aur 1:45 pm. | ERROR: nonsense words in the answer ('aankhon se') |
| 9 | a2361 | answer: what time | Q: kitne baje dog ko feed karna hai? → A: Dog ko feed karna hai 11:45 am par. | ok |
| 10 | a3557 | answer: what time | Q: Kitne baje main evening classes attend karta hoon? → A: At 6:00 am. | ok (the source sentence is odd: evening classes at 6 am) |
| 11 | a2254 | answer: what time | Q: Kitne baje morning walk? → A: At 1:30 pm. | ERROR: leaves out the second time (1:45 pm), same cause as 6 |
| 12 | a3321 | answer: what time | Q: Kitne baje certificate attested karne hain? → A: Baje certificate attested karne hain: 6:00 am. | ok (awkward wording) |
| 13 | a1829 | answer: when | Q: Passport December 11 tak kis din renew karna hai? → A: Passport renew karna hai Tuesday 11 December 2029. | ok |
| 14 | a530 | answer: when | Q: My exams kab se kab tak hain? → A: From Wednesday 3 January 2029 to Saturday 6 January 2029. | ok |
| 15 | a1560 | answer: when | Q: I December 27 tak apply karna hai, lekin kab apply karna hai? → A: You must apply by December 27, 2029, at 8:45 am. | ERROR: adds 8:45 am, the time of a different fact (cricket practice) |
| 16 | a676 | answer: when | Q: Electrician visit kab, kis din, kab tak ki tarah ke baat ki thi? → A: Electrician visit on Friday 21 September 2029 at 7:30 pm. | ok answer; garbled question |
| 17 | a2817 | answer: when | Q: kis din AC repair man aayega? → A: AC repair man aayega 23rd Nov at 7 pm. | ok |
| 18 | r606 | appointment | Physiotherapy session on 19 June at 7:15 am, parents must attend. → `{"kind": "appointment", "date": "2026-06-19", "time": "07:15"}` (said 2026-06-03) | ok (unusual: parents at a physiotherapy session) |
| 19 | r3435 | appointment | I have a dentist appointment on 21st Feb at 3 pm. → `{"kind": "appointment", "date": "2027-02-21", "time": "15:00"}` (said 2027-01-26) | ok |
| 20 | r1967 | dated_exam | Semester exam on December 25. → `{"kind": "exam", "date": "2028-12-25"}` (said 2028-09-03) | ok |
| 21 | r3327 | dated_exam | My semester exam is on 3 July. → `{"kind": "exam", "date": "2028-07-03"}` (said 2028-06-28) | ok |
| 22 | r1580 | dated_important_date | Lalitha's wedding anniversary on 28 December. → `{"kind": "important_date", "date": "2029-12-28"}` (said 2029-12-08) | ok |
| 23 | r1340 | dated_important_date | Rahul's wedding anniversary on 23rd May. → `{"kind": "important_date", "date": "2028-05-23"}` (said 2028-03-04) | ok |
| 24 | r231 | dated_shift | Night shift on 7th Mar. → `{"kind": "shift", "date": "2030-03-07"}` (said 2029-12-20) | ok |
| 25 | r2999 | dated_shift | I have night shift on 11 Jul. → `{"kind": "shift", "date": "2026-07-11"}` (said 2026-04-12) | ok |
| 26 | r3276 | dated_travel | I have a train to Chennai on Apr 26. → `{"kind": "travel", "date": "2029-04-26"}` (said 2029-01-18) | ok |
| 27 | r3043 | dated_travel | Flight to Delhi on 28th August. → `{"kind": "travel", "date": "2029-08-28"}` (said 2029-05-14) | ok |
| 28 | r3570 | deadline | Must send the documents to the bank before 22nd Oct. → `{"kind": "task", "date": "2029-10-22"}` (said 2029-09-26) | ok |
| 29 | r3785 | deadline | The last date to file the GST return is 30th Jan. → `{"kind": "task", "date": "2028-01-30"}` (said 2028-01-02) | ok |
| 30 | r2819 | deadline | Must file the GST return by 15 November at 9 am. → `{"kind": "task", "date": "2026-11-15", "time": "09:00"}` (said 2026-11-12) | ok |
| 31 | r3527 | deadline | Must book train tickets before 13th Sep. → `{"kind": "task", "date": "2027-09-13"}` (said 2027-08-19) | ok |
| 32 | r1033e | earlier sentence of a change | I have a team call on 30th March at 11 am. → `{"kind": "appointment", "date": "2026-03-30", "time": "11:00"}` (said 2026-03-22) | ok |
| 33 | r4172e | earlier sentence of a change | DTH recharge of ₹3400 due 9th Aug. → `{"kind": "bill", "date": "2026-08-09", "amount": 3400}` (said 2026-07-25) | ok (amount high for a DTH recharge) |
| 34 | r148e | earlier sentence of a change | Exam fee 1.5k due 16 Jun. → `{"kind": "bill", "date": "2027-06-16", "amount": 1500}` (said 2027-05-24) | ok |
| 35 | r3914e | earlier sentence of a change | Interview on 28 Dec at 10:45 am. → `{"kind": "appointment", "date": "2029-12-28", "time": "10:45"}` (said 2029-12-05) | ok |
| 36 | r1081e | earlier sentence of a change | ₹750 for society maintenance due December 26. → `{"kind": "bill", "date": "2029-12-26", "amount": 750}` (said 2029-12-06) | ok |
| 37 | r2774e | earlier sentence of a change | Plumber visit Oct 5 at 8:15 pm. → `{"kind": "appointment", "date": "2026-10-05", "time": "20:15"}` (said 2026-09-16) | ok |
| 38 | r612e | earlier sentence of a change | Property tax 22400 rs due September 10. → `{"kind": "bill", "date": "2029-09-10", "amount": 22400}` (said 2029-08-16) | ok |
| 39 | r1705e | earlier sentence of a change | My health insurance premium of Rs 42,100 is due on 13th February. → `{"kind": "bill", "date": "2027-02-13", "amount": 42100}` (said 2027-01-15) | ok |
| 40 | r417e | earlier sentence of a change | Rs 800 for newspaper due August 13. → `{"kind": "bill", "date": "2029-08-13", "amount": 800}` (said 2029-07-05) | ok |
| 41 | r2406e | earlier sentence of a change | I need to go for an eye check-up on 19 February at 8:30 am. → `{"kind": "appointment", "date": "2026-02-19", "time": "08:30"}` (said 2026-01-23) | ok |
| 42 | r595e | earlier sentence of a change | I have a doctor's visit on June 6 at 2.30 pm. → `{"kind": "appointment", "date": "2029-06-06", "time": "14:30"}` (said 2029-06-03) | ok |
| 43 | r4164e | earlier sentence of a change | Credit card bill of Rs. 2900 due April 4. → `{"kind": "bill", "date": "2028-04-04", "amount": 2900}` (said 2028-03-15) | ok |
| 44 | r2321e | earlier sentence of a change | Society meeting on May 10 at 12:30 pm. → `{"kind": "appointment", "date": "2029-05-10", "time": "12:30"}` (said 2029-04-18) | ok |
| 45 | r4663 | income | Rs. 22900 comes on the 1st of every month. → `{"kind": "income", "amount": 22900, "day_of_month": 1}` (said 2027-03-02) | ok |
| 46 | r4934 | income | Rent from tenant ₹16,800 due on the 5th of every month. → `{"kind": "income", "amount": 16800, "day_of_month": 5}` (said 2027-05-23) | ok |
| 47 | r4045 | keep_ready | I need to keep 1.6k cash ready to pay tailor's charges at pickup on 16th Oct. → `{"kind": "bill", "date": "2027-10-16", "amount": 1600}` (said 2027-10-05) | ok |
| 48 | r3818 | keep_ready | Keep 2400 rs cash ready to pay on Nov 12 for COD. → `{"kind": "bill", "date": "2029-11-12", "amount": 2400}` (said 2029-11-02) | ok |
| 49 | r3069 | note | Car insurance papers in glovebox. → `{"kind": "note"}` (said 2029-06-08) | ok |
| 50 | r1587 | note | Wi-Fi password on back of router. → `{"kind": "note"}` (said 2026-01-09) | ok |
| 51 | r2093 | owe_by_me | I must pay Deepa Rs 2,650 by 4th October. → `{"kind": "bill", "date": "2029-10-04", "amount": 2650}` (said 2029-09-11) | ok |
| 52 | r4456 | owe_by_me | Latha ko Rs. 2700 dena hai June 15 tak. → `{"kind": "bill", "date": "2026-06-15", "amount": 2700}` (said 2026-05-23) | ok |
| 53 | r3270 | plain_appointment | Dentist appointment on 17th November at 6 am. → `{"kind": "appointment", "date": "2028-11-17", "time": "06:00"}` (said 2028-11-07) | ok (6 am dentist: unrealistic time) |
| 54 | r3065 | plain_appointment | Dentist appointment on 30th Jan at 9:30 pm. → `{"kind": "appointment", "date": "2027-01-30", "time": "21:30"}` (said 2027-01-23) | ok (9:30 pm dentist: unrealistic time) |
| 55 | r3775 | plain_bill | My bike insurance of ₹15400 is due on 11th Jul. → `{"kind": "bill", "date": "2028-07-11", "amount": 15400}` (said 2028-07-01) | ok |
| 56 | r235 | plain_bill | The mess fee of ₹15600 is due on August 11. → `{"kind": "bill", "date": "2026-08-11", "amount": 15600}` (said 2026-07-28) | ok |
| 57 | r2854 | range | I will be on an offsite from 27 July to 3 August. → `{"kind": "appointment", "date": "2026-07-27", "end_date": "2026-08-03"}` (said 2026-07-19) | ok |
| 58 | r3677 | range | Sports meet from 17 to 20 March, gotta prepare. → `{"kind": "appointment", "date": "2027-03-17", "end_date": "2027-03-20"}` (said 2027-02-12) | ok |
| 59 | r2678 | range | Exams from 3 to 9 May, can't miss them. → `{"kind": "exam", "date": "2028-05-03", "end_date": "2028-05-09"}` (said 2028-03-09) | ok |
| 60 | r3875 | receivable | I will get a refund of 6.7k from the bank by 16 March. → `{"kind": "receivable", "date": "2028-03-16", "amount": 6700}` (said 2028-02-23) | ok |
| 61 | r1138 | receivable | I will receive a refund of ₹6800 from Flipkart by 24th Dec. → `{"kind": "receivable", "date": "2029-12-24", "amount": 6800}` (said 2029-12-17) | ok |
| 62 | r1014 | receivable | Nisha will return 17.8k to me on 12 January. → `{"kind": "receivable", "date": "2029-01-12", "amount": 17800}` (said 2029-01-08) | ok |
| 63 | r548 | repeat_daily | Telmisartan 40, every day, at 1 pm and 9 pm. → `{"kind": "medicine", "time": "13:00", "extra_times": ["21:00"], "every_day": true}` (said 2029-06-16) | ok |
| 64 | r3865 | repeat_daily | Feed the dog every morning at 11:30 am and 12:30 pm. → `{"kind": "routine", "time": "11:30", "extra_times": ["12:30"], "every_day": true}` (said 2028-04-22) | ok (says 'every morning' with a 12:30 pm time; target matches the values said) |
| 65 | r779 | repeat_daily | Amlodipine 5 daily at 1:45 pm. → `{"kind": "medicine", "time": "13:45", "every_day": true}` (said 2026-04-27) | ok |
| 66 | r3787 | repeat_daily | I will water the plants every day at 7:30 pm and 9 pm. → `{"kind": "routine", "time": "19:30", "extra_times": ["21:00"], "every_day": true}` (said 2027-03-07) | ok |
| 67 | r3561 | repeat_daily | Telmisartan 40, every morning at 10:15 am. → `{"kind": "medicine", "time": "10:15", "every_day": true}` (said 2026-01-12) | ok |
| 68 | r2198 | repeat_daily | Glimepiride 1 every morning at 6:15 am and 11:15 am. → `{"kind": "medicine", "time": "06:15", "extra_times": ["11:15"], "every_day": true}` (said 2028-07-21) | ok |
| 69 | r5079 | repeat_monthly | Home loan EMI ₹2,300, on the 7th of every month. → `{"kind": "bill", "amount": 2300, "day_of_month": 7}` (said 2027-01-04) | ok (low amount for a home loan EMI) |
| 70 | r4857 | repeat_monthly | I need to pay home loan EMI of Rs 24,700 on the 5th of every month. → `{"kind": "bill", "amount": 24700, "day_of_month": 5}` (said 2026-12-17) | ok |
| 71 | r2263 | repeat_weekday_range | I need to attend badminton coaching every Mon-Fri at 12:30 pm. → `{"kind": "routine", "time": "12:30", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}` (said 2028-12-23) | ok |
| 72 | r4174 | repeat_weekday_range | Swimming every Mon-Fri at 8 pm. → `{"kind": "routine", "time": "20:00", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}` (said 2026-03-26) | ok |
| 73 | r3050 | repeat_weekday_range | Abacus class every Monday to Saturday at 1:15 pm. → `{"kind": "routine", "time": "13:15", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]}` (said 2026-09-14) | ok |
| 74 | r1557 | repeat_weekdays | I go to gym every Sunday at 3.30 pm. → `{"kind": "routine", "time": "15:30", "weekdays": ["Sunday"]}` (said 2029-04-14) | ok |
| 75 | r3142 | repeat_weekdays | Swimming every Tuesday and Friday at 5 pm. → `{"kind": "routine", "time": "17:00", "weekdays": ["Tuesday", "Friday"]}` (said 2029-07-12) | ok |
| 76 | r597 | repeat_weekdays | abacus class every Thursday and Friday at 7.15 pm → `{"kind": "routine", "time": "19:15", "weekdays": ["Thursday", "Friday"]}` (said 2028-11-25) | ok |
| 77 | r378 | someone_comes | The water purifier technician comes to the house on Jul 16 at 7 am. → `{"kind": "appointment", "date": "2029-07-16", "time": "07:00"}` (said 2029-06-16) | ok |
| 78 | r2675 | someone_comes | The plumber comes to the house on 4th January at 6 pm. → `{"kind": "appointment", "date": "2029-01-04", "time": "18:00"}` (said 2028-12-13) | ok |
| 79 | tinc26 | template: income | Har mahine ki 5 tareekh ko Rs. 29500 rent from the tenant credit hoti hai. → `{"kind": "income", "amount": 29500, "day_of_month": 5}` (said 2028-01-14) | ok (Hinglish agreement: rent ... 'hoti hai') |
| 80 | tinc38 | template: income | I earn ₹11000 tuition income, it comes on the 28th of each month. → `{"kind": "income", "amount": 11000, "day_of_month": 28}` (said 2026-12-21) | ok |
| 81 | trep199 | template: repeat_monthly | Rent - Rs. 21600 - on the 1st of every month → `{"kind": "bill", "amount": 21600, "day_of_month": 1}` (said 2026-08-06) | ok |
| 82 | trep40 | template: repeat_monthly | Home loan EMI Rs 27,500 every month on the 1st, dont forget → `{"kind": "bill", "amount": 27500, "day_of_month": 1}` (said 2029-11-20) | ok |
| 83 | trep57 | template: repeat_monthly | SIP 24k, due on the 3rd of every month. → `{"kind": "bill", "amount": 24000, "day_of_month": 3}` (said 2029-06-20) | ok |
| 84 | r860 | update_cancelled | Doctor ki appointment cancelled hai. → `{"kind": "update", "action": "cancelled"}` (said 2028-03-13) | ok |
| 85 | r3407 | update_cancelled | The eye check-up called off today. → `{"kind": "update", "action": "cancelled"}` (said 2027-06-24) | ok |
| 86 | r3675 | update_changed_amount | Tuition fee corrected to 21.3k, same due date. → `{"kind": "update", "amount": 21300, "action": "changed"}` (said 2027-07-14) | ok |
| 87 | r1094 | update_changed_amount | The exam fee amount was corrected to ₹37,800, same due date. → `{"kind": "update", "amount": 37800, "action": "changed"}` (said 2027-09-19) | ok |
| 88 | r1505 | update_done | My haircut is done; paid the stylist in full. → `{"kind": "update", "action": "done"}` (said 2026-08-21) | ok (says both done and paid; 'done' fits) |
| 89 | r854 | update_done | The doctor visit is done today; no further payment required. → `{"kind": "update", "action": "done"}` (said 2027-09-04) | ok |
| 90 | r3832 | update_instead | The baby's vaccination is on 20 Mar instead. → `{"kind": "update", "date": "2026-03-20", "action": "moved"}` (said 2026-03-04) | ok |
| 91 | r1986 | update_instead | Music class is now on April 5 instead. → `{"kind": "update", "date": "2027-04-05", "action": "moved"}` (said 2027-03-19) | ok |
| 92 | r728 | update_moved_date | My haircut is now postponed to 4th Dec, same time. → `{"kind": "update", "date": "2026-12-04", "action": "moved"}` (said 2026-11-15) | ok |
| 93 | r2362 | update_moved_date | The health insurance premium payment is now postponed to May 14. → `{"kind": "update", "date": "2029-05-14", "action": "moved"}` (said 2029-04-11) | ok |
| 94 | r2369 | update_moved_time | My bank visit is now at 3:45 pm, same day. → `{"kind": "update", "time": "15:45", "action": "moved"}` (said 2027-12-31) | ok |
| 95 | r3577 | update_moved_time | Dentist appointment moved to 6:15 pm same day. → `{"kind": "update", "time": "18:15", "action": "moved"}` (said 2029-08-22) | ok |
| 96 | r2255 | update_paid | Paid the Mahalaxmi Wholesale in full today. → `{"kind": "update", "action": "paid"}` (said 2028-09-06) | ok |
| 97 | r808 | update_paid | I paid the Mahalaxmi Wholesale in full this morning. → `{"kind": "update", "action": "paid"}` (said 2027-12-24) | ok |
| 98 | r2564 | update_part_paid | Paid 3k of the Ganesh Stores today, the remaining amount later. → `{"kind": "update", "amount": 3000, "action": "part_paid"}` (said 2026-04-19) | ok |
| 99 | r2783 | update_part_paid | Paid Rs 5,200 of Annapurna Flour Mill today, rest later. → `{"kind": "update", "amount": 5200, "action": "part_paid"}` (said 2026-01-31) | ok |
