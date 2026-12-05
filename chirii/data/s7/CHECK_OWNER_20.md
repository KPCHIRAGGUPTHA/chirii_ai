# S7 data: 20 examples for the owner to check, round 2 (5 Dec)

From the data that would be trained now (reader + replay; no Hinglish answers this round), drawn the same stratified way: at least 2 from each family. None is in the builder's round-2 100 or in either round-1 sample. For each: is the target right for the sentence? Write ok or what is wrong.

## 1. money (keep_ready, hi, id r214)

- Said on: 2028-03-31
- Sentence: 2nd April se tailor ki charges pickup mein 2.7k dena hai.
- Target: `{"kind": "bill", "date": "2028-04-02", "amount": 2700}`
- Your verdict: 

## 2. template (template: repeat_monthly, in, id trep50)

- Said on: 2029-07-05
- Sentence: Remember: school van fee Rs 2,350 on the 25th of each month.
- Target: `{"kind": "bill", "amount": 2350, "day_of_month": 25}`
- Your verdict: 

## 3. repeat (repeat_daily, in, id r1895)

- Said on: 2027-08-04
- Sentence: iron tablet daily at 2:30 pm and 5:30 pm.
- Target: `{"kind": "medicine", "time": "14:30", "extra_times": ["17:30"], "every_day": true}`
- Your verdict: 

## 4. event (deadline, in, id r1850)

- Said on: 2028-10-30
- Sentence: Must apply for the leave by Nov 21 at 5:15 pm.
- Target: `{"kind": "task", "date": "2028-11-21", "time": "17:15"}`
- Your verdict: 

## 5. dated or note (dated_exam, in, id r2953)

- Said on: 2027-04-07
- Sentence: Semester exam on 16 Apr.
- Target: `{"kind": "exam", "date": "2027-04-16"}`
- Your verdict: 

## 6. change (earlier sentence of a change, in, id r2105e)

- Said on: 2027-01-17
- Sentence: I have a dentist appointment on 16 February at 3:30 pm.
- Target: `{"kind": "appointment", "date": "2027-02-16", "time": "15:30"}`
- Your verdict: 

## 7. event (appointment, in, id r864)

- Said on: 2029-02-19
- Sentence: Eye check-up on March 29 at 6:30 am, parents must attend.
- Target: `{"kind": "appointment", "date": "2029-03-29", "time": "06:30"}`
- Your verdict: 

## 8. change (update_instead, in, id r2987)

- Said on: 2026-02-21
- Sentence: The plumber visit is now on Mar 11 instead, same time.
- Target: `{"kind": "update", "date": "2026-03-11", "action": "moved"}`
- Your verdict: 

## 9. repeat (repeat_daily, hi, id r56)

- Said on: 2026-07-17
- Sentence: Vitamin D3 roz 1:15 pm aur 9:45 pm lene hain.
- Target: `{"kind": "medicine", "time": "13:15", "extra_times": ["21:45"], "every_day": true}`
- Your verdict: 

## 10. repeat (repeat_weekdays, en, id r3842)

- Said on: 2029-05-25
- Sentence: I attend yoga class every Wednesday and Friday at 12 pm.
- Target: `{"kind": "routine", "time": "12:00", "weekdays": ["Wednesday", "Friday"]}`
- Your verdict: 

## 11. money (receivable, in, id r1699)

- Said on: 2027-12-07
- Sentence: Pradeep Iyer will return Rs 9,800 on Dec 27.
- Target: `{"kind": "receivable", "date": "2027-12-27", "amount": 9800}`
- Your verdict: 

## 12. change (update_done, in, id r4127)

- Said on: 2027-07-31
- Sentence: The electrician visit is done, bill paid.
- Target: `{"kind": "update", "action": "done"}`
- Your verdict: 

## 13. change (update_done, en, id r2345)

- Said on: 2027-12-12
- Sentence: My car service is completed today.
- Target: `{"kind": "update", "action": "done"}`
- Your verdict: 

## 14. change (earlier sentence of a change, in, id r318e)

- Said on: 2026-07-27
- Sentence: I need to take the baby for vaccination on September 2 at 9:45 am.
- Target: `{"kind": "appointment", "date": "2026-09-02", "time": "09:45"}`
- Your verdict: 

## 15. event (someone_comes, en, id r1233)

- Said on: 2028-02-16
- Sentence: The courier comes to the house on 20th Mar at 4 pm.
- Target: `{"kind": "appointment", "date": "2028-03-20", "time": "16:00"}`
- Your verdict: 

## 16. change (update_changed_amount, in, id r506)

- Said on: 2028-06-17
- Sentence: The gas cylinder amount was corrected to Rs 1,650, same due date.
- Target: `{"kind": "update", "amount": 1650, "action": "changed"}`
- Your verdict: 

## 17. change (update_part_paid, en, id r1298)

- Said on: 2027-10-26
- Sentence: Paid ₹12200 of the Mahalaxmi Wholesale today, the rest later.
- Target: `{"kind": "update", "amount": 12200, "action": "part_paid"}`
- Your verdict: 

## 18. template (template: income, en, id tinc70)

- Said on: 2028-03-06
- Sentence: I receive Rs 32,000 as consulting fee on the 1st of each month.
- Target: `{"kind": "income", "amount": 32000, "day_of_month": 1}`
- Your verdict: 

## 19. dated or note (dated_important_date, en, id r153)

- Said on: 2028-03-04
- Sentence: Mohan's birthday is on 8th May.
- Target: `{"kind": "important_date", "date": "2028-05-08"}`
- Your verdict: 

## 20. repeat (range, en, id r653)

- Said on: 2029-01-20
- Sentence: I will be on an offsite from 24 to 31 January.
- Target: `{"kind": "appointment", "date": "2029-01-24", "end_date": "2029-01-31"}`
- Your verdict: 
