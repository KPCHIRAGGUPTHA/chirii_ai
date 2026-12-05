# S7 data: 20 examples for the owner to check (5 Dec)

Picked the same stratified way as the builder's 100, from different examples: 2 from each family (repeats, changes, money, events, dated items and notes, code-template sentences, and Hinglish answers to when / what time / how much), plus 2 more in proportion. For each one: is the target right for the sentence (reader), or is the answer right and complete for the question from the facts given (answers)? Write ok or what is wrong.

**Owner's check (5 Dec): 4 of 20 wrong (20%): #3, #12, #16, #18; the other 16 ok.**

## 1. money (owe_by_me, id r347)

- Said on: 2028-04-13
- Sentence: I must pay Nisha Iyer Rs 2,150 by 9th May.
- Target: `{"kind": "bill", "date": "2028-05-09", "amount": 2150}`
- Owner's verdict (5 Dec): ok

## 2. change (earlier sentence of a change, id r1045e)

- Said on: 2027-01-26
- Sentence: Blood test at the lab on 22nd February at 2:30 pm.
- Target: `{"kind": "appointment", "date": "2027-02-22", "time": "14:30"}`
- Owner's verdict (5 Dec): ok

## 3. answer: how much (asked about: bill, id a4585)

- Today: Monday 20 September 2027.
- Memory facts given to the model:

```
1. [Bill] You said: "Exam fee 35.4k due 4th October." | Current details: due Monday 4 October 2027; amount ₹37,800
```

- Question: Kitna exam fee kitne paise hoga?
- Answer: Exam fee will be ₹37,800.
- Owner's verdict (5 Dec): WRONG (owner): the sentence says 35.4k (₹35,400) but the value and the answer are ₹37,800. Builder's finding: the label was right; a later change ("The exam fee amount was corrected to ₹37,800, same due date") is not shown here, and the app's memory line quoted the old amount next to the new one without saying it changed. Fixed in the app (fact_line_v2 now strips a corrected amount and lists it under earlier values).

## 4. repeat (repeat_weekday_range, id r3774)

- Said on: 2028-12-30
- Sentence: Tuition every Mon-Fri at 3 pm.
- Target: `{"kind": "routine", "time": "15:00", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}`
- Owner's verdict (5 Dec): ok

## 5. answer: how much (asked about: bill, id a3919)

- Today: Saturday 28 July 2029.
- Memory facts given to the model:

```
1. [Bill] You said: "Mess fee Rs. 4300 due 7 August." | Current details: due Tuesday 7 August 2029; amount ₹4,300
```

- Question: kitna money mess fee pe due hai-kitne paise
- Answer: ₹4,300
- Owner's verdict (5 Dec): ok

## 6. money (receivable, id r1477)

- Said on: 2026-10-07
- Sentence: I will receive a refund of ₹11,000 from the bank by October 13.
- Target: `{"kind": "receivable", "date": "2026-10-13", "amount": 11000}`
- Owner's verdict (5 Dec): ok

## 7. event (appointment, id r2825)

- Said on: 2026-02-02
- Sentence: Parents have to attend at passport office on February 24 at 4:15 pm.
- Target: `{"kind": "appointment", "date": "2026-02-24", "time": "16:15"}`
- Owner's verdict (5 Dec): ok

## 8. template (template: income, id tinc42)

- Said on: 2029-07-05
- Sentence: FD interest money 3k comes on the 28th of each month.
- Target: `{"kind": "income", "amount": 3000, "day_of_month": 28}`
- Owner's verdict (5 Dec): ok

## 9. answer: what time (asked about: routine, id a2785)

- Today: Wednesday 11 April 2029.
- Memory facts given to the model:

```
1. [Routine] You said: "Music class every Monday, Wednesday and Sunday at 2 pm." | Current details: every Monday and Wednesday and Sunday; at 2:00 pm
```

- Question: kitne baje music class hoga?
- Answer: Music class hoga 2:00 pm.
- Owner's verdict (5 Dec): ok

## 10. dated or note (dated_important_date, id r1960)

- Said on: 2026-03-29
- Sentence: Nandini's birthday is on 25 May.
- Target: `{"kind": "important_date", "date": "2026-05-25"}`
- Owner's verdict (5 Dec): ok

## 11. template (template: repeat_monthly, id trep176)

- Said on: 2029-10-18
- Sentence: pay school van fee ₹3400 on the 25th of every month
- Target: `{"kind": "bill", "amount": 3400, "day_of_month": 25}`
- Owner's verdict (5 Dec): ok

## 12. repeat (repeat_daily, id r3381)

- Said on: 2029-05-29
- Sentence: Iron tablet har din 8:30 pm se lekar din ki baat karna hai.
- Target: `{"kind": "medicine", "time": "20:30", "every_day": true}`
- Owner's verdict (5 Dec): WRONG (owner): garbled Hinglish reader sentence.

## 13. event (deadline, id r2267)

- Said on: 2027-11-13
- Sentence: I must pay the advance for the hall by 27 November at 9 pm.
- Target: `{"kind": "task", "date": "2027-11-27", "time": "21:00"}`
- Owner's verdict (5 Dec): ok

## 14. change (earlier sentence of a change, id r3075e)

- Said on: 2029-09-26
- Sentence: I have a team call on 10th October at 6 am.
- Target: `{"kind": "appointment", "date": "2029-10-10", "time": "06:00"}`
- Owner's verdict (5 Dec): ok

## 15. dated or note (dated_travel, id r3298)

- Said on: 2027-05-22
- Sentence: Train to Chennai on Aug 25.
- Target: `{"kind": "travel", "date": "2027-08-25"}`
- Owner's verdict (5 Dec): ok

## 16. answer: what time (asked about: routine, id a1794)

- Today: Tuesday 27 February 2029.
- Memory facts given to the model:

```
1. [Routine] You said: "Every Monday to Saturday 12:30 pm gym karna hai." | Current details: every Monday and Tuesday and Wednesday and Thursday and Friday and Saturday; at 12:30 pm
```

- Question: Gym karna hai kitne baje?
- Answer: Gym karna hai kitne baje? 12:30 pm.
- Owner's verdict (5 Dec): WRONG (owner): the answer repeats the question.

## 17. change (update_moved_date, id r448)

- Said on: 2028-06-16
- Sentence: The milk bill is now on 13 Jul (postponed).
- Target: `{"kind": "update", "date": "2028-07-13", "action": "moved"}`
- Owner's verdict (5 Dec): ok

## 18. answer: when (asked about: travel, id a2941)

- Today: Monday 31 January 2028.
- Memory facts given to the model:

```
1. [Travel] You said: "I have a bus to Pune on 13th Apr." | Current details: on Thursday 13 April 2028
```

- Question: Ise kis tarike pe 13th Apr kab tak baat thi?
- Answer: You said you had a bus to Pune on Thursday 13 April 2028.
- Owner's verdict (5 Dec): WRONG (owner): garbled question.

## 19. answer: when (asked about: important_date, id a2835)

- Today: Tuesday 4 December 2029.
- Memory facts given to the model:

```
1. [Important date] You said: "Aunt and uncle visiting from 12 to 15 December." | Current details: on Wednesday 12 December 2029 to Saturday 15 December 2029
```

- Question: Aunt and uncle visiting kab, kis din, kab tak?
- Answer: Aunt and uncle are visiting on Wednesday 12 December 2029 to Saturday 15 December 2029.
- Owner's verdict (5 Dec): ok

## 20. change (update_instead, id r2138)

- Said on: 2027-08-28
- Sentence: The doctor visit is now on 1st September, instead of the earlier date.
- Target: `{"kind": "update", "date": "2027-09-01", "action": "moved"}`
- Owner's verdict (5 Dec): ok
