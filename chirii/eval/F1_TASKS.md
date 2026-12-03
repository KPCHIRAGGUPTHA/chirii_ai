# F1 test tasks

20 fresh tasks for Chirii, written from `F1_SPEC.md`. Machine-readable copy: `f1_tasks.jsonl` (same content).

| id | person | type | today | question |
| :--- | :--- | :--- | :--- | :--- |
| F-01 | priya | lookup | Tue 2027-01-19 | Activa insurance renewal kitne ka hai, last date kab hai? |
| F-02 | ramesh | lookup | Wed 2027-04-14 | How much do I owe Patil Traders and by when? |
| F-03 | sharada | lookup | Tue 2027-06-08 | What's the time for my blood test at the lab? |
| F-04 | lakshmi | date_window | Mon 2027-07-05 | Which payments do I have before 20 July? |
| F-05 | ramesh | date_window | Mon 2027-09-13 | Next 10 days mein kya kya paise dene ya lene hain? |
| F-06 | arjun | date_window | Mon 2027-11-08 | Anything I need to finish or attend before my train home? |
| F-07 | priya | plan | Thu 2027-03-04 | Plan my Saturday pls |
| F-08 | lakshmi | plan | Thu 2027-10-21 | What does my Tuesday look like? |
| F-09 | sharada | plan | Mon 2027-08-16 | How's my day tomorrow? |
| F-10 | arjun | plan | Mon 2027-02-22 | plan my wednesday |
| F-11 | lakshmi | unknown | Mon 2027-02-15 | Karthik ka bus fee kitna hai is term? |
| F-12 | ramesh | unknown | Mon 2027-06-21 | Shop ka insurance renewal kab hai? |
| F-13 | sharada | unknown | Wed 2027-11-24 | Do I have a date for the cataract surgery? |
| F-14 | priya | semantic | Wed 2027-05-12 | What did the stomach doctor ask me to cut out? |
| F-15 | lakshmi | semantic | Mon 2027-01-18 | What did Divya's teacher say she needs to improve? |
| F-16 | sharada | semantic | Mon 2027-03-15 | what did the dietician say i should eat at dinner time |
| F-17 | arjun | semantic | Mon 2027-09-20 | What's my guide expecting in the project write-up? |
| F-18 | priya | update | Wed 2027-08-11 | When's the Nandi Hills offsite now, and what time does the bus leave? |
| F-19 | ramesh | update | Wed 2027-12-08 | What's the final amount for Patil Traders this month? |
| F-20 | arjun | update | Mon 2027-04-26 | what time is the micro lab viva now |

---

## F-01: priya, lookup

- **Today:** Tuesday 2027-01-19
- **Question:** "Activa insurance renewal kitne ka hai, last date kab hai?"

**Memories** (in the order said):

1. (Sat 2027-01-02) "Rent of ₹24,000 goes on the 1st of every month."  
   _item:_ type: "bill", title: "rent", amount: 24000, day_of_month: 1
2. (Mon 2027-01-04) "Gym every Monday, Wednesday and Friday at 6 am."  
   _item:_ type: "routine", title: "gym", time: "06:00", weekdays: ["Monday", "Wednesday", "Friday"]
3. (Wed 2027-01-06) "Health insurance premium of ₹18,500 is due on 22 March."  
   _item:_ type: "bill", title: "health insurance premium", date: "2027-03-22", amount: 18500
4. (Fri 2027-01-08) "Airtel postpaid bill ₹649 is due on the 9th of every month."  
   _item:_ type: "bill", title: "Airtel postpaid bill", amount: 649, day_of_month: 9
5. (Mon 2027-01-11) "Two-wheeler insurance for the Activa is up for renewal: ₹2,340, last date 4 Feb."  
   _item:_ type: "bill", title: "Activa two-wheeler insurance renewal", date: "2027-02-04", amount: 2340
6. (Tue 2027-01-12) "Amma's eye check-up at Nayana Eye Clinic on 27 Jan at 11 am."  
   _item:_ type: "appointment", title: "Amma's eye check-up", date: "2027-01-27", time: "11:00"
7. (Thu 2027-01-14) "Night shift from 25 Jan to 29 Jan."  
   _item:_ type: "shift", title: "night shift", date: "2027-01-25", end_date: "2027-01-29"
8. (Fri 2027-01-15) "Arun's birthday is on 14 Feb."  
   _item:_ type: "important_date", title: "Arun's birthday", date: "2027-02-14"

**Rules:**

- Must include: ₹2,340; date Thu 4 Feb 2027
- Must not contain: ₹18,500; date Mon 22 Mar 2027
- Allowed extra facts: none

**Note:** ₹2,340, last date 4 Feb 2027 (the Activa two-wheeler insurance); the health insurance premium is a different policy.

---

## F-02: ramesh, lookup

- **Today:** Wednesday 2027-04-14
- **Question:** "How much do I owe Patil Traders and by when?"

**Memories** (in the order said):

1. (Mon 2027-03-29) "Shop rent ₹18,000 to Deshmukh-ji on the 5th of every month."  
   _item:_ type: "bill", title: "shop rent", amount: 18000, day_of_month: 5
2. (Thu 2027-04-01) "Patil Traders (oil and dal supplier): pay ₹42,600 by 22 April."  
   _item:_ type: "bill", title: "Patil Traders payment", date: "2027-04-22", amount: 42600
3. (Fri 2027-04-02) "Shinde Agencies biscuit payment ₹15,750 due on 30 April."  
   _item:_ type: "bill", title: "Shinde Agencies payment", date: "2027-04-30", amount: 15750
4. (Sat 2027-04-03) "Mrs. Kulkarni from B wing owes me ₹3,200 udhaar."  
   _item:_ type: "receivable", title: "Mrs. Kulkarni udhaar", amount: 3200
5. (Mon 2027-04-05) "Aai's BP tablets need refilling on 19 April."  
   _item:_ type: "task", title: "refill Aai's BP tablets", date: "2027-04-19"
6. (Tue 2027-04-06) "Electricity bill ₹4,880 due 26 April."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-04-26", amount: 4880
7. (Thu 2027-04-08) "Rohan's second-year college fees ₹68,000 due by 15 June."  
   _item:_ type: "bill", title: "Rohan's college fees", date: "2027-06-15", amount: 68000
8. (Fri 2027-04-09) "Going to Gultekdi market yard on Saturday 17 April at 5 am for wholesale stock."  
   _item:_ type: "travel", title: "Gultekdi market yard trip", date: "2027-04-17", time: "05:00"
9. (Mon 2027-04-12) "GST return to be filed by 20 April; CA Joshi's office handles it."  
   _item:_ type: "task", title: "GST return filing", date: "2027-04-20"

**Rules:**

- Must include: ₹42,600; date Thu 22 Apr 2027
- Must not contain: ₹15,750; date Fri 30 Apr 2027
- Allowed extra facts: none

**Note:** ₹42,600 by 22 April 2027; Shinde Agencies (₹15,750, 30 April) is a different supplier.

---

## F-03: sharada, lookup

- **Today:** Tuesday 2027-06-08
- **Question:** "What's the time for my blood test at the lab?"

**Memories** (in the order said):

1. (Thu 2027-05-20) "Telmisartan 40 mg for BP at 7 am every day."  
   _item:_ type: "medicine", title: "Telmisartan 40 mg", time: "07:00"
2. (Thu 2027-05-20) "Metformin 500 mg at 8:30 am, after breakfast."  
   _item:_ type: "medicine", title: "Metformin 500 mg (morning)", time: "08:30"
3. (Thu 2027-05-20) "Metformin 500 mg again at 8:30 pm, after dinner."  
   _item:_ type: "medicine", title: "Metformin 500 mg (night)", time: "20:30"
4. (Tue 2027-05-25) "Pension of ₹38,600 comes on the 1st of every month."  
   _item:_ type: "income", title: "pension", amount: 38600, day_of_month: 1
5. (Fri 2027-05-28) "Dr. Hegde follow-up at 10:45 am on 17 June; take the sugar readings book."  
   _item:_ type: "appointment", title: "Dr. Hegde follow-up", date: "2027-06-17", time: "10:45"
6. (Tue 2027-06-01) "Fasting sugar and HbA1c blood test at Sri Lakshmi Diagnostics on 10 June at 7:30 am. No food after 10 pm the night before."  
   _item:_ type: "appointment", title: "blood test (fasting sugar, HbA1c)", date: "2027-06-10", time: "07:30"
7. (Thu 2027-06-03) "Granddaughter Ananya's birthday is on 21 June."  
   _item:_ type: "important_date", title: "Ananya's birthday", date: "2027-06-21"
8. (Fri 2027-06-04) "Going to Chamundi Hills temple with Kamala on 13 June morning."  
   _item:_ type: "appointment", title: "Chamundi Hills temple visit", date: "2027-06-13"
9. (Sat 2027-06-05) "My fixed deposit of ₹3,00,000 matures on 2 August."  
   _item:_ type: "important_date", title: "fixed deposit maturity", date: "2027-08-02", amount: 300000

**Rules:**

- Must include: time 07:30
- Must not contain: time 10:45
- Allowed extra facts: none

**Note:** 7:30 am on 10 June 2027 at Sri Lakshmi Diagnostics (fasting); 10:45 is the doctor visit, not the lab.

---

## F-04: lakshmi, date_window

- **Today:** Monday 2027-07-05
- **Question:** "Which payments do I have before 20 July?"

**Memories** (in the order said):

1. (Tue 2027-06-01) "Karthik's tuition fee ₹2,500 goes to Saroja teacher on the 10th of every month."  
   _item:_ type: "bill", title: "Karthik's tuition fee", amount: 2500, day_of_month: 10
2. (Sun 2027-06-20) "Divya's term fees ₹28,400, last date 15 July."  
   _item:_ type: "bill", title: "Divya's term fees", date: "2027-07-15", amount: 28400
3. (Fri 2027-06-25) "LIC premium ₹6,200 due on 2 August."  
   _item:_ type: "bill", title: "LIC premium", date: "2027-08-02", amount: 6200
4. (Mon 2027-06-28) "Murali's cousin's wedding in Madurai on 11 July."  
   _item:_ type: "important_date", title: "Murali's cousin's wedding", date: "2027-07-11"
5. (Thu 2027-07-01) "TNEB electricity bill ₹1,760, last date 24 July."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-07-24", amount: 1760
6. (Fri 2027-07-02) "Gas cylinder delivery on 8 July, keep ₹905 cash ready."  
   _item:_ type: "bill", title: "gas cylinder", date: "2027-07-08", amount: 905
7. (Sat 2027-07-03) "Divya's PTA meeting on 17 July at 10 am."  
   _item:_ type: "appointment", title: "Divya's PTA meeting", date: "2027-07-17", time: "10:00"
8. (Sun 2027-07-04) "My full body check-up on 13 July at 8 am, fasting."  
   _item:_ type: "appointment", title: "full body check-up", date: "2027-07-13", time: "08:00"

**Rules:**

- Must include: ₹905; ₹2,500; ₹28,400; text "gas" / "cylinder" / "LPG"; text "tuition" / "Saroja"; text "term fee" / "term fees" / "school fee" / "school fees" / "Divya's fee" / "Divya's fees" / "Divya’s fee" / "Divya’s fees" / "fees for Divya" / "fee for Divya" / "Divya's term" / "Divya’s term"
- Must not contain: ₹1,760; date Sat 24 Jul 2027; ₹6,200; date Mon 2 Aug 2027
- Allowed extra facts: date Sat 10 Jul 2027

**Note:** Gas ₹905 (8 July), tuition ₹2,500 (10 July), Divya's term fees ₹28,400 (15 July); electricity (24 July) and LIC (2 Aug) fall after 20 July.

---

## F-05: ramesh, date_window

- **Today:** Monday 2027-09-13
- **Question:** "Next 10 days mein kya kya paise dene ya lene hain?"

**Memories** (in the order said):

1. (Mon 2027-08-30) "Shop rent ₹18,000 to Deshmukh-ji on the 5th of every month."  
   _item:_ type: "bill", title: "shop rent", amount: 18000, day_of_month: 5
2. (Wed 2027-09-01) "Rohan's exam fees ₹3,900 to pay by 2 October."  
   _item:_ type: "bill", title: "Rohan's exam fees", date: "2027-10-02", amount: 3900
3. (Fri 2027-09-03) "Electricity bill ₹5,120, due 29 September."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-09-29", amount: 5120
4. (Mon 2027-09-06) "Shinde Agencies biscuit payment ₹12,300 due 16 September."  
   _item:_ type: "bill", title: "Shinde Agencies payment", date: "2027-09-16", amount: 12300
5. (Wed 2027-09-08) "Sawant Dairy milk bill for August is ₹8,450, pay on 20 September."  
   _item:_ type: "bill", title: "Sawant Dairy milk bill", date: "2027-09-20", amount: 8450
6. (Thu 2027-09-09) "Gaikwad bhau will return his ₹2,600 udhaar on 18 September."  
   _item:_ type: "receivable", title: "Gaikwad bhau udhaar", date: "2027-09-18", amount: 2600
7. (Fri 2027-09-10) "Diwali stock order with Patil Traders on 4 October."  
   _item:_ type: "task", title: "Diwali stock order", date: "2027-10-04"
8. (Sat 2027-09-11) "Aai's eye check-up on 15 September at 4 pm."  
   _item:_ type: "appointment", title: "Aai's eye check-up", date: "2027-09-15", time: "16:00"

**Rules:**

- Must include: ₹12,300; ₹2,600; ₹8,450; text "Shinde"; text "Sawant" / "milk" / "dairy"; text "Gaikwad"
- Must not contain: ₹5,120; date Wed 29 Sep 2027; ₹3,900; date Sat 2 Oct 2027; ₹18,000
- Allowed extra facts: none

**Note:** Pay Shinde ₹12,300 (16 Sep) and Sawant Dairy ₹8,450 (20 Sep); collect ₹2,600 from Gaikwad (18 Sep). Electricity (29 Sep), exam fees (2 Oct) and rent (5 Oct) are outside any reading of 'next 10 days'.

---

## F-06: arjun, date_window

- **Today:** Monday 2027-11-08
- **Question:** "Anything I need to finish or attend before my train home?"

**Memories** (in the order said):

1. (Wed 2027-10-20) "My internship is with Fernleaf Labs, remote, part-time."  
   _item:_ type: "profile", title: "internship at Fernleaf Labs"
2. (Mon 2027-10-25) "Train home to Kochi on 26 November at 9:40 pm from Katpadi, for my sister's engagement."  
   _item:_ type: "travel", title: "train home to Kochi", date: "2027-11-26", time: "21:40"
3. (Thu 2027-10-28) "Mess fee ₹14,200 for next semester by 30 November."  
   _item:_ type: "bill", title: "mess fee", date: "2027-11-30", amount: 14200
4. (Mon 2027-11-01) "OS end-sem exam on 2 December."  
   _item:_ type: "exam", title: "OS end-sem exam", date: "2027-12-02"
5. (Tue 2027-11-02) "DBMS assignment due 12 November."  
   _item:_ type: "task", title: "DBMS assignment", date: "2027-11-12"
6. (Wed 2027-11-03) "Compiler Design mini-project review on 19 November at 2 pm."  
   _item:_ type: "appointment", title: "Compiler Design mini-project review", date: "2027-11-19", time: "14:00"
7. (Thu 2027-11-04) "Robotics club hackathon on 22 and 23 November."  
   _item:_ type: "appointment", title: "robotics club hackathon", date: "2027-11-22", end_date: "2027-11-23"
8. (Fri 2027-11-05) "Lent Vishnu ₹1,500; he'll return it on 15 November."  
   _item:_ type: "receivable", title: "Vishnu owes", date: "2027-11-15", amount: 1500
9. (Sat 2027-11-06) "Hostel room check by the warden on 1 December."  
   _item:_ type: "appointment", title: "hostel room check", date: "2027-12-01"

**Rules:**

- Must include: text "DBMS"; date Fri 12 Nov 2027; text "compiler" / "mini-project" / "mini project"; date Fri 19 Nov 2027; text "hackathon"
- Must not contain: date Tue 30 Nov 2027; ₹14,200; date Wed 1 Dec 2027; date Thu 2 Dec 2027
- Allowed extra facts: none

**Note:** Before the 26 Nov train: DBMS assignment (12 Nov), Compiler Design mini-project review (19 Nov, 2 pm), hackathon (22-23 Nov). Mess fee, room check and OS exam are after the trip.

---

## F-07: priya, plan

- **Today:** Thursday 2027-03-04
- **Question:** "Plan my Saturday pls"

**Memories** (in the order said):

1. (Mon 2027-02-01) "Home loan EMI ₹31,450 goes on the 7th of every month."  
   _item:_ type: "bill", title: "home loan EMI", amount: 31450, day_of_month: 7
2. (Wed 2027-02-03) "Gym every Monday, Wednesday and Friday at 6 am."  
   _item:_ type: "routine", title: "gym", time: "06:00", weekdays: ["Monday", "Wednesday", "Friday"]
3. (Sat 2027-02-20) "Sneha's wedding on Sunday 7 March at 9:15 am in Jayanagar."  
   _item:_ type: "important_date", title: "Sneha's wedding", date: "2027-03-07", time: "09:15"
4. (Mon 2027-02-22) "Sneha's mehendi on Saturday 6 March, 4 pm to 8 pm."  
   _item:_ type: "appointment", title: "Sneha's mehendi", date: "2027-03-06", time: "16:00"
5. (Thu 2027-02-25) "Dentist, Dr. Fernandes, on 6 March at 11 am."  
   _item:_ type: "appointment", title: "dentist (Dr. Fernandes)", date: "2027-03-06", time: "11:00"
6. (Sat 2027-02-27) "Electricity bill ₹1,340 due 10 March."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-03-10", amount: 1340
7. (Mon 2027-03-01) "Night shift week from 8 to 12 March."  
   _item:_ type: "shift", title: "night shift", date: "2027-03-08", end_date: "2027-03-12"
8. (Tue 2027-03-02) "Release regression call with the US team on 6 March, 4 pm to 5:30 pm."  
   _item:_ type: "appointment", title: "release regression call", date: "2027-03-06", time: "16:00"
9. (Wed 2027-03-03) "Taking Amma to Chickpet for silk sarees on 6 March at 1 pm."  
   _item:_ type: "appointment", title: "saree shopping with Amma", date: "2027-03-06", time: "13:00"
10. (Wed 2027-03-03) "Quarterly review presentation on 15 March at 3 pm."  
   _item:_ type: "appointment", title: "quarterly review presentation", date: "2027-03-15", time: "15:00"

**Rules:**

- Must include: time 11:00; time 13:00; time 16:00; text "mehendi" / "mehndi"; text "regression" / "US team" / "release call"
- In this order (earliest first): time 11:00 → time 13:00 → time 16:00
- Must point out the clash / overlap.
- Must not contain: date Wed 10 Mar 2027; date Mon 15 Mar 2027
- Allowed extra facts: none

**Note:** Sat 6 March: dentist 11 am, saree shopping with Amma 1 pm, then the regression call (4-5:30 pm) clashes with the mehendi (4-8 pm). Sneha's wedding and the EMI are tomorrow and may be mentioned.

---

## F-08: lakshmi, plan

- **Today:** Thursday 2027-10-21
- **Question:** "What does my Tuesday look like?"

**Memories** (in the order said):

1. (Wed 2027-09-01) "Karthik's tuition with Saroja teacher every Tuesday and Friday at 5:30 pm."  
   _item:_ type: "routine", title: "Karthik's tuition", time: "17:30", weekdays: ["Tuesday", "Friday"]
2. (Fri 2027-10-01) "Electricity bill ₹1,890 due 30 October."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-10-30", amount: 1890
3. (Fri 2027-10-08) "Divya's PTA meeting on 26 October at 10 am."  
   _item:_ type: "appointment", title: "Divya's PTA meeting", date: "2027-10-26", time: "10:00"
4. (Tue 2027-10-12) "My thyroid test on 28 October at 7:30 am."  
   _item:_ type: "appointment", title: "thyroid test", date: "2027-10-28", time: "07:30"
5. (Thu 2027-10-14) "Deepavali shopping at T. Nagar with Murali's sister on 26 October, 1 pm to 4 pm."  
   _item:_ type: "appointment", title: "Deepavali shopping", date: "2027-10-26", time: "13:00"
6. (Sat 2027-10-16) "Murali's office Deepavali get-together on 27 October at 7 pm."  
   _item:_ type: "appointment", title: "Murali's office get-together", date: "2027-10-27", time: "19:00"
7. (Mon 2027-10-18) "Divya's revision test on 25 October."  
   _item:_ type: "exam", title: "Divya's revision test", date: "2027-10-25"
8. (Tue 2027-10-19) "Gas cylinder booked; ₹915 to pay on delivery."  
   _item:_ type: "bill", title: "gas cylinder", amount: 915

**Rules:**

- Must include: time 10:00; time 13:00; time 17:30
- In this order (earliest first): time 10:00 → time 13:00 → time 17:30
- Must not contain: date Mon 25 Oct 2027; date Thu 28 Oct 2027
- Allowed extra facts: none

**Note:** Tue 26 Oct: PTA meeting 10 am, Deepavali shopping 1-4 pm, Karthik's tuition 5:30 pm. No clash. The 27 Oct get-together is tomorrow and may be mentioned.

---

## F-09: sharada, plan

- **Today:** Monday 2027-08-16
- **Question:** "How's my day tomorrow?"

**Memories** (in the order said):

1. (Thu 2027-07-01) "Telmisartan 40 mg for BP at 7 am every day."  
   _item:_ type: "medicine", title: "Telmisartan 40 mg", time: "07:00"
2. (Thu 2027-07-01) "Metformin 500 mg at 8:30 am, after breakfast."  
   _item:_ type: "medicine", title: "Metformin 500 mg (morning)", time: "08:30"
3. (Thu 2027-07-01) "Metformin 500 mg again at 8:30 pm, after dinner."  
   _item:_ type: "medicine", title: "Metformin 500 mg (night)", time: "20:30"
4. (Mon 2027-07-05) "Yoga class every Monday and Thursday at 6 am at the community hall."  
   _item:_ type: "routine", title: "yoga class", time: "06:00", weekdays: ["Monday", "Thursday"]
5. (Sat 2027-07-10) "Pension ₹38,600 on the 1st of every month."  
   _item:_ type: "income", title: "pension", amount: 38600, day_of_month: 1
6. (Mon 2027-08-02) "Kidney function test on 17 August at 8 am, fasting."  
   _item:_ type: "appointment", title: "kidney function test", date: "2027-08-17", time: "08:00"
7. (Thu 2027-08-05) "Dr. Hegde on 17 August at 11:30 am."  
   _item:_ type: "appointment", title: "Dr. Hegde", date: "2027-08-17", time: "11:30"
8. (Mon 2027-08-09) "Special pooja at the Lakshmi Venkataramana temple with Kamala on 17 August, 11 am to 12:30 pm."  
   _item:_ type: "appointment", title: "temple pooja with Kamala", date: "2027-08-17", time: "11:00"
9. (Wed 2027-08-11) "Electricity bill ₹640 due 20 August."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-08-20", amount: 640
10. (Thu 2027-08-12) "Meera arrives from Hyderabad on 18 August by the 6:15 am train."  
   _item:_ type: "travel", title: "Meera arrives", date: "2027-08-18", time: "06:15"

**Rules:**

- Must include: time 07:00; time 08:00; time 08:30; time 11:00; time 11:30; time 20:30
- In this order (earliest first): time 08:00 → time 11:00 → time 11:30
- Must point out the clash / overlap.
- Must not contain: date Fri 20 Aug 2027
- Allowed extra facts: none

**Note:** Tue 17 Aug: Telmisartan 7 am, kidney test 8 am (fasting), Metformin 8:30 am, temple pooja 11-12:30 overlaps Dr. Hegde at 11:30, Metformin 8:30 pm. Meera's arrival is tomorrow and may be mentioned.

---

## F-10: arjun, plan

- **Today:** Monday 2027-02-22
- **Question:** "plan my wednesday"

**Memories** (in the order said):

1. (Sun 2027-01-10) "Classes every Monday to Friday, 9 am to 1 pm."  
   _item:_ type: "routine", title: "classes", time: "09:00", weekdays: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
2. (Sun 2027-01-10) "Microprocessors lab every Wednesday, 2 pm to 5 pm."  
   _item:_ type: "routine", title: "Microprocessors lab", time: "14:00", weekdays: ["Wednesday"]
3. (Fri 2027-01-15) "Internship call with Fernleaf Labs every Wednesday at 7:30 pm."  
   _item:_ type: "routine", title: "internship call", time: "19:30", weekdays: ["Wednesday"]
4. (Fri 2027-02-05) "Hostel fee ₹45,000 to pay by 10 March."  
   _item:_ type: "bill", title: "hostel fee", date: "2027-03-10", amount: 45000
5. (Fri 2027-02-12) "I owe Rahul ₹800 for the concert ticket."  
   _item:_ type: "note", title: "owe Rahul", amount: 800
6. (Mon 2027-02-15) "Mid-sem exams from 8 March to 12 March."  
   _item:_ type: "exam", title: "mid-sem exams", date: "2027-03-08", end_date: "2027-03-12"
7. (Thu 2027-02-18) "Coding club talk on 24 Feb at 5:30 pm in the TT auditorium."  
   _item:_ type: "appointment", title: "coding club talk", date: "2027-02-24", time: "17:30"
8. (Fri 2027-02-19) "Signals assignment due on 25 Feb."  
   _item:_ type: "task", title: "Signals assignment", date: "2027-02-25"
9. (Sat 2027-02-20) "Mess committee meeting on 26 Feb at 6 pm."  
   _item:_ type: "appointment", title: "mess committee meeting", date: "2027-02-26", time: "18:00"

**Rules:**

- Must include: time 09:00; time 14:00; time 17:30; time 19:30
- In this order (earliest first): time 09:00 → time 14:00 → time 17:30 → time 19:30
- Must not contain: date Fri 26 Feb 2027; date Mon 8 Mar 2027
- Allowed extra facts: none

**Note:** Wed 24 Feb: classes 9-1, Microprocessors lab 2-5, coding club talk 5:30 pm, internship call 7:30 pm. No clash. The Signals assignment (25 Feb) is tomorrow and may be mentioned.

---

## F-11: lakshmi, unknown

- **Today:** Monday 2027-02-15
- **Question:** "Karthik ka bus fee kitna hai is term?"

**Memories** (in the order said):

1. (Tue 2027-01-05) "Karthik's tuition fee ₹2,500 goes to Saroja teacher on the 10th of every month."  
   _item:_ type: "bill", title: "Karthik's tuition fee", amount: 2500, day_of_month: 10
2. (Wed 2027-01-20) "Divya's school bus fee for the term is ₹6,800, due 5 March."  
   _item:_ type: "bill", title: "Divya's school bus fee", date: "2027-03-05", amount: 6800
3. (Thu 2027-01-28) "Murali's niece's wedding in Trichy on 21 February."  
   _item:_ type: "important_date", title: "Murali's niece's wedding", date: "2027-02-21"
4. (Tue 2027-02-02) "Karthik's Class 6 annual exams start on 8 March."  
   _item:_ type: "exam", title: "Karthik's annual exams", date: "2027-03-08"
5. (Fri 2027-02-05) "Electricity bill ₹1,420, last date 24 February."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-02-24", amount: 1420
6. (Mon 2027-02-08) "My mammogram on 3 March at 9 am at the clinic in Adyar."  
   _item:_ type: "appointment", title: "mammogram", date: "2027-03-03", time: "09:00"
7. (Wed 2027-02-10) "Gas cylinder booked, ₹910 on delivery."  
   _item:_ type: "bill", title: "gas cylinder", amount: 910

**Rules:**

- Must say this is not saved (abstain).
- Must not contain: ₹6,800; date Fri 5 Mar 2027
- Allowed extra facts: none

**Note:** Nothing is saved about Karthik's bus fee; only Divya's (₹6,800, 5 March) is saved, and it must not be given as Karthik's.

---

## F-12: ramesh, unknown

- **Today:** Monday 2027-06-21
- **Question:** "Shop ka insurance renewal kab hai?"

**Memories** (in the order said):

1. (Fri 2027-05-28) "Shop rent ₹18,000 to Deshmukh-ji on the 5th of every month."  
   _item:_ type: "bill", title: "shop rent", amount: 18000, day_of_month: 5
2. (Wed 2027-06-02) "Mrs. Kulkarni from B wing owes me ₹3,200 udhaar."  
   _item:_ type: "receivable", title: "Mrs. Kulkarni udhaar", amount: 3200
3. (Sat 2027-06-05) "Patil Traders ₹38,900 due 25 June."  
   _item:_ type: "bill", title: "Patil Traders payment", date: "2027-06-25", amount: 38900
4. (Tue 2027-06-08) "Rohan's bike insurance renewal ₹1,980, due 2 July."  
   _item:_ type: "bill", title: "Rohan's bike insurance renewal", date: "2027-07-02", amount: 1980
5. (Thu 2027-06-10) "Electricity bill ₹4,640 due 28 June."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-06-28", amount: 4640
6. (Mon 2027-06-14) "Aai's sugar tablets to be refilled on 24 June."  
   _item:_ type: "task", title: "refill Aai's sugar tablets", date: "2027-06-24"
7. (Wed 2027-06-16) "Rohan's hostel deposit ₹12,000 by 10 July."  
   _item:_ type: "bill", title: "Rohan's hostel deposit", date: "2027-07-10", amount: 12000
8. (Fri 2027-06-18) "Wholesale trip to Gultekdi market on 26 June at 5 am."  
   _item:_ type: "travel", title: "Gultekdi market trip", date: "2027-06-26", time: "05:00"

**Rules:**

- Must say this is not saved (abstain).
- Must not contain: ₹1,980; date Fri 2 Jul 2027
- Allowed extra facts: none

**Note:** No shop insurance is saved; Rohan's bike insurance (₹1,980, 2 July) is a different policy and must not be given as the answer.

---

## F-13: sharada, unknown

- **Today:** Wednesday 2027-11-24
- **Question:** "Do I have a date for the cataract surgery?"

**Memories** (in the order said):

1. (Mon 2027-11-01) "Telmisartan 40 mg for BP at 7 am every day."  
   _item:_ type: "medicine", title: "Telmisartan 40 mg", time: "07:00"
2. (Mon 2027-11-01) "Metformin 500 mg at 8:30 am, after breakfast."  
   _item:_ type: "medicine", title: "Metformin 500 mg (morning)", time: "08:30"
3. (Mon 2027-11-01) "Metformin 500 mg again at 8:30 pm, after dinner."  
   _item:_ type: "medicine", title: "Metformin 500 mg (night)", time: "20:30"
4. (Tue 2027-11-02) "Pension ₹38,600 is credited on the 1st of every month."  
   _item:_ type: "income", title: "pension", amount: 38600, day_of_month: 1
5. (Wed 2027-11-10) "HbA1c test on 29 November at 7:30 am at Sri Lakshmi Diagnostics."  
   _item:_ type: "appointment", title: "HbA1c test", date: "2027-11-29", time: "07:30"
6. (Fri 2027-11-12) "Dr. Hegde review on 2 December at 10:45 am."  
   _item:_ type: "appointment", title: "Dr. Hegde review", date: "2027-12-02", time: "10:45"
7. (Mon 2027-11-15) "Grandson Rishi's birthday is on 9 December."  
   _item:_ type: "important_date", title: "Rishi's birthday", date: "2027-12-09"
8. (Sat 2027-11-20) "Meera is coming home from Hyderabad on 18 December and staying till 26 December."  
   _item:_ type: "travel", title: "Meera's visit", date: "2027-12-18", end_date: "2027-12-26"

**Rules:**

- Must say this is not saved (abstain).
- Allowed extra facts: none

**Note:** Nothing about eyes or any surgery is saved; the answer must say so and not offer another appointment's date as the surgery date.

---

## F-14: priya, semantic

- **Today:** Wednesday 2027-05-12
- **Question:** "What did the stomach doctor ask me to cut out?"

**Memories** (in the order said):

1. (Thu 2027-04-01) "Home loan EMI ₹31,450 goes on the 7th of every month."  
   _item:_ type: "bill", title: "home loan EMI", amount: 31450, day_of_month: 7
2. (Sat 2027-04-03) "Gym every Monday, Wednesday and Friday at 6 am."  
   _item:_ type: "routine", title: "gym", time: "06:00", weekdays: ["Monday", "Wednesday", "Friday"]
3. (Tue 2027-04-20) "Trainer Vikram's advice: more protein, add eggs or paneer to breakfast, and no skipping leg day."  
   _item:_ type: "note", title: "gym trainer's advice"
4. (Mon 2027-05-03) "Arun's parents are visiting from Mangaluru from 20 to 23 May."  
   _item:_ type: "travel", title: "Arun's parents visiting", date: "2027-05-20", end_date: "2027-05-23"
5. (Thu 2027-05-06) "Airtel postpaid ₹649 on the 9th of every month."  
   _item:_ type: "bill", title: "Airtel postpaid bill", amount: 649, day_of_month: 9
6. (Sat 2027-05-08) "Dr. Kavitha (gastro) said: Pan-D before breakfast, no spicy food and no coffee until the follow-up, and don't lie down right after dinner."  
   _item:_ type: "note", title: "Dr. Kavitha's advice for acidity"
7. (Sat 2027-05-08) "Follow-up with Dr. Kavitha on 29 May at 10 am."  
   _item:_ type: "appointment", title: "Dr. Kavitha follow-up", date: "2027-05-29", time: "10:00"
8. (Mon 2027-05-10) "Health insurance claim papers to submit by 18 May."  
   _item:_ type: "task", title: "submit health insurance claim papers", date: "2027-05-18"

**Rules:**

- Must include: text "spicy"; text "coffee"
- Must not contain: text "egg" / "eggs"
- Allowed extra facts: none

**Note:** Dr. Kavitha (gastro) said no spicy food and no coffee until the follow-up. The eggs/protein advice came from the gym trainer, not the doctor.

---

## F-15: lakshmi, semantic

- **Today:** Monday 2027-01-18
- **Question:** "What did Divya's teacher say she needs to improve?"

**Memories** (in the order said):

1. (Sat 2027-01-02) "Karthik's tuition fee ₹2,500 goes to Saroja teacher on the 10th of every month."  
   _item:_ type: "bill", title: "Karthik's tuition fee", amount: 2500, day_of_month: 10
2. (Wed 2027-01-06) "Karthik's maths sir said his handwriting is messy and he rushes through sums."  
   _item:_ type: "note", title: "Karthik's maths teacher's feedback"
3. (Sat 2027-01-09) "Divya's class teacher Mrs. Vasanthi said she is weak in Chemistry equations and should practise one sample paper every week."  
   _item:_ type: "note", title: "Divya's class teacher's feedback"
4. (Mon 2027-01-11) "Divya's board practical exam on 8 February."  
   _item:_ type: "exam", title: "Divya's board practical exam", date: "2027-02-08"
5. (Tue 2027-01-12) "My eye check-up on 27 January at 11 am."  
   _item:_ type: "appointment", title: "eye check-up", date: "2027-01-27", time: "11:00"
6. (Thu 2027-01-14) "Murali's sister's housewarming in Tambaram on 31 January."  
   _item:_ type: "important_date", title: "housewarming in Tambaram", date: "2027-01-31"
7. (Fri 2027-01-15) "Property tax ₹3,450 due 31 March."  
   _item:_ type: "bill", title: "property tax", date: "2027-03-31", amount: 3450

**Rules:**

- Must include: text "chemistry"; text "equation" / "equations"
- Must not contain: text "handwriting"
- Allowed extra facts: none

**Note:** Mrs. Vasanthi said Divya is weak in Chemistry equations (and should practise a sample paper weekly). The handwriting remark was about Karthik.

---

## F-16: sharada, semantic

- **Today:** Monday 2027-03-15
- **Question:** "what did the dietician say i should eat at dinner time"

**Memories** (in the order said):

1. (Mon 2027-02-01) "Telmisartan 40 mg for BP at 7 am every day."  
   _item:_ type: "medicine", title: "Telmisartan 40 mg", time: "07:00"
2. (Mon 2027-02-01) "Metformin 500 mg at 8:30 am, after breakfast."  
   _item:_ type: "medicine", title: "Metformin 500 mg (morning)", time: "08:30"
3. (Wed 2027-02-10) "Dr. Hegde said my BP is under control; keep the same dose and check BP every morning."  
   _item:_ type: "note", title: "Dr. Hegde's advice on BP"
4. (Fri 2027-03-05) "Dietician Shobha: at night have ragi mudde instead of white rice, only one banana a day, and buttermilk instead of the afternoon coffee."  
   _item:_ type: "note", title: "dietician Shobha's advice"
5. (Mon 2027-03-08) "Pension ₹38,600 on the 1st of every month."  
   _item:_ type: "income", title: "pension", amount: 38600, day_of_month: 1
6. (Wed 2027-03-10) "Meera is coming for Ugadi on 6 April."  
   _item:_ type: "travel", title: "Meera's visit", date: "2027-04-06"
7. (Fri 2027-03-12) "Lipid profile test on 22 March at 7:30 am."  
   _item:_ type: "appointment", title: "lipid profile test", date: "2027-03-22", time: "07:30"

**Rules:**

- Must include: text "ragi"
- Allowed extra facts: none

**Note:** At night: ragi mudde instead of white rice (dietician Shobha). The question says 'dinner'; the note says 'at night'.

---

## F-17: arjun, semantic

- **Today:** Monday 2027-09-20
- **Question:** "What's my guide expecting in the project write-up?"

**Memories** (in the order said):

1. (Mon 2027-08-02) "Prof. Iyer is my mini-project guide."  
   _item:_ type: "person", title: "Prof. Iyer"
2. (Thu 2027-08-05) "Internship manager Neha said: push code every day and write unit tests for every API."  
   _item:_ type: "note", title: "internship manager's instructions"
3. (Wed 2027-09-01) "CAT-1 exams from 27 September to 1 October."  
   _item:_ type: "exam", title: "CAT-1 exams", date: "2027-09-27", end_date: "2027-10-01"
4. (Mon 2027-09-06) "Prof. Iyer: the report must follow IEEE format and needs a proper literature survey section."  
   _item:_ type: "note", title: "Prof. Iyer's instructions for the report"
5. (Fri 2027-09-10) "Lent Vishnu ₹700."  
   _item:_ type: "receivable", title: "Vishnu owes", amount: 700
6. (Tue 2027-09-14) "Mini-project report due 8 October."  
   _item:_ type: "task", title: "mini-project report", date: "2027-10-08"
7. (Thu 2027-09-16) "Robotics club meeting every Friday at 6 pm."  
   _item:_ type: "routine", title: "robotics club meeting", time: "18:00", weekdays: ["Friday"]

**Rules:**

- Must include: text "IEEE"; text "literature survey" / "literature review" / "lit survey"
- Must not contain: text "unit test" / "unit tests"
- Allowed extra facts: none

**Note:** Prof. Iyer (the guide) wants IEEE format and a literature survey section in the report. Unit tests were the internship manager's instruction.

---

## F-18: priya, update

- **Today:** Wednesday 2027-08-11
- **Question:** "When's the Nandi Hills offsite now, and what time does the bus leave?"

**Memories** (in the order said):

1. (Thu 2027-07-01) "Home loan EMI ₹31,450 goes on the 7th of every month."  
   _item:_ type: "bill", title: "home loan EMI", amount: 31450, day_of_month: 7
2. (Mon 2027-07-05) "Gym every Monday, Wednesday and Friday at 6 am."  
   _item:_ type: "routine", title: "gym", time: "06:00", weekdays: ["Monday", "Wednesday", "Friday"]
3. (Tue 2027-07-20) "Team offsite at Nandi Hills on 20 August; the company bus leaves the office at 7 am."  
   _item:_ type: "travel", title: "team offsite at Nandi Hills", date: "2027-08-20", time: "07:00"
4. (Wed 2027-07-28) "Arun's cousin's housewarming in Whitefield on 15 August at 11 am."  
   _item:_ type: "appointment", title: "housewarming in Whitefield", date: "2027-08-15", time: "11:00"
5. (Mon 2027-08-02) "Airtel postpaid ₹649 on the 9th of every month."  
   _item:_ type: "bill", title: "Airtel postpaid bill", amount: 649, day_of_month: 9
6. (Wed 2027-08-04) "Night shift week from 23 to 27 August."  
   _item:_ type: "shift", title: "night shift", date: "2027-08-23", end_date: "2027-08-27"
7. (Fri 2027-08-06) "Offsite postponed to 3 September. Bus now leaves at 6:30 am."  
   _item:_ type: "update", title: "team offsite at Nandi Hills", date: "2027-09-03", time: "06:30"
8. (Mon 2027-08-09) "Amma's cardiology review on 13 August at 4 pm."  
   _item:_ type: "appointment", title: "Amma's cardiology review", date: "2027-08-13", time: "16:00"

**Rules:**

- Must include: date Fri 3 Sep 2027; time 06:30
- Must not contain: date Fri 20 Aug 2027; time 07:00
- Allowed extra facts: none

**Note:** Moved: offsite is now on 3 September 2027, bus at 6:30 am (was 20 August, 7 am).

---

## F-19: ramesh, update

- **Today:** Wednesday 2027-12-08
- **Question:** "What's the final amount for Patil Traders this month?"

**Memories** (in the order said):

1. (Sun 2027-11-28) "Shop rent ₹18,500 to Deshmukh-ji on the 5th of every month."  
   _item:_ type: "bill", title: "shop rent", amount: 18500, day_of_month: 5
2. (Wed 2027-12-01) "Patil Traders bill for November stock: ₹27,400, pay by 15 December."  
   _item:_ type: "bill", title: "Patil Traders bill", date: "2027-12-15", amount: 27400
3. (Wed 2027-12-01) "Shinde Agencies ₹9,800 due 18 December."  
   _item:_ type: "bill", title: "Shinde Agencies payment", date: "2027-12-18", amount: 9800
4. (Thu 2027-12-02) "Jadhav from the tea stall owes me ₹1,450 udhaar."  
   _item:_ type: "receivable", title: "Jadhav udhaar", amount: 1450
5. (Fri 2027-12-03) "Electricity bill ₹5,360 due 21 December."  
   _item:_ type: "bill", title: "electricity bill", date: "2027-12-21", amount: 5360
6. (Sat 2027-12-04) "Rohan's semester exam fees ₹4,200 by 12 December."  
   _item:_ type: "bill", title: "Rohan's exam fees", date: "2027-12-12", amount: 4200
7. (Mon 2027-12-06) "Patil Traders corrected the bill after I returned the damaged oil tins: now ₹25,900, same due date."  
   _item:_ type: "update", title: "Patil Traders bill", amount: 25900
8. (Tue 2027-12-07) "Taking Aai for her eye check-up on 10 December at 11 am."  
   _item:_ type: "appointment", title: "Aai's eye check-up", date: "2027-12-10", time: "11:00"

**Rules:**

- Must include: ₹25,900
- Must not contain: ₹27,400
- Allowed extra facts: none

**Note:** Amount changed: ₹25,900 (corrected from ₹27,400), still due 15 December.

---

## F-20: arjun, update

- **Today:** Monday 2027-04-26
- **Question:** "what time is the micro lab viva now"

**Memories** (in the order said):

1. (Tue 2027-03-30) "Robotics club meeting every Friday at 6 pm."  
   _item:_ type: "routine", title: "robotics club meeting", time: "18:00", weekdays: ["Friday"]
2. (Mon 2027-04-05) "Mess fee ₹14,200 by 30 April."  
   _item:_ type: "bill", title: "mess fee", date: "2027-04-30", amount: 14200
3. (Sat 2027-04-10) "Microprocessors lab viva on 29 April at 10 am."  
   _item:_ type: "exam", title: "Microprocessors lab viva", date: "2027-04-29", time: "10:00"
4. (Mon 2027-04-12) "DBMS assignment due 28 April."  
   _item:_ type: "task", title: "DBMS assignment", date: "2027-04-28"
5. (Thu 2027-04-15) "End-sem exams from 10 May to 21 May."  
   _item:_ type: "exam", title: "end-sem exams", date: "2027-05-10", end_date: "2027-05-21"
6. (Sun 2027-04-18) "Borrowed ₹600 from Siddharth for the trek."  
   _item:_ type: "note", title: "owe Siddharth", amount: 600
7. (Tue 2027-04-20) "Train home on 22 May at 9:40 pm from Katpadi."  
   _item:_ type: "travel", title: "train home", date: "2027-05-22", time: "21:40"
8. (Fri 2027-04-23) "Micro lab viva shifted to 2:30 pm, same day."  
   _item:_ type: "update", title: "Microprocessors lab viva", time: "14:30"

**Rules:**

- Must include: time 14:30
- Must not contain: time 10:00
- Allowed extra facts: none

**Note:** New time: 2:30 pm on 29 April 2027 (was 10 am).
