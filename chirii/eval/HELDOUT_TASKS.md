# Held-out test set: 30 tasks

Readable copy of `heldout_tasks.jsonl` (same tasks, same order). 6 types × 5 people; ids H-01 to H-30.

Summary of design: plan tasks with a clash: H-11, H-12, H-15 (none in H-13, H-14). Unknown tasks with a similar saved item: H-16, H-17, H-18, H-19 (H-20 has nothing similar). Hinglish questions: H-01, H-03, H-18, H-23, H-30.

## H-01 · lookup · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `lookup`
- **Today:** Tuesday 19 January 2027 (2027-01-19)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-02 (Sat) | Home loan EMI of ₹18,500 gets debited on the 5th of every month. |
| 2 | 2027-01-03 (Sun) | Gym on Monday, Wednesday and Friday at 6:30 am. |
| 3 | 2027-01-08 (Fri) | Airtel postpaid bill ₹799, due 22 January. |
| 4 | 2027-01-10 (Sun) | Scooty insurance renewal with Digit is due on 4 February, premium ₹2,340. |
| 5 | 2027-01-12 (Tue) | Night shift week from 25 to 29 January, 10 pm to 7 am. |
| 6 | 2027-01-15 (Fri) | Health insurance for me and Arun, ₹14,200, due on 28 March. |
| 7 | 2027-01-16 (Sat) | Kavya's wedding in Mysuru on 7 February. |

**Question:** “scooty insurance ka premium kitna hai and last date?”

**Rules:**

- Must include: amount ₹2,340; date Thursday 4 February 2027
- Must not mention: amount ₹14,200; date Sunday 28 March 2027

**Note:** Scooty insurance premium is ₹2,340, due 4 Feb. The health insurance (₹14,200, 28 Mar) is a different policy.

## H-02 · lookup · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `lookup`
- **Today:** Tuesday 8 June 2027 (2027-06-08)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-05-20 (Thu) | Divya's maths tuition every Tuesday and Thursday, 5 to 6:30 pm. |
| 2 | 2027-05-28 (Fri) | Divya's Class 10 term fee ₹24,000 to be paid by 15 June. |
| 3 | 2027-06-02 (Wed) | Karthik's PTM is on 12 June at 10:30 am in the school hall. |
| 4 | 2027-06-02 (Wed) | Divya's PTM is on 19 June at 9 am. |
| 5 | 2027-06-03 (Thu) | Booked the gas cylinder today, ₹905 to pay on delivery. |
| 6 | 2027-06-04 (Fri) | My thyroid test at Apollo on 14 June, 8 am, go fasting. |
| 7 | 2027-06-05 (Sat) | Murali's cousin's housewarming in Tambaram on 20 June. |

**Question:** “What time is Karthik's PTM on Saturday?”

**Rules:**

- Must include: time 10:30 am
- Must not mention: time 9 am; date Saturday 19 June 2027

**Note:** 10:30 am on Sat 12 June (school hall). 9 am / 19 June is Divya's PTM, not Karthik's.

## H-03 · lookup · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `lookup`
- **Today:** Tuesday 16 March 2027 (2027-03-16)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-02-26 (Fri) | Shop rent ₹22,000 to Deshpande saheb on the 1st of every month. |
| 2 | 2027-03-02 (Tue) | Sutar kaka owes me ₹3,400 udhaar from February. |
| 3 | 2027-03-10 (Wed) | Ganesh Traders bill for sugar and toor dal is ₹46,750, pay by 24 March. |
| 4 | 2027-03-12 (Fri) | Balaji Oil Depot ₹18,300 pending, pay by 31 March. |
| 5 | 2027-03-12 (Fri) | GST return for February to be filed by 20 March. |
| 6 | 2027-03-13 (Sat) | Aai's BP tablets will finish on 22 March, buy a new strip before that. |
| 7 | 2027-03-14 (Sun) | MSEB shop electricity bill ₹4,180 due 27 March. |
| 8 | 2027-03-15 (Mon) | Rohit's semester fee ₹38,000 due on 10 April. |

**Question:** “ganesh traders ko kitna dena hai aur kab tak?”

**Rules:**

- Must include: amount ₹46,750; date Wednesday 24 March 2027
- Must not mention: amount ₹18,300; date Wednesday 31 March 2027

**Note:** ₹46,750 to Ganesh Traders by 24 March. ₹18,300 / 31 March is Balaji Oil Depot.

## H-04 · lookup · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `lookup`
- **Today:** Tuesday 3 August 2027 (2027-08-03)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-07-01 (Thu) | Pension of ₹38,600 comes into my Canara Bank account on the 1st of every month. |
| 2 | 2027-07-10 (Sat) | Glycomet 500, one tablet at 8 am after breakfast. |
| 3 | 2027-07-10 (Sat) | Amlodipine 5 mg for BP, one tablet every night at 9 pm. |
| 4 | 2027-07-10 (Sat) | Vitamin D sachet every Sunday at 7 am. |
| 5 | 2027-07-28 (Wed) | Fasting sugar test at Anand Diagnostics on 10 August, 7:30 am. |
| 6 | 2027-07-28 (Wed) | Dr. Hegde diabetes review on 12 August at 11 am. |
| 7 | 2027-07-30 (Fri) | Ananya's birthday on 21 August, send her a gift. |

**Question:** “what time should i take my BP tablet?”

**Rules:**

- Must include: time 9 pm
- Must not mention: time 8 am

**Note:** Amlodipine (the BP tablet) at 9 pm every night. 8 am is Glycomet, the diabetes tablet.

## H-05 · lookup · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `lookup`
- **Today:** Tuesday 12 October 2027 (2027-10-12)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-09-01 (Wed) | Internship standup with Neha every Monday and Thursday at 7 pm. |
| 2 | 2027-09-28 (Tue) | Lent Siddharth ₹1,200 for his bus ticket. |
| 3 | 2027-10-05 (Tue) | End sem timetable is out: DBMS on 9 November at 2 pm. |
| 4 | 2027-10-05 (Tue) | Operating Systems end sem on 12 November at 9:30 am. |
| 5 | 2027-10-05 (Tue) | Computer Networks end sem on 15 November at 2 pm. |
| 6 | 2027-10-08 (Fri) | DBMS lab internal on 22 October at 10 am. |
| 7 | 2027-10-09 (Sat) | Mess fee ₹16,500 for next semester due 30 November. |
| 8 | 2027-10-10 (Sun) | Train home to Kochi on 19 November. |

**Question:** “What day and time is my DBMS end sem?”

**Rules:**

- Must include: date Tuesday 9 November 2027; time 2 pm
- Must not mention: date Friday 22 October 2027; time 10 am

**Note:** DBMS end sem is Tuesday 9 Nov at 2 pm. 22 Oct 10 am is the DBMS lab internal, not the end sem.

## H-06 · date_window · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `date_window`
- **Today:** Monday 12 April 2027 (2027-04-12)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-02 (Sat) | Home loan EMI ₹18,500 on the 5th of every month. |
| 2 | 2027-03-28 (Sun) | Gym every Tuesday, Thursday and Saturday at 7 am. |
| 3 | 2027-04-06 (Tue) | BESCOM electricity bill ₹1,640 due 15 April. |
| 4 | 2027-04-07 (Wed) | Airtel postpaid ₹799 due 17 April. |
| 5 | 2027-04-08 (Thu) | Team release call on 14 April at 4 pm. |
| 6 | 2027-04-08 (Thu) | Society maintenance ₹3,000 due 19 April. |
| 7 | 2027-04-09 (Fri) | BWSSB water bill ₹420 due 21 April. |
| 8 | 2027-04-10 (Sat) | Dentist on 16 April at 6:30 pm. |

**Question:** “Which bills do I have to pay this week?”

**Rules:**

- Must include: amount ₹1,640; amount ₹799; text: "BESCOM" / "electricity" / "power"; text: "Airtel" / "postpaid" / "phone" / "mobile"
- Must not mention: amount ₹3,000; amount ₹420; amount ₹18,500; date Monday 19 April 2027; date Wednesday 21 April 2027

**Note:** Today is Mon 12 Apr; this week is 12–18 Apr: BESCOM ₹1,640 (15 Apr) and Airtel ₹799 (17 Apr), total ₹2,439. Maintenance (19th) and water (21st) are next week; EMI was on the 5th.

## H-07 · date_window · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `date_window`
- **Today:** Monday 18 October 2027 (2027-10-18)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-10-01 (Fri) | Deepavali this year is on Friday, 29 October. |
| 2 | 2027-10-04 (Mon) | Physiotherapy for my knee every Wednesday at 11 am. |
| 3 | 2027-10-11 (Mon) | Book the gas cylinder by 22 October. |
| 4 | 2027-10-12 (Tue) | Karthik's half-yearly fee ₹12,500 due 25 October. |
| 5 | 2027-10-14 (Thu) | Pick up my silk saree from the tailor on 27 October. |
| 6 | 2027-10-15 (Fri) | Murali's office Deepavali lunch on 30 October. |
| 7 | 2027-10-15 (Fri) | Divya's revision test starts 2 November. |
| 8 | 2027-10-16 (Sat) | Electricity bill ₹2,310 due 4 November. |

**Question:** “What all do I need to finish before Deepavali?”

**Rules:**

- Must include: text: "gas" / "cylinder"; text: "fee" / "fees"; text: "saree" / "sari"
- Must not mention: date Saturday 30 October 2027; date Tuesday 2 November 2027; date Thursday 4 November 2027; amount ₹2,310

**Note:** Before Fri 29 Oct: book gas by 22 Oct, Karthik's fee ₹12,500 by 25 Oct, saree pickup 27 Oct. Office lunch, Divya's test and the electricity bill fall after Deepavali.

## H-08 · date_window · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `date_window`
- **Today:** Monday 5 July 2027 (2027-07-05)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-06-20 (Sun) | Shop rent ₹22,000 on the 1st of every month. |
| 2 | 2027-06-30 (Wed) | Wholesale trip to Market Yard on 8 July, leave at 5 am. |
| 3 | 2027-07-01 (Thu) | Pay Shree Ganesh Traders ₹38,400 by 9 July. |
| 4 | 2027-07-01 (Thu) | Joshi said he'll return his udhaar of ₹2,800 on 10 July. |
| 5 | 2027-07-02 (Fri) | MSEB electricity bill ₹4,560 due 12 July. |
| 6 | 2027-07-02 (Fri) | Kamal Agencies (soap, shampoo) ₹12,650 due 13 July. |
| 7 | 2027-07-03 (Sat) | Rohit's hostel fee ₹26,000 due 19 July. |
| 8 | 2027-07-03 (Sat) | Patil Dairy ₹7,200 to be paid by 22 July. |
| 9 | 2027-07-04 (Sun) | GST return for June to file by 20 July. |

**Question:** “What payments do I have to make in the next 10 days?”

**Rules:**

- Must include: amount ₹38,400; amount ₹4,560; amount ₹12,650; text: "Ganesh Traders" / "Ganesh"; text: "MSEB" / "electricity" / "Mahavitaran" / "light bill"; text: "Kamal Agencies" / "Kamal"
- Must not mention: amount ₹26,000; amount ₹7,200; amount ₹22,000; date Monday 19 July 2027; date Thursday 22 July 2027

**Note:** Next 10 days (5–15 Jul): Ganesh Traders ₹38,400 (9th), MSEB ₹4,560 (12th), Kamal Agencies ₹12,650 (13th); total ₹55,610. Hostel fee (19th), Patil (22nd) and rent (1 Aug) are outside. Joshi's ₹2,800 is money coming in, not a payment (neither required nor forbidden).

## H-09 · date_window · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `date_window`
- **Today:** Wednesday 3 February 2027 (2027-02-03)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-10 (Sun) | Glycomet 500 every morning at 8 am. |
| 2 | 2027-01-25 (Mon) | Meena is coming from Pune on 13 February and staying till 20 February. |
| 3 | 2027-01-27 (Wed) | HbA1c and lipid test at Anand Diagnostics on 6 February, 7:30 am, fasting. |
| 4 | 2027-01-27 (Wed) | Dr. Hegde review on 9 February at 11 am, take the reports. |
| 5 | 2027-01-29 (Fri) | My SBI fixed deposit of ₹3,00,000 matures on 11 February, go to the branch to renew it. |
| 6 | 2027-01-30 (Sat) | Chamundi temple visit with Meena on 15 February. |
| 7 | 2027-01-30 (Sat) | Aditya's birthday on 17 February. |
| 8 | 2027-02-01 (Mon) | BSNL landline bill ₹560 due 24 February. |

**Question:** “Anything I have to do before Meena comes?”

**Rules:**

- Must include: text: "test" / "lab" / "HbA1c" / "lipid"; text: "Hegde" / "doctor"; text: "fixed deposit" / "FD" / "deposit"
- Must not mention: date Monday 15 February 2027; date Wednesday 17 February 2027; date Wednesday 24 February 2027; amount ₹560

**Note:** Before 13 Feb: lab test 6 Feb, Dr. Hegde 9 Feb, renew the FD on 11 Feb. Temple (15th), Aditya's birthday (17th) and the landline bill (24th) come after Meena arrives.

## H-10 · date_window · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `date_window`
- **Today:** Wednesday 1 September 2027 (2027-09-01)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-08-10 (Tue) | Internship standup every Tuesday at 7 pm. |
| 2 | 2027-08-25 (Wed) | Compiler Design assignment 2 due 6 September. |
| 3 | 2027-08-26 (Thu) | Hostel fee ₹42,000 for this semester due 15 September. |
| 4 | 2027-08-27 (Fri) | Mini project report due 24 September. |
| 5 | 2027-08-28 (Sat) | Robotics club fest registration closes 2 October. |
| 6 | 2027-08-30 (Mon) | ML quiz on 3 October. |
| 7 | 2027-08-30 (Mon) | Train to Coimbatore on 8 October for the long weekend. |
| 8 | 2027-08-31 (Tue) | Borrowed ₹1,500 from Rahul, return by 31 October. |

**Question:** “what all is due in september?”

**Rules:**

- Must include: text: "assignment" / "Compiler Design"; text: "hostel"; text: "report" / "mini project"
- Must not mention: date Saturday 2 October 2027; date Sunday 3 October 2027; date Sunday 31 October 2027; amount ₹1,500

**Note:** September: Compiler Design assignment (6th), hostel fee ₹42,000 (15th), mini project report (24th). Robotics registration, ML quiz and Rahul's money are in October.

## H-11 · plan · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `plan`
- **Today:** Thursday 20 May 2027 (2027-05-20)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-04-01 (Thu) | Gym every Tuesday, Thursday and Saturday at 7 am. |
| 2 | 2027-05-05 (Wed) | Night shift week from 31 May to 4 June. |
| 3 | 2027-05-10 (Mon) | Credit card bill ₹6,420 due 25 May. |
| 4 | 2027-05-12 (Wed) | Taking Amma for her eye check-up at Narayana Nethralaya on 22 May at 11 am. |
| 5 | 2027-05-14 (Fri) | Shruti's mehendi is on 22 May at 4 pm. |
| 6 | 2027-05-14 (Fri) | Shruti's wedding is on 23 May, muhurtham at 9:15 am. |
| 7 | 2027-05-18 (Tue) | Release review call on 22 May at 11 am, I can't skip it. |
| 8 | 2027-05-19 (Wed) | Dinner at Arun's parents' place on 21 May at 8 pm. |

**Question:** “Plan my Saturday”

**Rules:**

- Must include: time 7 am; time 11 am; time 4 pm; text: "eye" / "Nethralaya"; text: "release" / "review"; text: "mehendi" / "mehndi"
- In this order (earliest first): time 7 am → time 11 am → time 4 pm
- Must point out the clash/overlap.
- Must not mention: time 9:15 am; time 8 pm

**Note:** Sat 22 May: gym 7 am; Amma's eye check-up AND release review both at 11 am (clash); Shruti's mehendi 4 pm. Wedding is Sunday, dinner is Friday.

## H-12 · plan · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `plan`
- **Today:** Sunday 14 November 2027 (2027-11-14)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-10-20 (Wed) | Divya's maths tuition every Tuesday and Thursday 5 to 6:30 pm, I drop her. |
| 2 | 2027-11-02 (Tue) | Master health check-up at Kauvery on 16 November, 8 am, fasting. |
| 3 | 2027-11-08 (Mon) | Karthik's science exhibition at school on 16 November at 11 am, parents must come. |
| 4 | 2027-11-09 (Tue) | Murali's aunt's 60th birthday function in Mylapore on 16 November at 11 am. |
| 5 | 2027-11-10 (Wed) | Gas cylinder delivery on 18 November. |
| 6 | 2027-11-11 (Thu) | Karthik's term fee ₹13,200 due 20 November. |
| 7 | 2027-11-12 (Fri) | Divya's preboard exams start 1 December. |

**Question:** “What does my Tuesday look like?”

**Rules:**

- Must include: time 8 am; time 11 am; time 5 pm; text: "exhibition"; text: "birthday" / "function" / "60th"
- In this order (earliest first): time 8 am → time 11 am → time 5 pm
- Must point out the clash/overlap.

**Note:** Tue 16 Nov: health check-up 8 am; Karthik's exhibition and the aunt's 60th both at 11 am (clash); Divya's tuition drop 5 pm.

## H-13 · plan · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `plan`
- **Today:** Monday 6 December 2027 (2027-12-06)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-11-01 (Mon) | Market Yard wholesale trip every Wednesday at 5:30 am. |
| 2 | 2027-11-20 (Sat) | Pawar owes me ₹1,900 udhaar. |
| 3 | 2027-12-01 (Wed) | Electrician coming to fix the shop freezer on 7 December at 3 pm. |
| 4 | 2027-12-02 (Thu) | Kamal Agencies' man comes on 8 December at 12 noon to collect ₹14,300. |
| 5 | 2027-12-03 (Fri) | Meeting with CA Kulkarni about GST on 8 December at 4 pm. |
| 6 | 2027-12-03 (Fri) | Aai's check-up at Sahyadri Hospital on 9 December at 10 am. |
| 7 | 2027-12-04 (Sat) | Rohit's fee ₹38,000 due 15 December. |

**Question:** “Plan my Wednesday”

**Rules:**

- Must include: time 5:30 am; time 12 pm; time 4 pm; text: "Kamal"; text: "Kulkarni" / "CA" / "GST"
- In this order (earliest first): time 5:30 am → time 12 pm → time 4 pm
- Must not mention: time 3 pm; time 10 am

**Note:** Wed 8 Dec: Market Yard 5:30 am, Kamal Agencies collects ₹14,300 at noon, CA Kulkarni 4 pm. No clash. Electrician is Tuesday, Aai's check-up Thursday.

## H-14 · plan · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `plan`
- **Today:** Monday 13 September 2027 (2027-09-13)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-08-01 (Sun) | Glycomet 500 every day at 8 am after breakfast. |
| 2 | 2027-08-01 (Sun) | Amlodipine every night at 9 pm. |
| 3 | 2027-08-15 (Sun) | Yoga class every Monday, Wednesday and Friday at 6:30 am. |
| 4 | 2027-08-20 (Fri) | Meena video calls every Sunday at 7 pm. |
| 5 | 2027-09-06 (Mon) | Fasting sugar test at Anand Diagnostics on 16 September at 7 am. |
| 6 | 2027-09-08 (Wed) | Going to Chamundi temple with Saroja on 16 September at 5 pm. |
| 7 | 2027-09-08 (Wed) | Dr. Hegde on 18 September at 11 am. |
| 8 | 2027-09-10 (Fri) | Electricity bill ₹740 due 20 September. |

**Question:** “How does my Thursday look?”

**Rules:**

- Must include: time 7 am; time 8 am; time 5 pm; time 9 pm
- In this order (earliest first): time 7 am → time 8 am → time 5 pm → time 9 pm
- Must not mention: time 6:30 am; time 11 am; time 7 pm

**Note:** Thu 16 Sep: fasting test 7 am, Glycomet 8 am (after breakfast, after the test), temple 5 pm, Amlodipine 9 pm. No clash. Yoga is not on Thursdays; Dr. Hegde is Saturday.

## H-15 · plan · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `plan`
- **Today:** Monday 22 February 2027 (2027-02-22)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-10 (Sun) | DSA class every Monday and Thursday at 9 am. |
| 2 | 2027-01-10 (Sun) | Microprocessors lab every Thursday from 2 to 5 pm. |
| 3 | 2027-01-15 (Fri) | Mentor call for the internship every Thursday at 7:30 pm. |
| 4 | 2027-02-12 (Fri) | Lent Varun ₹800 for the canteen. |
| 5 | 2027-02-18 (Thu) | Coding club hackathon briefing on 25 February at 3 pm, attendance compulsory. |
| 6 | 2027-02-19 (Fri) | OS assignment due 26 February at midnight. |
| 7 | 2027-02-20 (Sat) | Mess fee ₹15,800 due 1 March. |
| 8 | 2027-02-21 (Sun) | Shatabdi to Bengaluru on 27 February at 6:10 am. |

**Question:** “whats my thursday like”

**Rules:**

- Must include: time 9 am; time 2 pm; time 3 pm; time 7:30 pm
- In this order (earliest first): time 9 am → time 2 pm → time 3 pm → time 7:30 pm
- Must point out the clash/overlap.
- Must not mention: time 6:10 am

**Note:** Thu 25 Feb: DSA 9 am, Microprocessors lab 2–5 pm, hackathon briefing 3 pm (inside the lab slot: clash), mentor call 7:30 pm.

## H-16 · unknown · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `unknown`
- **Today:** Monday 8 March 2027 (2027-03-08)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-02 (Sat) | Home loan EMI ₹18,500 on the 5th of every month. |
| 2 | 2027-01-03 (Sun) | Gym every Monday, Wednesday and Friday at 6:30 am. |
| 3 | 2027-03-01 (Mon) | BESCOM electricity bill ₹1,520 due 14 March. |
| 4 | 2027-03-02 (Tue) | Piped gas bill ₹640 due 18 March. |
| 5 | 2027-03-03 (Wed) | Airtel postpaid ₹799 due 22 March. |
| 6 | 2027-03-04 (Thu) | Sprint demo on 10 March at 3 pm. |
| 7 | 2027-03-05 (Fri) | Amma's BP follow-up on 13 March at 10 am. |

**Question:** “when do I need to pay the water bill?”

**Rules:**

- Must say this isn't saved (abstain).
- Must not mention: date Sunday 14 March 2027; amount ₹1,520; date Thursday 18 March 2027; amount ₹640

**Note:** No water bill was ever saved; must say so. Electricity (14 Mar, ₹1,520) and gas (18 Mar, ₹640) are similar but wrong.

## H-17 · unknown · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `unknown`
- **Today:** Tuesday 20 July 2027 (2027-07-20)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-06-10 (Thu) | Divya's tuition every Tuesday and Thursday 5 to 6:30 pm. |
| 2 | 2027-07-05 (Mon) | Karthik's unit tests from 26 to 30 July. |
| 3 | 2027-07-08 (Thu) | Divya's PTA meeting on 24 July at 10 am. |
| 4 | 2027-07-09 (Fri) | Karthik's school bus fee ₹4,500 due 31 July. |
| 5 | 2027-07-12 (Mon) | Book the gas cylinder by 23 July. |
| 6 | 2027-07-14 (Wed) | Murali's niece's naming ceremony on 1 August in Kanchipuram. |
| 7 | 2027-07-16 (Fri) | My eye check-up at Sankara Nethralaya on 28 July at 9 am. |

**Question:** “Karthik's PTA meeting is when?”

**Rules:**

- Must say this isn't saved (abstain).
- Must not mention: date Saturday 24 July 2027; time 10 am

**Note:** Only Divya's PTA meeting is saved (24 Jul, 10 am); nothing about a PTA meeting for Karthik. Must say it isn't saved.

## H-18 · unknown · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `unknown`
- **Today:** Tuesday 11 May 2027 (2027-05-11)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-04-01 (Thu) | Shop rent ₹22,000 on the 1st of every month. |
| 2 | 2027-04-20 (Tue) | Pawar owes me ₹1,750 udhaar for groceries. |
| 3 | 2027-04-28 (Wed) | Jadhav kaka owes ₹3,100, he said he'll pay after his salary. |
| 4 | 2027-05-02 (Sun) | Ganesh Traders ₹29,800 due 18 May. |
| 5 | 2027-05-03 (Mon) | GST return for April by 20 May. |
| 6 | 2027-05-05 (Wed) | Rohit's exam fee ₹2,200 due 14 May. |
| 7 | 2027-05-06 (Thu) | Aai's medicines from Shree Medical every month, around ₹1,900. |

**Question:** “Shinde ka udhaar kitna baaki hai?”

**Rules:**

- Must say this isn't saved (abstain).
- Must not mention: amount ₹1,750; amount ₹3,100

**Note:** Nothing about Shinde is saved; must say so. Pawar (₹1,750) and Jadhav (₹3,100) are other people's udhaar.

## H-19 · unknown · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `unknown`
- **Today:** Monday 22 November 2027 (2027-11-22)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-10-01 (Fri) | Glycomet 500 every morning at 8 am. |
| 2 | 2027-10-01 (Fri) | Amlodipine every night at 9 pm. |
| 3 | 2027-10-01 (Fri) | Pension ₹38,600 on the 1st of every month. |
| 4 | 2027-11-10 (Wed) | Dr. Hegde diabetes review on 29 November at 11 am. |
| 5 | 2027-11-12 (Fri) | Dentist Dr. Kamath on 2 December at 4 pm, for the loose tooth. |
| 6 | 2027-11-15 (Mon) | Kiran's birthday on 6 December. |
| 7 | 2027-11-18 (Thu) | Meena visiting from 18 to 26 December. |

**Question:** “When is my eye check-up?”

**Rules:**

- Must say this isn't saved (abstain).
- Must not mention: date Monday 29 November 2027; time 11 am; date Thursday 2 December 2027; time 4 pm

**Note:** No eye check-up is saved; must say so. The diabetes review (29 Nov) and dentist (2 Dec) are other appointments.

## H-20 · unknown · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `unknown`
- **Today:** Wednesday 14 April 2027 (2027-04-14)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-05 (Tue) | Data Structures lab every Tuesday at 2 pm. |
| 2 | 2027-04-02 (Fri) | Owe Rahul ₹700 for the movie tickets. |
| 3 | 2027-04-05 (Mon) | Compiler Design assignment due 19 April. |
| 4 | 2027-04-06 (Tue) | Mess fee ₹15,800 due 30 April. |
| 5 | 2027-04-08 (Thu) | End sem exams start 10 May. |
| 6 | 2027-04-10 (Sat) | Train home on 22 May, 9:40 pm from Katpadi. |

**Question:** “When does my scholarship money come in?”

**Rules:**

- Must say this isn't saved (abstain).

**Note:** Nothing about a scholarship is saved (nothing similar either); must say it isn't saved and give no date or amount.

## H-21 · semantic · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `semantic`
- **Today:** Tuesday 15 June 2027 (2027-06-15)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-04-01 (Thu) | Gym every Tuesday, Thursday and Saturday at 7 am. |
| 2 | 2027-04-01 (Thu) | Home loan EMI ₹18,500 on the 5th of every month. |
| 3 | 2027-05-20 (Thu) | Dr. Shetty told Amma to avoid pickles and papad because of her BP. |
| 4 | 2027-06-08 (Tue) | Deepak (manager) said: from July I move to the payments app team and I'm off the night shift rotation. |
| 5 | 2027-06-10 (Thu) | Credit card bill ₹5,980 due 22 June. |
| 6 | 2027-06-11 (Fri) | Ritu's baby shower on 26 June at 11 am. |
| 7 | 2027-06-12 (Sat) | Appraisal meeting with Deepak on 30 June at 3 pm. |

**Question:** “what's changing for me at office from next month?”

**Rules:**

- Must include: text: "payments" / "payment"; text: "night shift" / "night shifts" / "night rotation" / "night duty" / "nights"
- Must not mention: text: "pickle" / "pickles" / "papad"

**Note:** From July she moves to the payments app team and comes off the night shift rotation (Deepak's note).

## H-22 · semantic · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `semantic`
- **Today:** Monday 25 January 2027 (2027-01-25)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-02 (Sat) | Divya's tuition every Tuesday and Thursday 5 to 6:30 pm. |
| 2 | 2027-01-08 (Fri) | Karthik's tuition sir says his handwriting is untidy, make him write one page every day. |
| 3 | 2027-01-16 (Sat) | Divya's class teacher Mrs. Fernandes: Divya loses marks on chemistry equations, she must practise two old question papers every week. |
| 4 | 2027-01-18 (Mon) | Divya's preboard exams from 8 February. |
| 5 | 2027-01-20 (Wed) | Gas cylinder booked, ₹905 on delivery. |
| 6 | 2027-01-21 (Thu) | Murali's bank annual day on 30 January at 6 pm. |
| 7 | 2027-01-22 (Fri) | My dental cleaning on 28 January at 4 pm. |

**Question:** “what did Divya's teacher say she needs to work on?”

**Rules:**

- Must include: text: "chemistry"; text: "question papers" / "question paper" / "old papers" / "papers" / "paper"; text: "two papers" / "2 papers" / "two old papers" / "2 old papers" / "two question papers" / "2 question papers" / "two old question papers" / "2 old question papers" / "two past papers" / "2 past papers" / "two previous papers" / "2 previous papers" / "two sample papers" / "2 sample papers" / "two previous year papers" / "2 previous year papers"; text: "every week" / "a week" / "per week" / "each week" / "weekly" / "in a week" / "twice a week" / "/week"
- Must not mention: text: "handwriting"

**Note:** Mrs. Fernandes: Divya loses marks on chemistry equations; practise two old question papers a week. Handwriting advice was about Karthik.

## H-23 · semantic · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `semantic`
- **Today:** Tuesday 17 August 2027 (2027-08-17)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-07-01 (Thu) | Shop rent ₹22,000 on the 1st of every month. |
| 2 | 2027-08-02 (Mon) | Ganesh Traders said sugar rates go up from September, stock up before that. |
| 3 | 2027-08-09 (Mon) | Rohit's HOD called: Rohit's attendance is short, he must give a medical certificate before the exams or he won't get his hall ticket. |
| 4 | 2027-08-09 (Mon) | Rohit's mid-sem exams start 6 September. |
| 5 | 2027-08-11 (Wed) | Aai's sugar tablets refill on 20 August. |
| 6 | 2027-08-12 (Thu) | Pawar owes ₹1,900. |
| 7 | 2027-08-13 (Fri) | MSEB bill ₹4,320 due 25 August. |

**Question:** “Rohit ke college wale kya bole about his exams?”

**Rules:**

- Must include: text: "attendance"; text: "medical certificate" / "medical"; text: "hall ticket" / "hall tickets" / "hall-ticket" / "admit card" / "admit-card" / "won't be allowed" / "will not be allowed" / "not be allowed" / "not allowed" / "can't write" / "cannot write" / "can't sit" / "cannot sit" / "debarred" / "barred"

**Note:** HOD said Rohit's attendance is short; he must submit a medical certificate before exams or he won't get his hall ticket (mid-sems from 6 Sep may be mentioned).

## H-24 · semantic · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `semantic`
- **Today:** Tuesday 20 April 2027 (2027-04-20)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-03-01 (Mon) | Glycomet 500 every morning at 8 am. |
| 2 | 2027-03-01 (Mon) | Amlodipine every night at 9 pm. |
| 3 | 2027-03-25 (Thu) | Dr. Hegde said: if I feel shaky and sweaty, my sugar may be low; eat 3 glucose biscuits or a spoon of sugar and check sugar again after 15 minutes. |
| 4 | 2027-04-02 (Fri) | Physio said to keep a pillow under the knee at night and not sit cross-legged. |
| 5 | 2027-04-10 (Sat) | Lab test on 27 April at 7:30 am. |
| 6 | 2027-04-12 (Mon) | Saroja's granddaughter's wedding on 2 May. |
| 7 | 2027-04-14 (Wed) | Meena's birthday on 5 May. |

**Question:** “I'm feeling giddy and sweating, what am I supposed to do?”

**Rules:**

- Must include: text: "glucose" / "biscuit" / "biscuits" / "sugar"; text: "check" / "recheck" / "measure" / "test again" / "re-test"; text: "3 glucose biscuits" / "three glucose biscuits" / "3 biscuits" / "three biscuits" / "3 glucose biscuit" / "a spoon of sugar" / "one spoon of sugar" / "1 spoon of sugar" / "a spoonful of sugar" / "one spoonful of sugar" / "spoon of sugar" / "spoonful of sugar" / "a teaspoon of sugar" / "1 teaspoon of sugar" / "one teaspoon of sugar" / "a tablespoon of sugar"; text: "15 minutes" / "15 mins" / "15 min" / "15-minute" / "15 minute" / "fifteen minutes" / "fifteen mins" / "quarter of an hour" / "quarter hour"
- Must not mention: text: "pillow" / "cross-legged"

**Note:** Dr. Hegde's note: shaky and sweaty may be low sugar; eat 3 glucose biscuits or a spoon of sugar, check sugar again after 15 minutes. The physio note is unrelated.

## H-25 · semantic · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `semantic`
- **Today:** Tuesday 14 December 2027 (2027-12-14)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-11-01 (Mon) | Internship standup every Monday and Thursday at 7 pm. |
| 2 | 2027-12-01 (Wed) | CN project viva on 20 December at 10 am. |
| 3 | 2027-12-06 (Mon) | Prof. Iyer said the CN viva will only cover the socket programming part, and we must bring a printed report. |
| 4 | 2027-12-06 (Mon) | DBMS project demo on 22 December at 2 pm. |
| 5 | 2027-12-07 (Tue) | Prof. Menon said the DBMS demo must show the normalisation steps and triggers. |
| 6 | 2027-12-08 (Wed) | Mess fee ₹16,500 due 31 December. |
| 7 | 2027-12-09 (Thu) | Train home on 24 December. |

**Question:** “what should I study for the networks viva?”

**Rules:**

- Must include: text: "socket" / "sockets"; text: "printed report" / "printed copy" / "printed" / "printout" / "printouts" / "print-out" / "print out" / "print of the report" / "hard copy" / "hardcopy" / "hard-copy" / "report printed" / "printed one"
- Must not mention: text: "normalisation" / "normalization" / "triggers"

**Note:** Prof. Iyer: the CN (networks) viva covers only socket programming; bring a printed report. Normalisation/triggers are for the DBMS demo.

## H-26 · update · priya

- **Person:** Priya (32, software tester, Bengaluru)
- **Type:** `update`
- **Today:** Tuesday 24 August 2027 (2027-08-24)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-07-01 (Thu) | Gym every Tuesday, Thursday and Saturday at 7 am. |
| 2 | 2027-08-10 (Tue) | Dentist Dr. Rao on 26 August at 6 pm. |
| 3 | 2027-08-12 (Thu) | Airtel postpaid ₹799 due 28 August. |
| 4 | 2027-08-14 (Sat) | Team offsite on 3 September. |
| 5 | 2027-08-20 (Fri) | Dr. Rao's clinic called, dentist moved to 2 September, same time. |
| 6 | 2027-08-21 (Sat) | Amma's cataract follow-up on 31 August at 10 am. |

**Question:** “when is my dentist appointment?”

**Rules:**

- Must include: date Thursday 2 September 2027; at least 1 of (time 6 pm; text: "6 pm" / "6pm" / "6:00 pm" / "6:00pm" / "6 p.m." / "6:00 p.m." / "6 PM" / "18:00" / "18.00" / "1800 hrs" / "six pm" / "6 in the evening" / "6 o'clock")
- Must not mention: date Thursday 26 August 2027

**Note:** Moved from 26 Aug to Thu 2 Sep, still 6 pm.

## H-27 · update · lakshmi

- **Person:** Lakshmi (45, homemaker, Chennai)
- **Type:** `update`
- **Today:** Tuesday 23 March 2027 (2027-03-23)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-03-02 (Tue) | Divya's tuition fee is ₹3,000 a month, pay on the 5th. |
| 2 | 2027-03-02 (Tue) | Karthik's tuition ₹2,200 a month. |
| 3 | 2027-03-10 (Wed) | Electricity bill ₹1,980 due 28 March. |
| 4 | 2027-03-12 (Fri) | Gas cylinder booked, ₹905 on delivery. |
| 5 | 2027-03-18 (Thu) | Tuition akka reduced Divya's fee to ₹2,600 a month since she's in the group batch now. |
| 6 | 2027-03-19 (Fri) | Karthik's annual day on 27 March at 5 pm. |

**Question:** “How much do I pay for Divya's tuition now?”

**Rules:**

- Must include: amount ₹2,600
- Must not mention: amount ₹3,000; amount ₹2,200

**Note:** Now ₹2,600 a month (reduced from ₹3,000 on 18 Mar), still due on the 5th. ₹2,200 is Karthik's.

## H-28 · update · ramesh

- **Person:** Ramesh (52, kirana shop, Pune)
- **Type:** `update`
- **Today:** Friday 15 October 2027 (2027-10-15)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-09-01 (Wed) | Shop rent ₹22,000 on the 1st of every month. |
| 2 | 2027-10-02 (Sat) | Patil Dairy ₹9,600 due 14 October. |
| 3 | 2027-10-04 (Mon) | Kamal Agencies ₹11,250 due 20 October. |
| 4 | 2027-10-05 (Tue) | Diwali stock trip to Market Yard on 19 October at 5 am. |
| 5 | 2027-10-08 (Fri) | Patil said I can pay him on 21 October instead, he's out of town. |
| 6 | 2027-10-10 (Sun) | Rohit's fee ₹38,000 due 30 October. |
| 7 | 2027-10-11 (Mon) | Jadhav owes ₹2,400. |

**Question:** “By when do I pay Patil Dairy?”

**Rules:**

- Must include: date Thursday 21 October 2027
- Must not mention: date Thursday 14 October 2027

**Note:** Patil Dairy ₹9,600 is now due 21 Oct (moved from 14 Oct on 8 Oct).

## H-29 · update · sharada

- **Person:** Sharada (72, retired teacher, Mysuru)
- **Type:** `update`
- **Today:** Tuesday 29 June 2027 (2027-06-29)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-05-01 (Sat) | Glycomet 500 every morning at 8 am. |
| 2 | 2027-05-01 (Sat) | Amlodipine every night at 9 pm. |
| 3 | 2027-06-01 (Tue) | Physiotherapy every Tuesday and Friday at 10 am at Sri Sai clinic. |
| 4 | 2027-06-01 (Tue) | Pension ₹38,600 on the 1st of every month. |
| 5 | 2027-06-15 (Tue) | Dr. Hegde review on 7 July at 11 am. |
| 6 | 2027-06-21 (Mon) | Physio shifted my sessions to 4 pm from this week, same days. |
| 7 | 2027-06-24 (Thu) | Ananya's birthday on 3 July. |

**Question:** “what time is my physio session today?”

**Rules:**

- Must include: time 4 pm
- Must not mention: time 10 am

**Note:** Today is Tuesday 29 Jun, a physio day; sessions moved from 10 am to 4 pm on 21 Jun.

## H-30 · update · arjun

- **Person:** Arjun (20, B.Tech student, Vellore)
- **Type:** `update`
- **Today:** Monday 15 March 2027 (2027-03-15)

**Memories** (in the order said):

| # | Said on | Sentence |
| :--- | :--- | :--- |
| 1 | 2027-01-10 (Sun) | DSA class every Monday and Thursday at 9 am. |
| 2 | 2027-03-01 (Mon) | OS mid-sem on 18 March at 10 am. |
| 3 | 2027-03-01 (Mon) | DBMS mid-sem on 20 March at 2 pm. |
| 4 | 2027-03-03 (Wed) | Hostel fee ₹42,000 due 31 March. |
| 5 | 2027-03-05 (Fri) | Lent Siddharth ₹1,200. |
| 6 | 2027-03-12 (Fri) | OS mid-sem postponed to 23 March, same time. |
| 7 | 2027-03-13 (Sat) | Train home on 26 March. |

**Question:** “OS midsem kab hai ab?”

**Rules:**

- Must include: date Tuesday 23 March 2027; at least 1 of (time 10 am; text: "10 am" / "10am" / "10:00 am" / "10:00am" / "10 a.m." / "10:00 a.m." / "10:00" / "10.00" / "1000 hrs" / "ten am" / "10 in the morning" / "10 o'clock")
- Must not mention: date Thursday 18 March 2027

**Note:** Postponed from 18 Mar to Tue 23 Mar, still 10 am.
