# S7 evaluation sets: X1 and Q1

Readable copy of `s7_x1.jsonl` (80 sentences) and `s7_q1.jsonl` (20 Hinglish questions). All people, names and numbers are fictional.

## X1: sentences

### Group R: repeats and ranges

**X-01** · Sharada (72, Mysuru) · said on Tue 02 Mar 2027  
Said: "Metformin 500 daily, 8:30 am after breakfast and 8:30 pm after dinner"  
Gold: type: medicine; times: 08:30, 20:30; every_day: True  
Note: Daily medicine at two times, 08:30 and 20:30; 500 is the dose in mg, not rupees, so no amount.

**X-02** · Sharada (72, Mysuru) · said on Tue 02 Mar 2027 · Hinglish  
Said: "BP ki goli roz raat 9 baje leni hai"  
Gold: type: medicine; times: 21:00; every_day: True  
Note: 'roz raat 9 baje' = every day at 21:00.

**X-03** · Priya (32, Bengaluru) · said on Mon 11 Jan 2027  
Said: "gym every tue, thu and sat 6.30am"  
Gold: type: routine; times: 06:30; weekdays: Tuesday, Thursday, Saturday  
Note: Weekly list of three weekdays at 06:30.

**X-04** · Arjun (20, Vellore) · said on Wed 06 Jan 2027  
Said: "DBMS lab every Monday and Wednesday at 2 pm"  
Gold: type: routine; times: 14:00; weekdays: Monday, Wednesday  
Note: Weekly lab on two listed weekdays at 14:00.

**X-05** · Lakshmi (45, Chennai) · said on Mon 07 Jun 2027 · Hinglish  
Said: "Karthik ki tuition har Monday se Friday shaam 5 baje"  
Gold: type: routine; times: 17:00; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday  
Note: 'Monday se Friday' is a weekday range; 'shaam 5 baje' = 17:00.

**X-06** · Priya (32, Bengaluru) · said on Mon 01 Feb 2027  
Said: "Night shift every Mon to Thu, starts 10 pm"  
Gold: type: shift; times: 22:00; weekdays: Monday, Tuesday, Wednesday, Thursday  
Note: Weekday range Mon-Thu, shift starts 22:00.

**X-07** · Ramesh (52, Pune) · said on Mon 08 Feb 2027  
Said: "Milk supplier Ganesh comes Mon–Sat at 6 am"  
Gold: type: routine; times: 06:00; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday  
Note: Mon-Sat range expands to six weekdays, 06:00.

**X-08** · Ramesh (52, Pune) · said on Mon 08 Feb 2027  
Said: "Shop rent ₹18,000 to be paid on the 5th of every month"  
Gold: type: bill; amount: 18000; day_of_month: 5  
Note: Monthly bill on the 5th, 18000 rupees.

**X-09** · Sharada (72, Mysuru) · said on Mon 04 Jan 2027  
Said: "Rs 32,400 pension comes on the 1st of every month"  
Gold: type: income; amount: 32400; day_of_month: 1  
Note: Monthly income on the 1st.

**X-10** · Arjun (20, Vellore) · said on Wed 06 Jan 2027 · Hinglish  
Said: "har mahine 10 tareekh ko mess fees 3200 rs bharna hai"  
Gold: type: bill; amount: 3200; day_of_month: 10  
Note: 'har mahine 10 tareekh' = 10th of every month; he pays 3200.

**X-11** · Priya (32, Bengaluru) · said on Mon 11 Jan 2027  
Said: "Give Amma her insulin every day at 7 am and 7 pm"  
Gold: type: medicine; times: 07:00, 19:00; every_day: True  
Note: Every day, two times 07:00 and 19:00.

**X-12** · Lakshmi (45, Chennai) · said on Mon 01 Mar 2027  
Said: "Divya's board practicals from 8 to 12 March"  
Gold: type: exam; date: 2027-03-08; end_date: 2027-03-12  
Note: Date range 8-12 March 2027.

**X-13** · Arjun (20, Vellore) · said on Wed 10 Mar 2027  
Said: "mid sem exams 22nd to 27th march"  
Gold: type: exam; date: 2027-03-22; end_date: 2027-03-27  
Note: Date range 22-27 March 2027.

**X-14** · Sharada (72, Mysuru) · said on Fri 02 Apr 2027 · Hinglish  
Said: "Bangalore beti ke ghar jaa rahi hoon 14 se 20 April tak"  
Gold: type: travel; date: 2027-04-14; end_date: 2027-04-20  
Note: Trip from 14 to 20 April 2027.

**X-15** · Priya (32, Bengaluru) · said on Mon 11 Jan 2027  
Said: "walk with Arun every night 9:15"  
Gold: type: routine; times: 21:15; every_day: True  
Note: 'every night 9:15' = every day at 21:15.

**X-16** · Lakshmi (45, Chennai) · said on Sat 02 Jan 2027  
Said: "Draw kolam at the gate every day at 6 am"  
Gold: type: routine; times: 06:00; every_day: True  
Note: Every day at 06:00, no date.

**X-17** · Ramesh (52, Pune) · said on Mon 08 Feb 2027 · Hinglish  
Said: "Maa ki thyroid goli roz subah 7 baje khaali pet"  
Gold: type: medicine; times: 07:00; every_day: True  
Note: 'roz subah 7 baje' = every day at 07:00; it is his mother's medicine.

**X-18** · Arjun (20, Vellore) · said on Wed 06 Jan 2027  
Said: "Coding club meets every Fri and Sun at 7 pm"  
Gold: type: routine; times: 19:00; weekdays: Friday, Sunday  
Note: Two listed weekdays at 19:00.

**X-19** · Lakshmi (45, Chennai) · said on Wed 03 Feb 2027  
Said: "We're going to Madurai for Murali's cousin's wedding, 18 to 21 Feb"  
Gold: type: travel; date: 2027-02-18; end_date: 2027-02-21  
Note: Trip 18-21 Feb 2027.

**X-20** · Priya (32, Bengaluru) · said on Mon 11 Jan 2027  
Said: "Team standup every Monday to Friday at 9:30 am"  
Gold: type: routine; times: 09:30; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday  
Note: Weekday range Mon-Fri at 09:30.


### Group C: changes

**X-21** · Lakshmi (45, Chennai) · said on Thu 07 Jan 2027  
Context [0] (Mon 04 Jan 2027): "PTA meeting at Divya's school on 9 Jan at 10 am."  
Said: "PTA meeting postponed to 16th Jan, school sent msg"  
Gold: type: update; action: moved; changes: 0; result: date=2027-01-16  
Note: Moved from 9 to 16 Jan; time not mentioned, so unchanged.

**X-22** · Sharada (72, Mysuru) · said on Thu 18 Mar 2027 · Hinglish  
Context [0] (Mon 15 Mar 2027): "Eye checkup at the hospital on 22 March, 11 am"  
Said: "Eye checkup ab 29 March ko hai, doctor chutti pe hai"  
Gold: type: update; action: moved; changes: 0; result: date=2027-03-29  
Note: Moved from 22 to 29 March.

**X-23** · Arjun (20, Vellore) · said on Wed 10 Feb 2027  
Context [0] (Mon 08 Feb 2027): "OS assignment 3 due Friday 12 Feb"  
Said: "prof extended the OS assignment 3 deadline, now 19 feb"  
Gold: type: update; action: moved; changes: 0; result: date=2027-02-19  
Note: Deadline moved from 12 to 19 Feb.

**X-24** · Priya (32, Bengaluru) · said on Wed 03 Mar 2027  
Context [0] (Mon 01 Mar 2027): "Dentist appointment Sat 6 March at 5 pm"  
Said: "Dentist clinic called, Saturday appt is now at 11:30 am"  
Gold: type: update; action: moved; changes: 0; result: date=2027-03-06, times=11:30  
Note: Same Saturday (6 March), new time 11:30 instead of 17:00.

**X-25** · Ramesh (52, Pune) · said on Thu 15 Apr 2027 · Hinglish  
Context [0] (Mon 12 Apr 2027): "GST consultant Patil sir 20 tareekh ko shaam 4 baje shop pe aayenge"  
Said: "Patil sir ka time badal gaya, ab 20 ko subah 11 baje aayenge"  
Gold: type: update; action: moved; changes: 0; result: date=2027-04-20, times=11:00  
Note: Same day 20 April, time changed from 16:00 to 11:00.

**X-26** · Lakshmi (45, Chennai) · said on Tue 20 Apr 2027  
Context [0] (Sat 10 Apr 2027): "Murali's cousin's engagement on 25 April, function at 6 pm"  
Said: "Engagement function shifted to 7.30 pm, same day"  
Gold: type: update; action: moved; changes: 0; result: date=2027-04-25, times=19:30  
Note: Still 25 April, time now 19:30.

**X-27** · Priya (32, Bengaluru) · said on Thu 06 May 2027  
Context [0] (Sun 02 May 2027): "Pay Meena ₹2,800 for the saree on 10 May"  
Said: "Meena said pay her on the 15th instead"  
Gold: type: update; action: moved; changes: 0; result: date=2027-05-15  
Note: Payment moved from 10 to 15 May.

**X-28** · Arjun (20, Vellore) · said on Fri 12 Mar 2027 · Hinglish  
Context [0] (Wed 10 Mar 2027): "Rohit ko 1500 wapas dena hai Sunday 14 March ko"  
Said: "Rohit bola Sunday nahi, 17 March ko de dena instead"  
Gold: type: update; action: moved; changes: 0; result: date=2027-03-17  
Note: Repayment moved from 14 to 17 March; amount unchanged.

**X-29** · Sharada (72, Mysuru) · said on Mon 05 Apr 2027  
Context [0] (Sat 03 Apr 2027): "Temple visit with Shanta on Thursday 8 April"  
Said: "Shanta can't come Thursday, we'll go to the temple on Saturday 10th instead"  
Gold: type: update; action: moved; changes: 0; result: date=2027-04-10  
Note: Moved from Thu 8 to Sat 10 April.

**X-30** · Ramesh (52, Pune) · said on Thu 10 Jun 2027  
Context [0] (Tue 08 Jun 2027): "Pay Shinde traders ₹24,500 for oil and sugar stock by 18 June"  
Said: "Shinde bill corrected, it's ₹23,850 not 24,500"  
Gold: type: update; action: changed; changes: 0; result: amount=23850  
Note: Amount corrected to 23850.

**X-31** · Lakshmi (45, Chennai) · said on Tue 01 Jun 2027 · Hinglish  
Context [0] (Sat 02 Jan 2027): "Divya ki tuition fees 4500 rs har mahine 5 tareekh ko"  
Said: "Tuition sir ne fees badha di, ab 5000 rs mahina"  
Gold: type: update; action: changed; changes: 0; result: amount=5000  
Note: Monthly fee changed from 4500 to 5000; still on the 5th.

**X-32** · Priya (32, Bengaluru) · said on Mon 09 Aug 2027  
Context [0] (Wed 04 Aug 2027): "Electricity bill Rs.1,240 due 18 Aug"  
Said: "electricity bill was wrong, revised one is ₹980"  
Gold: type: update; action: changed; changes: 0; result: amount=980  
Note: Amount revised to 980; due date unchanged.

**X-33** · Arjun (20, Vellore) · said on Fri 14 May 2027  
Context [0] (Mon 10 May 2027): "I owe Sameer 2,000 for the Goa trip"  
Said: "paid Sameer 1200 of the 2000 today, rest later"  
Gold: type: update; action: part_paid; changes: 0; result: paid_amount=1200  
Note: 1200 of 2000 paid; 800 still owed.

**X-34** · Ramesh (52, Pune) · said on Sat 22 May 2027 · Hinglish  
Context [0] (Tue 18 May 2027): "Kulkarni supplier ko 15,000 dena hai 30 May tak"  
Said: "Kulkarni ko aaj 8k de diya, baaki baad mein"  
Gold: type: update; action: part_paid; changes: 0; result: paid_amount=8000  
Note: 8k = 8000 paid of 15000; rest pending.

**X-35** · Sharada (72, Mysuru) · said on Mon 14 Jun 2027  
Context [0] (Sat 05 Jun 2027): "Property tax ₹3,860 to pay before 30 June"  
Said: "Paid the full property tax today at the corporation office"  
Gold: type: update; action: paid; changes: 0; result: status=paid  
Note: Paid in full.

**X-36** · Lakshmi (45, Chennai) · said on Sat 03 Jul 2027  
Context [0] (Thu 01 Jul 2027): "Karthik's school van fees Rs 2,700 due 7 July"  
Said: "Paid Karthik's van fees today on gpay"  
Gold: type: update; action: paid; changes: 0; result: status=paid  
Note: Van fees paid; no part payment mentioned.

**X-37** · Priya (32, Bengaluru) · said on Tue 06 Jul 2027  
Context [0] (Fri 02 Jul 2027): "Team dinner Friday 9 July at 8 pm"  
Said: "Friday team dinner is cancelled, manager is travelling"  
Gold: type: update; action: cancelled; changes: 0; result: status=cancelled  
Note: Dinner cancelled.

**X-38** · Arjun (20, Vellore) · said on Thu 09 Sep 2027  
Context [0] (Mon 06 Sep 2027): "Robotics club ka workshop Saturday 11 Sept dopahar 3 baje"  
Said: "Robotics workshop on Saturday got cancelled"  
Gold: type: update; action: cancelled; changes: 0; result: status=cancelled  
Note: Workshop cancelled.

**X-39** · Ramesh (52, Pune) · said on Fri 19 Mar 2027  
Context [0] (Mon 08 Mar 2027): "Renew shop's trade licence before 31 March"  
Said: "Trade licence renewal done today"  
Gold: type: update; action: done; changes: 0; result: status=done  
Note: Task finished.

**X-40** · Sharada (72, Mysuru) · said on Tue 12 Jan 2027  
Context [0] (Fri 08 Jan 2027): "HbA1c blood test at the lab on 12 Jan morning, go fasting"  
Said: "Gave the blood sample for HbA1c this morning, that's done"  
Gold: type: update; action: done; changes: 0; result: status=done  
Note: Test done.


### Group K: kinds and money

**X-41** · Arjun (20, Vellore) · said on Wed 17 Feb 2027  
Said: "I owe Vikram ₹650 for the movie tickets, return by Sunday"  
Gold: type: bill; date: 2027-02-21; amount: 650  
Note: He owes money; said on Wed 17 Feb, so Sunday = 21 Feb.

**X-42** · Priya (32, Bengaluru) · said on Mon 15 Feb 2027 · Hinglish  
Said: "Arun ki behen ko 3,000 wapas dene hai, maine udhaar liya tha"  
Gold: type: bill; amount: 3000  
Note: She borrowed and must pay back 3000; no date given.

**X-43** · Ramesh (52, Pune) · said on Wed 28 Apr 2027  
Said: "I owe Deshmukh dairy Rs. 7,200 for last week's milk, settle on 3 May"  
Gold: type: bill; date: 2027-05-03; amount: 7200  
Note: He owes the dairy 7200, to pay on 3 May.

**X-44** · Lakshmi (45, Chennai) · said on Tue 09 Mar 2027 · Hinglish  
Said: "kal cylinder aayega, 915 rs cash ready rakhna"  
Gold: type: bill; date: 2027-03-10; amount: 915  
Note: Pay on the spot when the cylinder comes tomorrow (10 March).

**X-45** · Sharada (72, Mysuru) · said on Tue 11 May 2027  
Said: "Pay the plumber ₹600 cash when he finishes the work tomorrow"  
Gold: type: bill; date: 2027-05-12; amount: 600  
Note: Cash on the spot tomorrow = 12 May.

**X-46** · Arjun (20, Vellore) · said on Mon 23 Aug 2027  
Said: "keep 1.2k cash for the laundry guy, he collects on Thursday"  
Gold: type: bill; date: 2027-08-26; amount: 1200  
Note: 1.2k = 1200; said Mon 23 Aug, Thursday = 26 Aug.

**X-47** · Ramesh (52, Pune) · said on Fri 04 Jun 2027 · Hinglish  
Said: "Joshi kaka ka udhaar 2,350 baaki hai, 15 tareekh ko dega bola"  
Gold: type: receivable; date: 2027-06-15; amount: 2350  
Note: Customer owes Ramesh 2350, will pay on 15 June.

**X-48** · Arjun (20, Vellore) · said on Tue 05 Oct 2027  
Said: "Nikhil will return my 800 on Friday"  
Gold: type: receivable; date: 2027-10-08; amount: 800  
Note: Said Tue 5 Oct; Friday = 8 Oct; Arjun receives 800.

**X-49** · Priya (32, Bengaluru) · said on Fri 12 Nov 2027  
Said: "Refund of ₹1,349 for the returned shoes should come by 20 Nov"  
Gold: type: receivable; date: 2027-11-20; amount: 1349  
Note: Refund she will receive by 20 Nov.

**X-50** · Lakshmi (45, Chennai) · said on Wed 01 Sep 2027  
Said: "Murali's friend Suresh will give back the ₹5,000 he borrowed, on 6 Sept"  
Gold: type: receivable; date: 2027-09-06; amount: 5000  
Note: Money coming back to the family on 6 Sept.

**X-51** · Sharada (72, Mysuru) · said on Sat 20 Mar 2027  
Said: "FD interest of Rs 6,750 will be credited on 31 March"  
Gold: type: income; date: 2027-03-31; amount: 6750  
Note: Interest income on 31 March.

**X-52** · Priya (32, Bengaluru) · said on Thu 15 Apr 2027  
Said: "night shift allowance ₹4,000 comes with salary on 30 April"  
Gold: type: income; date: 2027-04-30; amount: 4000  
Note: Income of 4000 on 30 April.

**X-53** · Lakshmi (45, Chennai) · said on Mon 12 Apr 2027  
Said: "Parents must attend Karthik's open house at 11 am on Saturday 17 April"  
Gold: type: appointment; date: 2027-04-17; times: 11:00  
Note: Event at a fixed time, not a deadline.

**X-54** · Sharada (72, Mysuru) · said on Tue 06 Jul 2027 · Hinglish  
Said: "Electrician kal dopahar 3 baje aayega fan theek karne"  
Gold: type: appointment; date: 2027-07-07; times: 15:00  
Note: Someone coming tomorrow (7 July) at 15:00.

**X-55** · Ramesh (52, Pune) · said on Mon 15 Feb 2027  
Said: "Bank manager visiting the shop on 22 Feb at 12 noon for loan papers"  
Gold: type: appointment; date: 2027-02-22; times: 12:00  
Note: Visit at a fixed time.

**X-56** · Priya (32, Bengaluru) · said on Mon 13 Sep 2027  
Said: "Amma's cardiology follow-up Thursday 4:15pm"  
Gold: type: appointment; date: 2027-09-16; times: 16:15  
Note: Said Mon 13 Sept; Thursday = 16 Sept.

**X-57** · Arjun (20, Vellore) · said on Mon 18 Jan 2027 · Hinglish  
Said: "Internship form submit karna hai 25 Jan shaam 5 baje tak"  
Gold: type: task; date: 2027-01-25; times: 17:00  
Note: 'tak' = by; deadline 25 Jan 17:00.

**X-58** · Lakshmi (45, Chennai) · said on Thu 02 Dec 2027  
Said: "Divya's exam fees ₹1,850 must be paid by 15 Dec"  
Gold: type: bill; date: 2027-12-15; amount: 1850  
Note: Fee with a deadline of 15 Dec.

**X-59** · Ramesh (52, Pune) · said on Thu 06 May 2027  
Said: "file GST return by 20th of this month"  
Gold: type: task; date: 2027-05-20  
Note: Deadline task; 'this month' = May 2027.

**X-60** · Sharada (72, Mysuru) · said on Mon 08 Nov 2027  
Said: "Life certificate to be submitted at the bank by 30 Nov"  
Gold: type: task; date: 2027-11-30  
Note: Deadline task, no time.


### Group M: everyday mix

**X-61** · Priya (32, Bengaluru) · said on Tue 28 Sep 2027  
Said: "phone bill 599/- due on 7 Oct"  
Gold: type: bill; date: 2027-10-07; amount: 599  
Note: Bill with due date.

**X-62** · Lakshmi (45, Chennai) · said on Sat 20 Feb 2027 · Hinglish  
Said: "Divya ka science exam 4 March ko hai"  
Gold: type: exam; date: 2027-03-04  
Note: Exam on 4 March.

**X-63** · Sharada (72, Mysuru) · said on Sun 01 Aug 2027  
Said: "Grandson Aditya's birthday is on 19 August"  
Gold: type: important_date; date: 2027-08-19  
Note: Birthday.

**X-64** · Arjun (20, Vellore) · said on Wed 01 Dec 2027  
Said: "train to chennai on 23 dec, leaves Katpadi at 6:40 am"  
Gold: type: travel; date: 2027-12-23; times: 06:40  
Note: Train travel with departure time.

**X-65** · Ramesh (52, Pune) · said on Mon 01 Mar 2027  
Said: "Wifi password for the shop is written in the red diary"  
Gold: type: note  
Note: Information only; no date or time.

**X-66** · Priya (32, Bengaluru) · said on Sun 04 Apr 2027 · Hinglish  
Said: "Amma ki BP machine ka warranty card almirah ke upar wale drawer mein hai"  
Gold: type: note  
Note: Where something is kept; no date.

**X-67** · Sharada (72, Mysuru) · said on Wed 09 Jun 2027  
Said: "Dr. Hegde said cut down on rice at night"  
Gold: type: note  
Note: Advice to remember; no date or time to act on.

**X-68** · Lakshmi (45, Chennai) · said on Tue 26 Oct 2027  
Said: "Karthik's eye test at the clinic on 2 Nov at 4:30 pm"  
Gold: type: appointment; date: 2027-11-02; times: 16:30  
Note: Appointment.

**X-69** · Arjun (20, Vellore) · said on Mon 11 Oct 2027 · Hinglish  
Said: "kal tak hostel warden ko leave letter dena hai"  
Gold: type: task; date: 2027-10-12  
Note: 'kal tak' = by tomorrow, 12 Oct.

**X-70** · Ramesh (52, Pune) · said on Sun 03 Jan 2027  
Said: "Shop electricity bill ₹4,380, last date 12 Jan"  
Gold: type: bill; date: 2027-01-12; amount: 4380  
Note: Bill with last date.

**X-71** · Priya (32, Bengaluru) · said on Mon 01 Feb 2027  
Said: "Our wedding anniversary is on 14 Feb"  
Gold: type: important_date; date: 2027-02-14  
Note: Anniversary.

**X-72** · Lakshmi (45, Chennai) · said on Mon 10 May 2027  
Said: "Bus to Tirupati on 21 May at 10 pm"  
Gold: type: travel; date: 2027-05-21; times: 22:00  
Note: Travel at 22:00.

**X-73** · Sharada (72, Mysuru) · said on Tue 01 Jun 2027 · Hinglish  
Said: "Diabetologist ka appointment 9 June ko subah 10:30 baje"  
Gold: type: appointment; date: 2027-06-09; times: 10:30  
Note: Doctor visit 9 June 10:30.

**X-74** · Ramesh (52, Pune) · said on Tue 10 Aug 2027  
Said: "Call the rice supplier tomorrow about the new rate"  
Gold: type: task; date: 2027-08-11  
Note: Task for tomorrow = 11 Aug.

**X-75** · Arjun (20, Vellore) · said on Tue 20 Apr 2027  
Said: "Compiler design end sem on 3 May, 9:30am"  
Gold: type: exam; date: 2027-05-03; times: 09:30  
Note: Exam with start time.

**X-76** · Priya (32, Bengaluru) · said on Mon 15 Nov 2027  
Said: "Neha's wedding reception on 28 Nov at 7 pm"  
Gold: type: appointment; date: 2027-11-28; times: 19:00  
Note: Event at a time.

**X-77** · Lakshmi (45, Chennai) · said on Wed 14 Jul 2027  
Said: "Water tax Rs. 1,120 due on 31 Jul"  
Gold: type: bill; date: 2027-07-31; amount: 1120  
Note: Bill with due date.

**X-78** · Ramesh (52, Pune) · said on Mon 28 Jun 2027 · Hinglish  
Said: "Beta Sachin ki college fees 42,000 bharni hai 10 July tak"  
Gold: type: bill; date: 2027-07-10; amount: 42000  
Note: Fees he pays by 10 July.

**X-79** · Arjun (20, Vellore) · said on Mon 02 Aug 2027  
Said: "spare locker key is with Rahul in room 214"  
Gold: type: note  
Note: Where something is; no date.

**X-80** · Sharada (72, Mysuru) · said on Thu 25 Feb 2027  
Said: "Go to the bank on 3 March to renew the FD"  
Gold: type: task; date: 2027-03-03  
Note: Task on 3 March.

## Q1: Hinglish questions

### Q-01 · Priya (32, Bengaluru) · lookup
Asked on Wed 03 Mar 2027: **"Phone bill kab tak bharna hai?"**

Memories:
1. (Mon 01 Mar 2027) "Phone bill ₹649 due 9 March" → type: bill; date: 2027-03-09; amount: 649
2. (Mon 01 Mar 2027) "Electricity bill Rs 1,180 due 14 March" → type: bill; date: 2027-03-14; amount: 1180
3. (Mon 01 Mar 2027) "Dentist on Sat 6 March at 5 pm" → type: appointment; date: 2027-03-06; time: 17:00
4. (Tue 02 Mar 2027) "gym membership renewal 2500 by 31 March" → type: bill; date: 2027-03-31; amount: 2500
5. (Tue 02 Mar 2027) "Arun's birthday is 20 March" → type: important_date; date: 2027-03-20

Must include: date 2027-03-09  
Must not: date 2027-03-14, date 2027-03-31  
Allowed extra: none  
Note: Phone bill is due 9 March; electricity bill (14th) is a different bill.

### Q-02 · Priya (32, Bengaluru) · update
Asked on Wed 15 Sep 2027: **"Amma ka cardiology checkup kitne baje hai ab?"**

Memories:
1. (Mon 06 Sep 2027) "Amma's cardiology follow-up Thursday 16 Sept 4:15pm" → type: appointment; date: 2027-09-16; time: 16:15
2. (Mon 06 Sep 2027) "Team standup every Monday to Friday at 9:30 am" → type: routine; time: 09:30; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday
3. (Fri 10 Sep 2027) "Hospital called, Amma's cardiology appointment is now at 11 am, same day" → type: update; time: 11:00
4. (Fri 10 Sep 2027) "Gym every tue, thu and sat 6.30am" → type: routine; time: 06:30; weekdays: Tuesday, Thursday, Saturday
5. (Sun 12 Sep 2027) "Neha's sangeet on 16 Sept at 7 pm" → type: appointment; date: 2027-09-16; time: 19:00

Must include: time 11:00  
Must not: time 16:15, time 19:00  
Allowed extra: none  
Note: Moved from 16:15 to 11:00 on 16 Sept.

### Q-03 · Priya (32, Bengaluru) · lookup
Asked on Tue 04 May 2027: **"Meena ko saree ke kitne paise dene hai?"**

Memories:
1. (Tue 20 Apr 2027) "Arun ki behen ko 3,000 wapas dene hai" → type: bill; amount: 3000
2. (Sat 01 May 2027) "Refund of ₹1,349 for the shoes should come by 12 May" → type: receivable; date: 2027-05-12; amount: 1349
3. (Sat 01 May 2027) "Phone bill 599 due 7 May" → type: bill; date: 2027-05-07; amount: 599
4. (Sun 02 May 2027) "Pay Meena ₹2,800 for the saree on 10 May" → type: bill; date: 2027-05-10; amount: 2800
5. (Mon 03 May 2027) "Amma ki BP machine ka warranty card almirah mein hai" → type: note

Must include: amount 2800  
Must not: amount 3000, amount 1349  
Allowed extra: none  
Note: She owes Meena 2800 for the saree.

### Q-04 · Priya (32, Bengaluru) · update
Asked on Thu 12 Aug 2027: **"Bijli ka bill ab kitna hai?"**

Memories:
1. (Wed 04 Aug 2027) "Electricity bill Rs.1,240 due 18 Aug" → type: bill; date: 2027-08-18; amount: 1240
2. (Thu 05 Aug 2027) "Phone bill ₹599 due on 7 Sept" → type: bill; date: 2027-09-07; amount: 599
3. (Mon 09 Aug 2027) "electricity bill was wrong, revised one is ₹980" → type: update; amount: 980
4. (Tue 10 Aug 2027) "Water bill Rs 430 due 25 Aug" → type: bill; date: 2027-08-25; amount: 430
5. (Tue 10 Aug 2027) "Dinner with college gang on 14 Aug at 8 pm" → type: appointment; date: 2027-08-14; time: 20:00

Must include: amount 980  
Must not: amount 1240, amount 430  
Allowed extra: none  
Note: Revised from 1240 to 980.

### Q-05 · Lakshmi (45, Chennai) · update
Asked on Sun 10 Jan 2027: **"PTA meeting kis din hai ab?"**

Memories:
1. (Sat 02 Jan 2027) "Draw kolam at the gate every day at 6 am" → type: routine; time: 06:00; every_day: True
2. (Mon 04 Jan 2027) "PTA meeting at Divya's school on 9 Jan at 10 am." → type: appointment; date: 2027-01-09; time: 10:00
3. (Tue 05 Jan 2027) "Gas cylinder booked, delivery on 8 Jan" → type: bill; date: 2027-01-08
4. (Thu 07 Jan 2027) "PTA meeting postponed to 16th Jan, school sent msg" → type: update; date: 2027-01-16
5. (Thu 07 Jan 2027) "Karthik's unit test on 18 Jan" → type: exam; date: 2027-01-18

Must include: date 2027-01-16  
Must not: date 2027-01-09, date 2027-01-18  
Allowed extra: none  
Note: Postponed from 9 to 16 Jan.

### Q-06 · Lakshmi (45, Chennai) · lookup
Asked on Wed 14 Apr 2027: **"Karthik ka open house Saturday ko kitne baje hai?"**

Memories:
1. (Thu 01 Apr 2027) "Karthik ki tuition har Monday se Friday shaam 5 baje" → type: routine; time: 17:00; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday
2. (Sat 10 Apr 2027) "Murali's cousin's engagement on 25 April, function at 6 pm" → type: appointment; date: 2027-04-25; time: 18:00
3. (Sun 11 Apr 2027) "Divya's dance class Saturday 17 April at 4 pm" → type: appointment; date: 2027-04-17; time: 16:00
4. (Mon 12 Apr 2027) "Parents must attend Karthik's open house at 11 am on Saturday 17 April" → type: appointment; date: 2027-04-17; time: 11:00
5. (Tue 13 Apr 2027) "Water tax Rs 1,120 due 30 April" → type: bill; date: 2027-04-30; amount: 1120

Must include: time 11:00  
Must not: time 16:00, time 17:00  
Allowed extra: none  
Note: Open house is at 11:00; Divya's 4 pm class the same day is a different item.

### Q-07 · Lakshmi (45, Chennai) · update
Asked on Thu 03 Jun 2027: **"Divya ki tuition fees ab mahine ki kitni hai?"**

Memories:
1. (Sat 02 Jan 2027) "Divya ki tuition fees 4500 rs har mahine 5 tareekh ko" → type: bill; amount: 4500; day_of_month: 5
2. (Sat 02 Jan 2027) "Karthik's tuition fees ₹3,000 on the 10th of every month" → type: bill; amount: 3000; day_of_month: 10
3. (Sun 30 May 2027) "School van fees Rs 2,700 due 7 June" → type: bill; date: 2027-06-07; amount: 2700
4. (Tue 01 Jun 2027) "Tuition sir ne fees badha di, ab 5000 rs mahina" → type: update; amount: 5000
5. (Wed 02 Jun 2027) "Divya's maths olympiad on 12 June" → type: exam; date: 2027-06-12

Must include: amount 5000  
Must not: amount 4500, amount 3000  
Allowed extra: none  
Note: Raised from 4500 to 5000 a month.

### Q-08 · Lakshmi (45, Chennai) · lookup
Asked on Sun 05 Dec 2027: **"Divya ki exam fees kab tak bharni hai?"**

Memories:
1. (Thu 02 Dec 2027) "Divya's exam fees ₹1,850 must be paid by 15 Dec" → type: bill; date: 2027-12-15; amount: 1850
2. (Thu 02 Dec 2027) "Karthik's school trip money Rs 600 by 10 Dec" → type: bill; date: 2027-12-10; amount: 600
3. (Fri 03 Dec 2027) "Divya's preboards from 20 to 24 Dec" → type: exam; date: 2027-12-20; end_date: 2027-12-24
4. (Fri 03 Dec 2027) "Murali's niece's wedding on 12 Dec" → type: important_date; date: 2027-12-12
5. (Sat 04 Dec 2027) "Gas cylinder kal aayega, 915 rs cash ready rakhna" → type: bill; date: 2027-12-05; amount: 915
6. (Sat 04 Dec 2027) "Spare house key is with the neighbour aunty" → type: note

Must include: date 2027-12-15  
Must not: date 2027-12-10, date 2027-12-12  
Allowed extra: none  
Note: Exam fees due by 15 Dec.

### Q-09 · Ramesh (52, Pune) · update
Asked on Sat 12 Jun 2027: **"Shinde traders ko ab kitna dena hai?"**

Memories:
1. (Mon 08 Feb 2027) "Shop rent ₹18,000 to be paid on the 5th of every month" → type: bill; amount: 18000; day_of_month: 5
2. (Fri 04 Jun 2027) "Joshi kaka ka udhaar 2,350 baaki hai, 15 tareekh ko dega" → type: receivable; date: 2027-06-15; amount: 2350
3. (Tue 08 Jun 2027) "Pay Shinde traders ₹24,500 for oil and sugar stock by 18 June" → type: bill; date: 2027-06-18; amount: 24500
4. (Thu 10 Jun 2027) "Shinde bill corrected, it's ₹23,850 not 24,500" → type: update; amount: 23850
5. (Fri 11 Jun 2027) "Kulkarni ko 9,400 dena hai 25 June tak" → type: bill; date: 2027-06-25; amount: 9400

Must include: amount 23850  
Must not: amount 24500, amount 9400  
Allowed extra: none  
Note: Corrected from 24500 to 23850.

### Q-10 · Ramesh (52, Pune) · lookup
Asked on Tue 08 Jun 2027: **"Joshi kaka udhaar kis din lautayenge?"**

Memories:
1. (Mon 08 Feb 2027) "Maa ki thyroid goli roz subah 7 baje" → type: medicine; time: 07:00; every_day: True
2. (Fri 04 Jun 2027) "Joshi kaka ka udhaar 2,350 baaki hai, 15 tareekh ko dega bola" → type: receivable; date: 2027-06-15; amount: 2350
3. (Sat 05 Jun 2027) "Pawar bhau owes me ₹900, will pay on 20 June" → type: receivable; date: 2027-06-20; amount: 900
4. (Sat 05 Jun 2027) "Shop electricity bill ₹4,380, last date 12 June" → type: bill; date: 2027-06-12; amount: 4380
5. (Mon 07 Jun 2027) "Call the rice supplier tomorrow about the new rate" → type: task; date: 2027-06-08

Must include: date 2027-06-15  
Must not: date 2027-06-20, date 2027-06-12  
Allowed extra: none  
Note: Joshi will pay on 15 June; Pawar's 20 June is a different debtor.

### Q-11 · Ramesh (52, Pune) · update
Asked on Sat 20 Feb 2027: **"Bank manager kitne baje aa rahe hai?"**

Memories:
1. (Mon 08 Feb 2027) "Milk supplier Ganesh comes Mon–Sat at 6 am" → type: routine; time: 06:00; weekdays: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday
2. (Mon 15 Feb 2027) "Bank manager visiting the shop on 22 Feb at 12 noon for loan papers" → type: appointment; date: 2027-02-22; time: 12:00
3. (Tue 16 Feb 2027) "GST consultant Patil sir 24 Feb ko shaam 4 baje aayenge" → type: appointment; date: 2027-02-24; time: 16:00
4. (Thu 18 Feb 2027) "Bank wale ka call aaya, manager 22 ko 12 nahi, 3 baje dopahar aayenge" → type: update; time: 15:00
5. (Fri 19 Feb 2027) "Sachin's college fees ₹42,000 by 28 Feb" → type: bill; date: 2027-02-28; amount: 42000

Must include: time 15:00  
Must not: time 12:00, time 16:00  
Allowed extra: none  
Note: Moved from 12:00 to 15:00 on 22 Feb.

### Q-12 · Ramesh (52, Pune) · update
Asked on Mon 24 May 2027: **"Kulkarni ko aur kitna dena baaki hai?"**

Memories:
1. (Mon 08 Feb 2027) "Shop rent ₹18,000 on the 5th of every month" → type: bill; amount: 18000; day_of_month: 5
2. (Tue 18 May 2027) "Kulkarni supplier ko 15,000 dena hai 30 May tak" → type: bill; date: 2027-05-30; amount: 15000
3. (Wed 19 May 2027) "Shinde traders ₹6,200 by 2 June" → type: bill; date: 2027-06-02; amount: 6200
4. (Sat 22 May 2027) "Kulkarni ko aaj 8k de diya, baaki baad mein" → type: update; paid_amount: 8000
5. (Sun 23 May 2027) "Deshmukh dairy owes me a refund of ₹450 for spoilt packets" → type: receivable; amount: 450

Must include: amount 7000  
Must not: amount 6200  
Allowed extra: amount 7000  
Note: 15000 owed, 8000 paid, so 7000 left (allowed).

### Q-13 · Sharada (72, Mysuru) · lookup
Asked on Fri 05 Mar 2027: **"BP ki goli kitne baje leni hai?"**

Memories:
1. (Mon 04 Jan 2027) "Rs 32,400 pension comes on the 1st of every month" → type: income; amount: 32400; day_of_month: 1
2. (Tue 02 Mar 2027) "Metformin 500 daily, 8:30 am after breakfast and 8:30 pm after dinner" → type: medicine; time: 08:30; every_day: True
3. (Tue 02 Mar 2027) "BP ki goli roz raat 9 baje leni hai" → type: medicine; time: 21:00; every_day: True
4. (Tue 02 Mar 2027) "Thyroid tablet every day 6 am on empty stomach" → type: medicine; time: 06:00; every_day: True
5. (Wed 03 Mar 2027) "Temple with Shanta on 8 March" → type: appointment; date: 2027-03-08

Must include: time 21:00  
Must not: time 08:30, time 20:30, time 06:00  
Allowed extra: none  
Note: BP tablet every night at 21:00.

### Q-14 · Sharada (72, Mysuru) · update
Asked on Sat 20 Mar 2027: **"Eye checkup kis din hai ab?"**

Memories:
1. (Mon 15 Mar 2027) "Eye checkup at the hospital on 22 March, 11 am" → type: appointment; date: 2027-03-22; time: 11:00
2. (Mon 15 Mar 2027) "Lab blood test on 25 March, fasting" → type: appointment; date: 2027-03-25
3. (Thu 18 Mar 2027) "Eye checkup ab 29 March ko hai, doctor chutti pe hai" → type: update; date: 2027-03-29
4. (Fri 19 Mar 2027) "FD interest of Rs 6,750 will be credited on 31 March" → type: income; date: 2027-03-31; amount: 6750
5. (Fri 19 Mar 2027) "Granddaughter Meera's birthday on 27 March" → type: important_date; date: 2027-03-27

Must include: date 2027-03-29  
Must not: date 2027-03-22, date 2027-03-25  
Allowed extra: none  
Note: Moved from 22 to 29 March.

### Q-15 · Sharada (72, Mysuru) · lookup
Asked on Mon 22 Mar 2027: **"FD ka interest kitna aayega?"**

Memories:
1. (Mon 04 Jan 2027) "Rs 32,400 pension comes on the 1st of every month" → type: income; amount: 32400; day_of_month: 1
2. (Tue 02 Mar 2027) "BP ki goli roz raat 9 baje" → type: medicine; time: 21:00; every_day: True
3. (Sat 20 Mar 2027) "FD interest of Rs 6,750 will be credited on 31 March" → type: income; date: 2027-03-31; amount: 6750
4. (Sat 20 Mar 2027) "Property tax ₹3,860 to pay before 30 June" → type: bill; date: 2027-06-30; amount: 3860
5. (Sun 21 Mar 2027) "Pay the maid ₹2,500 on 31 March" → type: bill; date: 2027-03-31; amount: 2500

Must include: amount 6750  
Must not: amount 32400, amount 2500  
Allowed extra: none  
Note: FD interest is 6750 on 31 March.

### Q-16 · Sharada (72, Mysuru) · lookup
Asked on Thu 05 Aug 2027: **"Aditya ka birthday kab hai?"**

Memories:
1. (Fri 19 Mar 2027) "Granddaughter Meera's birthday is on 27 March" → type: important_date; date: 2027-03-27
2. (Sun 01 Aug 2027) "Grandson Aditya's birthday is on 19 August" → type: important_date; date: 2027-08-19
3. (Mon 02 Aug 2027) "Aditya's school annual day on 28 August at 5 pm" → type: appointment; date: 2027-08-28; time: 17:00
4. (Tue 03 Aug 2027) "Diabetologist ka appointment 12 Aug ko subah 10:30 baje" → type: appointment; date: 2027-08-12; time: 10:30
5. (Wed 04 Aug 2027) "Varamahalakshmi pooja at temple on 13 August" → type: important_date; date: 2027-08-13

Must include: date 2027-08-19  
Must not: date 2027-08-28, date 2027-03-27  
Allowed extra: none  
Note: Aditya's birthday is 19 Aug; annual day (28th) is a different item.

### Q-17 · Arjun (20, Vellore) · lookup
Asked on Sun 25 Apr 2027: **"Compiler design ka exam kab hai?"**

Memories:
1. (Wed 06 Jan 2027) "har mahine 10 tareekh ko mess fees 3200 rs" → type: bill; amount: 3200; day_of_month: 10
2. (Tue 20 Apr 2027) "Compiler design end sem on 3 May, 9:30am" → type: exam; date: 2027-05-03; time: 09:30
3. (Tue 20 Apr 2027) "DBMS end sem on 6 May at 2 pm" → type: exam; date: 2027-05-06; time: 14:00
4. (Wed 21 Apr 2027) "Compiler design lab record submit by 28 April" → type: task; date: 2027-04-28
5. (Wed 21 Apr 2027) "Nikhil will return my 800 on Friday" → type: receivable; date: 2027-04-23; amount: 800

Must include: date 2027-05-03  
Must not: date 2027-05-06, date 2027-04-28  
Allowed extra: none  
Note: Exam is 3 May; the 28 April item is the lab record deadline.

### Q-18 · Arjun (20, Vellore) · update
Asked on Mon 15 Feb 2027: **"OS assignment ki deadline ab kab hai?"**

Memories:
1. (Wed 06 Jan 2027) "Coding club meets every Fri and Sun at 7 pm" → type: routine; time: 19:00; weekdays: Friday, Sunday
2. (Mon 08 Feb 2027) "OS assignment 3 due Friday 12 Feb" → type: task; date: 2027-02-12
3. (Mon 08 Feb 2027) "CN assignment 2 due 18 Feb" → type: task; date: 2027-02-18
4. (Wed 10 Feb 2027) "prof extended the OS assignment 3 deadline, now 19 feb" → type: update; date: 2027-02-19
5. (Wed 10 Feb 2027) "I owe Vikram ₹650 for the movie tickets, return by Sunday" → type: bill; date: 2027-02-14; amount: 650

Must include: date 2027-02-19  
Must not: date 2027-02-12, date 2027-02-18  
Allowed extra: none  
Note: Extended from 12 to 19 Feb.

### Q-19 · Arjun (20, Vellore) · lookup
Asked on Mon 20 Dec 2027: **"Chennai wali train Katpadi se kitne baje nikalti hai?"**

Memories:
1. (Wed 01 Dec 2027) "train to chennai on 23 dec, leaves Katpadi at 6:40 am" → type: travel; date: 2027-12-23; time: 06:40
2. (Wed 01 Dec 2027) "Return train from Chennai to Katpadi on 30 Dec at 9:15 pm" → type: travel; date: 2027-12-30; time: 21:15
3. (Sun 05 Dec 2027) "Hostel fees ₹38,000 due 22 Dec" → type: bill; date: 2027-12-22; amount: 38000
4. (Tue 14 Dec 2027) "Keep 1.2k cash for the laundry guy, he collects on 21 Dec" → type: bill; date: 2027-12-21; amount: 1200
5. (Wed 15 Dec 2027) "spare locker key is with Rahul in room 214" → type: note
6. (Sat 18 Dec 2027) "Internship interview call on 22 Dec at 11 am" → type: appointment; date: 2027-12-22; time: 11:00

Must include: time 06:40  
Must not: time 21:15, time 11:00  
Allowed extra: none  
Note: Train to Chennai leaves Katpadi at 06:40 on 23 Dec.

### Q-20 · Arjun (20, Vellore) · update
Asked on Sun 16 May 2027: **"Sameer ko aur kitne paise dene baaki hai?"**

Memories:
1. (Mon 10 May 2027) "I owe Sameer 2,000 for the Goa trip" → type: bill; amount: 2000
2. (Tue 11 May 2027) "Rohit owes me 650 for the canteen, will give on 20 May" → type: receivable; date: 2027-05-20; amount: 650
3. (Wed 12 May 2027) "Compiler design end sem on 3 June, 9:30am" → type: exam; date: 2027-06-03; time: 09:30
4. (Fri 14 May 2027) "paid Sameer 1200 of the 2000 today, rest later" → type: update; paid_amount: 1200
5. (Sat 15 May 2027) "Mess fees 3200 rs on 10 June" → type: bill; date: 2027-06-10; amount: 3200

Must include: amount 800  
Must not: amount 650, amount 3200  
Allowed extra: amount 800  
Note: 2000 owed, 1200 paid, so 800 left (allowed).
