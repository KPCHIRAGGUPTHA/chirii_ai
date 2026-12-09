# S7b evaluation sets X2 and Q2: specification for the task writer

> **For the owner, before starting the fresh session.** Copy only this file into a new, empty folder outside the
> repository (for example `C:\dev\s7b_eval_writing\`), start a fresh Claude Code session in that folder, and ask it to
> follow this file. The session must not see the Chirii code, any other test set (including X1 and Q1), any training
> data or any results. Copy its three output files into `chirii/eval/` afterwards. The builder then only runs
> `python -m chirii.eval.check_s7_eval x2` (format check, no content changes); you review and edit, and commit before
> any S7b training data is checked for contamination and before any S7b training (`chirii/PLAN.md`, S7b).
>
> This is the X1/Q1 specification with only the set names and file names changed (owner, 9 December 2026).

---

## What you are writing

Chirii is a personal memory assistant for people in India. A person tells it things in plain sentences, in English,
Indian English or Hinglish ("My gas bill of ₹1,100 is due on 12 March", "Kal subah 10 baje dentist hai"). Chirii turns
each sentence into a memory item (what kind of thing it is, its date, time, amount, how it repeats) and later answers
questions from those items. It must never make anything up.

You are writing two test sets that will be run **once** to measure how well Chirii reads sentences and answers Hinglish
questions:

1. **X2: 80 sentences**, each with the memory item a careful reader would make from it.
2. **Q2: 20 Hinglish questions**, each with the memories it is asked about and rules to mark the answer.

General rules for both:

- **New situations in your own wording.** Do not copy the examples in this file. Write as real people type on a phone:
  short and long, casual, Indian English, typos now and then, amounts written in different ways (₹1,500, 1500 rs, Rs.
  1500, 1.5k).
- **Everything fictional.** Invented names and numbers; no real account numbers, phone numbers or ID numbers.
- **Fair and unambiguous.** A careful person must be able to read each sentence only one way. If it could mean two
  things, rewrite it.
- **Dates in 2027.** Each sentence has a `said_on` date (the day the person said it). Relative words ("tomorrow",
  "kal", "next Friday", "the 5th") are worked out from `said_on`; use them only when that is clear.

## The 5 people

All fictional; use them as the speakers, about a quarter of the sentences each.

1. **`priya`: Priya, 32, software tester in Bengaluru.** Rotating shifts, husband Arun, her mother (Amma) nearby; rent
   or a home loan, utility and phone bills, insurance, team calls, gym, doctor visits, friends' weddings.
2. **`lakshmi`: Lakshmi, 45, homemaker in Chennai.** Husband Murali; children Divya (Class 10) and Karthik (Class 6);
   school fees, tuition, PTA meetings, exams, the gas cylinder, household bills, relatives' functions.
3. **`ramesh`: Ramesh, 52, runs a kirana shop in Pune.** Suppliers and their payments, customers who owe him money
   (udhaar), GST, shop rent, electricity, his son's college fees, his mother's medicines.
4. **`sharada`: Sharada, 72, retired teacher in Mysuru.** Diabetes and BP medicines at set times, doctor and lab visits,
   pension, a fixed deposit, grandchildren's birthdays, temple visits.
5. **`arjun`: Arjun, 20, B.Tech student in a hostel in Vellore.** Classes and labs, assignments, exams, hostel and mess
   fees, money lent to or borrowed from friends, train tickets, club events, an internship.

## X2: 80 sentences in four groups of 20

**About 5 sentences in each group are Hinglish** (Hindi words in Latin letters mixed with English, as people type
them).

| Group | What it tests | Each group must include at least |
| :--- | :--- | :--- |
| **R: repeats and ranges** | Things that happen again and again, and things that last several days | 5 every day / every night / daily / roz; 3 a list of weekdays ("every Tue and Fri"); 3 a range of weekdays ("Monday to Friday", "Mon–Sat"); 3 a day of every month ("on the 10th of every month"); 2 more than one time a day ("at 8 am and 8 pm"); 3 a range of dates ("exams from 5 to 9 March") |
| **C: changes** | A later sentence that changes an earlier one | 3 moved or postponed to a new date; 3 a new time ("now at 4 pm"); 3 "instead" ("pay him on the 21st instead"); 3 a corrected or changed amount ("now ₹8,900"); 2 part paid ("paid ₹2,000 of it"); 2 paid in full; 2 cancelled; 2 done or finished |
| **K: kinds and money** | Who pays whom, and whether a time is an appointment or a deadline | 3 money the person owes someone ("I owe Ravi ₹800"); 3 money to keep ready or pay on the spot ("keep ₹905 cash for the gas delivery"); 4 money the person will receive ("Joshi owes me ₹1,200", "Rahul will return ₹500 on Friday", "refund of ₹640"); 2 income ("pension credited on the 1st"); 4 an appointment, someone coming or an event at a time ("electrician comes at 3 pm", "parents must attend at 11 am"); 4 a deadline ("submit the form by 5 pm", "fees due before the 15th") |
| **M: everyday mix** | Ordinary sentences with no repeat and no change | bills with due dates, appointments, birthdays, exams, travel, notes with no date (at least 3 notes), tasks |

Every sentence in group C changes **one earlier sentence**, which you give in the task's `context` (with its own
`said_on`, before the change). The other groups may also have `context` sentences (for example, a sentence said
earlier that the new one must not be confused with), but they don't need any.

### One line of `s7_x2.jsonl`

| Field | Value |
| :--- | :--- |
| `id` | `"X-01"` … `"X-80"`, in group order: R (X-01–X-20), C (X-21–X-40), K (X-41–X-60), M (X-61–X-80) |
| `group` | `"R"`, `"C"`, `"K"` or `"M"` |
| `persona` | one of the 5 people |
| `hinglish` | `true` or `false` |
| `context` | a list of earlier sentences, `[{"said": "...", "said_on": "YYYY-MM-DD"}]`, in the order they were said (may be `[]`, except in group C) |
| `said` | the sentence being tested, exactly as the person types it |
| `said_on` | `"YYYY-MM-DD"`, on or after every `context` date |
| `gold` | the memory item a careful reader makes (below) |
| `note` | one line for the human checker: why this is the right reading |

**`gold` for groups R, K and M:** the item the sentence itself makes. Leave out every field that doesn't apply; a field
left out means the reader must leave it empty.

| Field | Value |
| :--- | :--- |
| `type` | `bill` (the person pays), `task` (something to do, often by a deadline), `appointment` (happens at a time, or someone comes), `medicine`, `routine` (repeats on set days), `important_date` (birthday, anniversary, festival), `exam`, `travel`, `shift`, `income`, `receivable` (money the person will receive), or `note` (no date or time to act on) |
| `date` | `"YYYY-MM-DD"`; for a range, the first day |
| `end_date` | the last day of a range |
| `times` | every time said, `["08:00", "20:00"]`, 24-hour, earliest first |
| `amount` | rupees as a whole number (`1500`) |
| `day_of_month` | for "the 10th of every month": `10` |
| `weekdays` | for weekly things: `["Monday", "Thursday"]`, Monday first |
| `every_day` | `true` for every day / every night / daily / roz |

**`gold` for group C:** the change and what the earlier item looks like after it.

| Field | Value |
| :--- | :--- |
| `type` | `"update"` |
| `action` | `"moved"` (new date or time), `"changed"` (new amount), `"paid"` (paid in full), `"part_paid"`, `"cancelled"` or `"done"` |
| `changes` | the index in `context` of the sentence it changes (`0` for the first) |
| `result` | the changed item's new values: any of `date`, `times`, `amount`, `day_of_month`, `weekdays` (for moved or changed), `paid_amount` (for part_paid: the amount paid so far), or `status`: `"paid"`, `"cancelled"` or `"done"` |

### Example lines (format only: a different person; do not reuse them)

```json
{"id": "X-00", "group": "R", "persona": "example", "hinglish": false, "context": [], "said": "Thyroid tablet every morning at 6:30 before tea.", "said_on": "2027-03-02", "gold": {"type": "medicine", "times": ["06:30"], "every_day": true}, "note": "Every day at 6:30 am; no date."}
{"id": "X-00b", "group": "C", "persona": "example", "hinglish": false, "context": [{"said": "Car service on 14 March at 10 am.", "said_on": "2027-03-01"}], "said": "Car service garage called, they want it on the 16th instead, same time.", "said_on": "2027-03-05", "gold": {"type": "update", "action": "moved", "changes": 0, "result": {"date": "2027-03-16", "times": ["10:00"]}}, "note": "Moved from 14 to 16 March, still 10 am."}
```

## Q2: 20 Hinglish questions

Each task is one question asked by one of the 5 people (**4 per person**), about memories they told Chirii earlier.
The answer must give **what is asked: the date, the time, the amount, or the day**, from the memories only.

- **Mix:** at least 6 "when" (kab, kis din, kab tak), at least 4 "what time" (kitne baje), at least 4 "how much"
  (kitna, kitne paise), and the rest free. At least 5 of the 20 are about something that was **changed by a later
  sentence**; the question asks for the current value.
- **Hinglish:** every question mixes Hindi words with English the way people type ("Divya ki fees kab tak bharni hai?",
  "Dentist kitne baje hai kal?"). The memories may be English, Hinglish or mixed.
- Each task's memory has 5 to 12 sentences, including things the question is **not** about, so picking the right one
  matters.

### One line of `s7_q2.jsonl`

| Field | Value |
| :--- | :--- |
| `id` | `"Q-01"` … `"Q-20"` |
| `persona` | one of the 5 people |
| `type` | `"lookup"`, or `"update"` when a later sentence changed the thing asked about |
| `today` | `"YYYY-MM-DD"`: the day the question is asked |
| `question` | the question, exactly as typed |
| `memory` | `[{"said": "...", "said_on": "YYYY-MM-DD", "item": {...}}]` in the order said; `item` is as in X2's `gold` for groups R, K and M (with `time` for the first time instead of `times`), or for a change: `{"type": "update"}` plus the new values |
| `rules` | `must_include` (the facts the answer must contain) and `must_not` (wrong facts, such as the old value of a change or a similar item's date) |
| `allow` | extra dates or amounts the answer may mention (usually `[]`) |
| `note` | one line: the right answer and why |
| `scored` | `true` |

**Facts** in `must_include` and `must_not`: `{"date": "2027-03-12"}`, `{"time": "18:00"}`, `{"amount": 1860}`,
`{"text": ["phrase", "other phrase"]}`, or `{"any_of": [fact, ...], "min": 1}`.

Every date and amount a right answer needs must be in some `item` or in `allow`. The marker also rejects any date or
amount that isn't justified by the memories.

*(Added 4 December 2026.)* A memory item of type `"update"` that records a part payment may give it as `paid_amount`
(whole rupees), as in X2's change results: `{"type": "update", "paid_amount": 2000}`. It counts as a saved amount, like
`amount`. `paid_amount` is allowed only in an `update` item.

```json
{"id": "Q-00", "persona": "example", "type": "update", "today": "2027-04-10", "question": "Car service ab kis din hai?", "memory": [{"said": "Car service on 14 April at 10 am.", "said_on": "2027-04-01", "item": {"type": "appointment", "date": "2027-04-14", "time": "10:00"}}, {"said": "Garage called, car service moved to 16 April, same time.", "said_on": "2027-04-05", "item": {"type": "update", "date": "2027-04-16"}}, {"said": "Gas bill ₹980 due 18 April.", "said_on": "2027-04-06", "item": {"type": "bill", "date": "2027-04-18", "amount": 980}}], "rules": {"must_include": [{"date": "2027-04-16"}], "must_not": [{"date": "2027-04-14"}]}, "allow": [], "note": "Moved from 14 to 16 April.", "scored": true}
```

## Output files

1. **`s7_x2.jsonl`**: 80 lines, X-01 to X-80, in group order.
2. **`s7_q2.jsonl`**: 20 lines, Q-01 to Q-20.
3. **`S7B_EVAL.md`**: both sets, readable: for each, the person, `said_on` or `today` (with weekday), the context or
   memories, the sentence or question, the gold item or rules in words, and the note.

## Before you finish

- X2: 80 lines, 20 per group, the minimum counts above met, about 5 Hinglish per group; every C sentence has its earlier
  sentence in `context` with an earlier `said_on`.
- Every `gold` value is said in the sentence or follows from it and `said_on`. Nothing in the sentence is left out of
  `gold`.
- Q2: 20 lines, 4 per person, the mix above, every question Hinglish, at least 5 about a change.
- Every date and amount a right Q2 answer needs is in an `item` or in `allow`.
- Valid JSON on every line (UTF-8; ₹ is fine).
