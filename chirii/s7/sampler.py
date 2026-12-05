"""
Code samples a fictional memory item for each S7 target type and fixes its values; the 7B writer only phrases it.
Each sample has the item (the training target), a brief for the writer, and the exact phrases the sentence must use
(so that code can verify the sentence says exactly the item). Types follow chirii/PLAN.md, S7 "Target types".
Fictional names and values only.
"""

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from chirii.s7.reader import WEEKDAYS

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
NAMES = ["Ravi", "Suresh", "Meena", "Kavya", "Anil", "Deepa", "Farhan", "Joseph", "Lalitha", "Mohan", "Nisha", "Pooja",
         "Rahul", "Sanjay", "Tara", "Usha", "Vikram", "Yusuf", "Zoya", "Imran", "Gita", "Harish", "Bhavna", "Chetan",
         "Dinesh", "Esther", "Govind", "Hema", "Irfan", "Jaya", "Kiran", "Latha", "Manoj", "Nandini", "Omkar", "Pradeep"]
SURNAMES = ["Kulkarni", "Iyer", "Reddy", "Shinde", "Pillai", "Nair", "Gowda", "Desai", "Bhat", "Menon", "Joshi", "Rao",
            "Patil", "Sawant", "Pawar", "Naidu", "Hegde", "Shetty", "Chavan", "Kamath"]
SUPPLIERS = ["Lakshmi Traders", "Balaji Agencies", "Sai Distributors", "Ganesh Stores", "Shree Dairy", "Om Enterprises",
             "Krishna Oil Depot", "Mahalaxmi Wholesale", "Annapurna Flour Mill", "Vinayak Packaging"]
BILLS = ["electricity bill", "water bill", "gas cylinder", "broadband bill", "mobile recharge", "credit card bill",
         "society maintenance", "school fees", "tuition fees", "hostel fee", "mess fee", "health insurance premium",
         "bike insurance", "LIC premium", "property tax", "DTH recharge", "newspaper bill", "milk bill", "home loan EMI",
         "car loan EMI", "rent", "exam fee", "bus pass", "gym membership"]
APPOINTMENTS = ["dentist appointment", "eye check-up", "blood test at the lab", "doctor visit", "physiotherapy session",
                "parent-teacher meeting", "team call", "bank visit", "car service", "electrician visit", "plumber visit",
                "interview", "society meeting", "haircut", "vaccination for the baby", "passport office visit",
                "project review", "music class", "dance recital", "temple visit"]
COMERS = ["electrician", "plumber", "carpenter", "AC repair man", "courier", "gas delivery man", "cable guy",
          "pest control team", "painter", "water purifier technician"]
TASKS = ["submit the project report", "file the GST return", "renew the passport", "book train tickets",
         "pay the advance for the hall", "send the documents to the bank", "submit the scholarship form",
         "return the library books", "complete the KYC", "upload the assignment", "get the certificate attested",
         "apply for the leave", "book the gas cylinder"]
MEDICINES = ["Metformin 500", "Telmisartan 40", "Thyronorm 50", "Atorvastatin 10", "Pantoprazole 40", "Vitamin D3",
             "Calcium tablet", "Amlodipine 5", "Glimepiride 1", "iron tablet"]
ROUTINES = ["gym", "yoga class", "swimming", "tuition", "cricket practice", "music class", "badminton coaching",
            "office cab", "morning walk", "evening classes", "college lectures", "Hindi class", "abacus class"]
RANGES = [("exams", "exam"), ("semester exams", "exam"), ("night shift", "shift"), ("training workshop", "appointment"),
          ("office offsite", "appointment"), ("sports meet", "appointment"), ("school holidays", "important_date"),
          ("relatives' visit", "important_date"), ("cousin's wedding functions", "important_date")]
DATES_KIND = [("important_date", "birthday"), ("important_date", "wedding anniversary"), ("important_date", "naming ceremony"),
              ("exam", "semester exam"), ("exam", "unit test"), ("travel", "train to Chennai"), ("travel", "flight to Delhi"),
              ("travel", "bus to Pune"), ("shift", "night shift")]
NOTES = ["the Wi-Fi password is on the back of the router", "Amma prefers the blue saree for the function",
         "the spare key is with the neighbour", "the plumber's number is saved as 'Plumber Raju'",
         "the warranty card is in the steel cupboard", "Dr. said to drink more water and walk daily",
         "the locker number at the bank is with Murali", "the car insurance papers are in the glovebox"]


@dataclass
class Sample:
    type_name: str
    lang: str                       # en, in (Indian English) or hi (Hinglish)
    said_on: date
    item: Dict[str, Any]            # the reader's target (chirii.s7.reader fields)
    brief: str                      # what the sentence says, for the writer
    phrases: List[str]              # exact phrases the sentence must contain
    earlier: Optional["Sample"] = None   # for an update: the sentence it changes
    must_not: List[str] = field(default_factory=list)   # words that would change the meaning


def said_on_day(rng: random.Random) -> date:
    return date(2026, 1, 1) + timedelta(days=rng.randrange(0, 4 * 365))


def date_phrase(rng: random.Random, d: date, said_on: date) -> str:
    if d == said_on + timedelta(days=1) and rng.random() < 0.3:
        return "tomorrow"
    style = rng.randrange(3)
    suffix = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}.get(d.day, "th")
    month = MONTHS[d.month - 1] if rng.random() < 0.6 else MONTHS[d.month - 1][:3]
    return [f"{d.day} {month}", f"{month} {d.day}", f"{d.day}{suffix} {month}"][style]


def time_value(rng: random.Random) -> str:
    return f"{rng.choice([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]):02d}:{rng.choice(['00', '00', '30', '15', '45']):s}"


def time_phrase(rng: random.Random, hhmm: str, lang: str) -> str:
    h, m = int(hhmm[:2]), hhmm[3:]
    h12 = h % 12 or 12
    if lang == "hi" and m == "00" and rng.random() < 0.6:
        part = "subah" if h < 12 else "dopahar" if h < 16 else "shaam" if h < 20 else "raat"
        return f"{part} {h12} baje"
    if hhmm == "12:00" and rng.random() < 0.5:
        return "12 noon"
    suffix = "am" if h < 12 else "pm"
    sep = ":" if rng.random() < 0.8 else "."
    return f"{h12} {suffix}" if m == "00" else f"{h12}{sep}{m} {suffix}"


def amount_value(rng: random.Random, low: int, high: int) -> int:
    step = 50 if high <= 5000 else 100
    return rng.randrange(low // step, high // step + 1) * step


def amount_phrase(rng: random.Random, a: int) -> str:
    styles = [f"₹{a:,}", f"₹{a}", f"{a} rs", f"Rs. {a}", f"Rs {a:,}"]
    if a >= 1000 and a % 100 == 0 and a < 100000:
        styles.append(f"{a / 1000:g}k")
    return rng.choice(styles)


SMALL_BILLS = {"water bill", "gas cylinder", "broadband bill", "mobile recharge", "DTH recharge", "newspaper bill",
               "milk bill", "bus pass", "electricity bill", "gym membership", "society maintenance"}


def bill_range(what: str):
    """Realistic amounts: household bills are small, fees, premiums, EMIs and suppliers larger."""
    if what in SMALL_BILLS:
        return (150, 4000)
    if what in SUPPLIERS:
        return (2000, 60000)
    return (1500, 45000)


def ahead(rng: random.Random, said_on: date, lo: int = 1, hi: int = 60) -> date:
    return said_on + timedelta(days=rng.randrange(lo, hi))


def person(rng: random.Random) -> str:
    return rng.choice(NAMES) + ("" if rng.random() < 0.6 else " " + rng.choice(SURNAMES))


LANG_NOTE = {"en": "plain English", "in": "Indian English, casual, as typed on a phone (a small typo is fine)",
             "hi": "Hinglish: Hindi words in Latin letters mixed with English (like 'hai', 'ko', 'ka', 'kal', 'tak', 'dena hai')"}


# ---------------------------------------------------------------- the types

def t_daily(rng, lang, said_on):
    med = rng.random() < 0.6
    what = rng.choice(MEDICINES) if med else rng.choice(["morning walk", "evening prayer", "water the plants", "feed the dog"])
    times = sorted({time_value(rng) for _ in range(rng.choice([1, 1, 2]))})
    words = rng.choice(["every day", "daily", "every morning" if times[0] < "12:00" else "every night"]) if lang != "hi" else rng.choice(["roz", "har din", "daily"])
    phrases = [words] + [time_phrase(rng, t, lang) for t in times]
    item = {"kind": "medicine" if med else "routine", "time": times[0], "extra_times": times[1:], "every_day": True}
    return Sample("repeat_daily", lang, said_on, item, f"{what}, {words}, at {' and '.join(phrases[1:])}", phrases)


def t_weekdays(rng, lang, said_on):
    days = sorted(rng.sample(WEEKDAYS, rng.choice([1, 2, 2, 3])), key=WEEKDAYS.index)
    t = time_value(rng)
    what = rng.choice(ROUTINES)
    words = "every " + (" and ".join(days) if len(days) <= 2 else ", ".join(days[:-1]) + " and " + days[-1])
    tp = time_phrase(rng, t, lang)
    return Sample("repeat_weekdays", lang, said_on, {"kind": "routine", "time": t, "weekdays": days},
                  f"{what} {words} at {tp}", [words, tp])


def t_weekday_range(rng, lang, said_on):
    a = rng.choice([0, 0, 0, 1])
    b = rng.choice([4, 5]) if a == 0 else 5
    days = WEEKDAYS[a:b + 1]
    t = time_value(rng)
    words = rng.choice([f"every {WEEKDAYS[a]} to {WEEKDAYS[b]}", f"every {WEEKDAYS[a][:3]}-{WEEKDAYS[b][:3]}"])
    if (a, b) == (0, 4) and rng.random() < 0.3:
        words = "every weekday"
    tp = time_phrase(rng, t, lang)
    return Sample("repeat_weekday_range", lang, said_on, {"kind": "routine", "time": t, "weekdays": days},
                  f"{rng.choice(ROUTINES)} {words} at {tp}", [words, tp])


def t_monthly(rng, lang, said_on):
    day = rng.choice([1, 2, 3, 5, 5, 7, 10, 10, 12, 15, 20, 25, 28])
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(day, "th")
    what = rng.choice(["rent", "home loan EMI", "tuition fees", "maid's salary", "society maintenance", "SIP", "milk bill"])
    a = amount_value(rng, 500, 30000)
    ap = amount_phrase(rng, a)
    words = f"on the {day}{suffix} of every month" if lang != "hi" else rng.choice([f"har mahine {day} tareekh ko", f"every month {day}{suffix} ko"])
    return Sample("repeat_monthly", lang, said_on, {"kind": "bill", "amount": a, "day_of_month": day},
                  f"{what} of {ap}, {words}", [ap, words])


def t_range(rng, lang, said_on):
    start = ahead(rng, said_on, 3, 70)
    end = start + timedelta(days=rng.randrange(2, 8))
    what, kind = rng.choice(RANGES)
    if start.month == end.month:
        words = f"from {start.day} to {end.day} {MONTHS[start.month - 1]}"
    else:
        words = f"from {start.day} {MONTHS[start.month - 1]} to {end.day} {MONTHS[end.month - 1]}"
    return Sample("range", lang, said_on, {"kind": kind, "date": start.isoformat(), "end_date": end.isoformat()},
                  f"{what} {words}", [words])


def base_event(rng, lang, said_on):
    """An earlier sentence an update can change: a dated appointment or bill."""
    if rng.random() < 0.5:
        d, t = ahead(rng, said_on, 3, 40), time_value(rng)
        what = rng.choice(APPOINTMENTS)
        dp, tp = date_phrase(rng, d, said_on), time_phrase(rng, t, lang)
        return Sample("plain_appointment", lang, said_on, {"kind": "appointment", "date": d.isoformat(), "time": t},
                      f"{what} on {dp} at {tp}", [dp, tp]), what
    what = rng.choice(BILLS + SUPPLIERS)
    d, a = ahead(rng, said_on, 3, 40), amount_value(rng, *bill_range(what))
    dp, ap = date_phrase(rng, d, said_on), amount_phrase(rng, a)
    return Sample("plain_bill", lang, said_on, {"kind": "bill", "date": d.isoformat(), "amount": a},
                  f"{what} of {ap} due {dp}", [ap, dp]), what


def t_update(rng, lang, said_on):
    first_on = said_on - timedelta(days=rng.randrange(2, 15))
    earlier, what = base_event(rng, rng.choice(["en", "in"]), first_on)
    e = earlier.item
    choice = rng.choice(["moved_date", "moved_time", "instead", "changed", "paid", "part_paid", "cancelled", "done"]
                        if e["kind"] == "bill" or "amount" in e else ["moved_date", "moved_time", "instead", "cancelled", "done"])
    if choice == "moved_time" and "time" not in e:
        choice = "moved_date"
    if choice in ("changed", "paid", "part_paid") and "amount" not in e:
        choice = "moved_date"
    if choice in ("moved_date", "instead"):
        new = date.fromisoformat(e["date"]) + timedelta(days=rng.choice([-3, -2, 1, 2, 3, 5, 7]))
        dp = date_phrase(rng, new, said_on)
        word = rng.choice(["moved to", "postponed to", "shifted to", "rescheduled to"]) if choice == "moved_date" else "instead"
        item = {"kind": "update", "date": new.isoformat(), "action": "moved"}
        brief = f"{what} is now on {dp} ({word})" + (", same time" if "time" in e else "")
        return Sample(f"update_{choice}", lang, said_on, item, brief, [dp] + (["instead"] if choice == "instead" else []), earlier)
    if choice == "moved_time":
        t = time_value(rng)
        while t == e["time"]:
            t = time_value(rng)
        tp = time_phrase(rng, t, lang)
        return Sample("update_moved_time", lang, said_on, {"kind": "update", "time": t, "action": "moved"},
                      f"{what} is now at {tp}, same day", [tp], earlier)
    if choice == "changed":
        a = e["amount"] + rng.choice([-1, 1]) * amount_value(rng, 50, max(100, e["amount"] // 3))
        a = max(50, a)
        ap = amount_phrase(rng, a)
        return Sample("update_changed_amount", lang, said_on, {"kind": "update", "amount": a, "action": "changed"},
                      f"the {what} amount was {rng.choice(['corrected', 'revised', 'reduced' if a < e['amount'] else 'increased'])}, now {ap}, same due date",
                      [ap], earlier, must_not=["paid"])
    if choice == "paid":
        return Sample("update_paid", lang, said_on, {"kind": "update", "action": "paid"},
                      f"paid the {what} in full {rng.choice(['today', 'just now', 'this morning'])}", ["paid"], earlier)
    if choice == "part_paid":
        a = amount_value(rng, 100, max(150, e["amount"] // 2))
        ap = amount_phrase(rng, a)
        return Sample("update_part_paid", lang, said_on, {"kind": "update", "amount": a, "action": "part_paid"},
                      f"paid {ap} of the {what} today, the rest later", ["paid", ap], earlier)
    if choice == "cancelled":
        return Sample("update_cancelled", lang, said_on, {"kind": "update", "action": "cancelled"},
                      f"the {what} is cancelled", [rng.choice(["cancelled", "called off"])], earlier)
    return Sample("update_done", lang, said_on, {"kind": "update", "action": "done"},
                  f"the {what} is done/finished {rng.choice(['today', 'already'])}", [], earlier)


def t_owe_by_me(rng, lang, said_on):
    who, a = person(rng), amount_value(rng, 100, 5000)
    ap = amount_phrase(rng, a)
    if rng.random() < 0.5:
        d = ahead(rng, said_on, 2, 30)
        dp = date_phrase(rng, d, said_on)
        return Sample("owe_by_me", lang, said_on, {"kind": "bill", "date": d.isoformat(), "amount": a},
                      f"the person owes {who} {ap} and must return it by {dp}", [ap, dp, who.split()[0]], must_not=["owes me"])
    return Sample("owe_by_me", lang, said_on, {"kind": "bill", "amount": a},
                  f"the person owes {who} {ap} (they borrowed it)", [ap, who.split()[0]], must_not=["owes me"])


def t_keep_ready(rng, lang, said_on):
    d, a = ahead(rng, said_on, 1, 15), amount_value(rng, 200, 3000)
    dp, ap = date_phrase(rng, d, said_on), amount_phrase(rng, a)
    what = rng.choice(["gas cylinder delivery", "milk man's monthly payment", "courier cash on delivery", "grocery delivery",
                       "maid's advance", "tailor's charges at pickup"])
    return Sample("keep_ready", lang, said_on, {"kind": "bill", "date": d.isoformat(), "amount": a},
                  f"{what} on {dp}: keep {ap} cash ready to pay", [dp, ap], must_not=["owes me", "return"])


def t_receivable(rng, lang, said_on):
    who, a = person(rng), amount_value(rng, 200, 20000)
    ap = amount_phrase(rng, a)
    style = rng.randrange(3)
    if style == 0:
        return Sample("receivable", lang, said_on, {"kind": "receivable", "amount": a},
                      f"{who} owes the person {ap} (udhaar)", [ap, who.split()[0]])
    d = ahead(rng, said_on, 2, 30)
    dp = date_phrase(rng, d, said_on)
    if style == 1:
        return Sample("receivable", lang, said_on, {"kind": "receivable", "date": d.isoformat(), "amount": a},
                      f"{who} will return {ap} to the person on {dp}", [ap, dp, who.split()[0]])
    return Sample("receivable", lang, said_on, {"kind": "receivable", "date": d.isoformat(), "amount": a},
                  f"a refund of {ap} from {rng.choice(['Flipkart', 'the airline', 'the bank', 'the school', 'the insurance company'])} is due to the person by {dp}",
                  [ap, dp])


def t_income(rng, lang, said_on):
    day, a = rng.choice([1, 1, 5, 7, 25, 28, 30]), amount_value(rng, 8000, 90000)
    suffix = {1: "st"}.get(day, "th")
    what = rng.choice(["salary", "pension", "rent from the tenant", "interest from the FD"])
    ap = amount_phrase(rng, a)
    words = f"on the {day}{suffix} of every month"
    return Sample("income", lang, said_on, {"kind": "income", "amount": a, "day_of_month": day},
                  f"{what} of {ap} comes in {words}", [ap, words])


def t_appointment(rng, lang, said_on):
    d, t = ahead(rng, said_on, 1, 40), time_value(rng)
    dp, tp = date_phrase(rng, d, said_on), time_phrase(rng, t, lang)
    if rng.random() < 0.5:
        who = rng.choice(COMERS)
        return Sample("someone_comes", lang, said_on, {"kind": "appointment", "date": d.isoformat(), "time": t},
                      f"the {who} comes to the house on {dp} at {tp}", [dp, tp], must_not=["by ", "before", "due"])
    what = rng.choice(APPOINTMENTS)
    extra = rng.choice(["", ", parents must attend", ", I have to be there", ", fasting"])
    return Sample("appointment", lang, said_on, {"kind": "appointment", "date": d.isoformat(), "time": t},
                  f"{what} on {dp} at {tp}{extra}", [dp, tp], must_not=["by ", "before", "due"])


def t_deadline(rng, lang, said_on):
    d = ahead(rng, said_on, 1, 40)
    dp = date_phrase(rng, d, said_on)
    what = rng.choice(TASKS)
    if rng.random() < 0.4:
        t = time_value(rng)
        tp = time_phrase(rng, t, lang)
        return Sample("deadline", lang, said_on, {"kind": "task", "date": d.isoformat(), "time": t},
                      f"must {what} by {dp}, {tp} (a deadline)", [dp, tp, "by"])
    return Sample("deadline", lang, said_on, {"kind": "task", "date": d.isoformat()},
                  f"must {what} by {dp} (a deadline)", [dp, rng.choice(["by", "before", "last date"])])


def t_plain_bill(rng, lang, said_on):
    return base_event(rng, lang, said_on)[0] if rng.random() < 0.5 else _bill(rng, lang, said_on)


def _bill(rng, lang, said_on):
    what = rng.choice(BILLS)
    d, a = ahead(rng, said_on, 2, 45), amount_value(rng, *bill_range(what))
    dp, ap = date_phrase(rng, d, said_on), amount_phrase(rng, a)
    return Sample("plain_bill", lang, said_on, {"kind": "bill", "date": d.isoformat(), "amount": a},
                  f"{what} of {ap} due {dp}", [ap, dp])


def t_dated(rng, lang, said_on):
    kind, what = rng.choice(DATES_KIND)
    d = ahead(rng, said_on, 2, 120)
    dp = date_phrase(rng, d, said_on)
    who = person(rng).split()[0]
    label = f"{who}'s {what}" if kind == "important_date" else what
    return Sample("dated_" + kind, lang, said_on, {"kind": kind, "date": d.isoformat()}, f"{label} on {dp}", [dp])


def t_note(rng, lang, said_on):
    return Sample("note", lang, said_on, {"kind": "note"}, rng.choice(NOTES) + " (no date, no time, no amount)", [])


TYPES: List[Tuple[str, Callable, int]] = [   # name, builder, weight (out of 100)
    ("repeat_daily", t_daily, 9), ("repeat_weekdays", t_weekdays, 6), ("repeat_weekday_range", t_weekday_range, 5),
    ("repeat_monthly", t_monthly, 5), ("range", t_range, 6), ("update", t_update, 22), ("owe_by_me", t_owe_by_me, 5),
    ("keep_ready", t_keep_ready, 5), ("receivable", t_receivable, 7), ("income", t_income, 3),
    ("appointment", t_appointment, 9), ("deadline", t_deadline, 7), ("plain_bill", t_plain_bill, 5),
    ("dated", t_dated, 4), ("note", t_note, 2),
]


def sample(rng: random.Random, only: Optional[List[str]] = None) -> Sample:
    """One sample; `only` limits the draw to these type names (a top-up of types the verifier had under-kept)."""
    pool = [t for t in TYPES if only is None or t[0] in only]
    if not pool:
        raise ValueError(f"no such types: {only}")
    name, build, _ = rng.choices(pool, weights=[w for _, _, w in pool])[0]
    lang = rng.choices(["en", "in", "hi"], weights=[45, 35, 20])[0]
    return build(rng, lang, said_on_day(rng))
