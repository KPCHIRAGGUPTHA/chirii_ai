"""
Code checks every sentence the 7B writes (chirii/PLAN.md, S7 "Verification by code"). A sentence is kept only if it
says exactly the item code fixed: every date, time, amount, weekday, day of the month and repeat in the target is in
the sentence (or follows from it and the day it was said), and the sentence says no other date, time or amount. Words
for owing, receiving and deadlines must fit the kind. Returns the problems; an empty list means the sentence is kept.
"""

import re
from datetime import date, timedelta
from typing import Any, Dict, List, Tuple

from chirii.app.memory.extract import find_times
from chirii.app.memory.hybrid import grounded_dates, grounded_days_of_month, grounded_times
from chirii.eval.check_s7_eval import amounts_in as grounded_amounts   # only amounts written as money (₹, rs, k, lakh)
from chirii.s7.reader import WEEKDAYS
from chirii.s7.sampler import Sample

MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_WORDS = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\b|\b{MONTH}\s+\d{{1,2}}\b|\b(today|tomorrow|tonight|kal|parso|aaj|"
                        r"day after|next week|this week|next month|this month)\b", re.I)
MONTH_DATE = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\b|\b{MONTH}\s+\d{{1,2}}\b", re.I)
kind_of = lambda item: item.get("kind")
WEEKDAY_WORD = re.compile(r"\b(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(day)?s?\b", re.I)
DAILY = re.compile(r"\b(every ?day|daily|every (morning|night|evening)|roz|rozana|har din|har roz|each day)\b", re.I)
# "mon" must not be the start of "month" (bug found 5 Dec: every monthly sentence was rejected as weekly)
EVERY_WEEKDAY = re.compile(r"\b(every|har)\s+(mon(?!th)|tue|wed|thu|fri|sat|sun|week)", re.I)
OWED_TO_ME = re.compile(r"\bowes? me\b|\bwill (return|pay back|give back)\b.*\b(me|mujhe)\b|\bmujhe\b.*\b(lena|milne|wapas)\b|"
                        r"\brefund\b|\breturn(ing)? (it|the money|my)\b", re.I)
I_OWE = re.compile(r"\bi owe\b|\bi (have to|need to|must) (pay|return|give)\b|\bmujhe\b.*\b(dena|dene|lautana|wapas karna)\b|"
                   r"\b(keep|rakhna|rakhni|ready)\b|\bborrowed\b|\bto pay\b|\bpay\b", re.I)
DEADLINE = re.compile(r"\b(by|before|last date|deadline|tak|till|until|latest)\b", re.I)


def _contains(text: str, phrase: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", s.lower().replace("₹ ", "₹")).strip()
    return norm(phrase) in norm(text)


def problems(sample: Sample, sentence: str) -> List[str]:
    out: List[str] = []
    s = sentence.strip()
    if not s or len(s) > 300 or "\n" in s:
        return ["empty, multi-line or too long"]
    item, said_on = sample.item, sample.said_on
    for phrase in sample.phrases:
        if not _contains(s, phrase):
            out.append(f"missing phrase {phrase!r}")
    for word in sample.must_not:
        if word.lower().strip() in s.lower():
            out.append(f"has {word!r}")

    # amounts: exactly the target's (a change of date or time says no amount)
    want_amounts = {item["amount"]} if item.get("amount") is not None else set()
    got_amounts = grounded_amounts(s)
    if got_amounts != want_amounts:
        out.append(f"amounts {sorted(got_amounts)} != {sorted(want_amounts)}")

    # times: every target time, and no other time mention
    want_times = [t for t in [item.get("time"), *item.get("extra_times", [])] if t]
    got_times = grounded_times(s)
    if not set(want_times) <= got_times:
        out.append(f"times {sorted(got_times)} lack {want_times}")
    mentions = find_times(s)[0]
    if len(mentions) != len(want_times):
        out.append(f"{len(mentions)} time mentions for {len(want_times)} times")

    # dates
    dates = grounded_dates(s, said_on)
    for key in ("date", "end_date"):
        if item.get(key) and date.fromisoformat(item[key]) not in dates:
            out.append(f"{key} {item[key]} not said")
    payment_news = kind_of(item) == "update" and item.get("action") in ("paid", "part_paid", "done", "cancelled")
    if not item.get("date") and (MONTH_DATE.search(s) if payment_news else DATE_WORDS.search(s)):
        out.append("says a date the item doesn't have")       # "paid it today" is news about now, not a new date
    if not item.get("date") and not item.get("weekdays") and WEEKDAY_WORD.search(s):
        out.append("names a weekday the item doesn't have")

    # repeats
    if item.get("day_of_month") and item["day_of_month"] not in grounded_days_of_month(s):
        out.append("day of month not said")
    if not item.get("day_of_month") and re.search(r"\b(every|har)\s+(month|mahine)\b|\bmonthly\b", s, re.I):
        out.append("says monthly")
    if item.get("every_day") and not DAILY.search(s):
        out.append("no daily word")
    if not item.get("every_day") and DAILY.search(s):
        out.append("says daily")
    if item.get("weekdays"):
        named = {w for w in WEEKDAYS if re.search(rf"\b{w[:3]}", s, re.I)}
        ranged = re.search(r"\b(to|till|-|–|se)\b|-|–|weekday", s, re.I)
        if not set(item["weekdays"]) <= named and not ranged:
            out.append("weekdays not all said")
    elif EVERY_WEEKDAY.search(s):
        out.append("says weekly")

    # who pays whom, and deadlines
    kind = item["kind"]
    if kind == "receivable" and I_OWE.search(s) and not OWED_TO_ME.search(s):
        out.append("reads as the person paying")
    if kind == "bill" and sample.type_name in ("owe_by_me", "keep_ready") and OWED_TO_ME.search(s):
        out.append("reads as money to receive")
    if sample.type_name == "deadline" and not DEADLINE.search(s):
        out.append("no deadline word")
    if sample.type_name in ("appointment", "someone_comes") and re.search(r"\b(by|before|due|deadline|last date)\b", s, re.I):
        out.append("reads as a deadline")
    if kind == "update" and item.get("action") in ("moved",) and not item.get("date") and not item.get("time"):
        out.append("a move with no new value")
    out += meaning_problems(sample, s)
    return out


# ---------------------------------------------------------------- meaning (owner's check, 5 Dec)
# Sentences that pass every value check but say something else: "My salary will be delayed from 10 to 17 November"
# for a night-shift range, "Tuition fees due every Monday to Friday" for a routine, "every night at 1:15 pm",
# "My wedding anniversary" for Mohan's.

MONEY_WORDS = re.compile(r"₹|\b(pay|paid|payment|fees?|salary|bill|emi|rent|refund|rs\.?|rupees|udhaar|paise)\b", re.I)
DAY_PARTS = {   # a word for part of the day, and the clock times (minutes) it can go with
    "morning": (re.compile(r"\b(morning|subah)\b", re.I), lambda m: 4 * 60 <= m < 12 * 60),
    "afternoon": (re.compile(r"\b(afternoon|dopahar)\b", re.I), lambda m: 12 * 60 <= m < 17 * 60),
    "evening": (re.compile(r"\b(evening|shaam)\b", re.I), lambda m: 15 * 60 <= m < 21 * 60),
    "night": (re.compile(r"\b(night|tonight|raat)\b", re.I), lambda m: m >= 18 * 60 or m < 4 * 60),
}
PAYMENT_WORDS = re.compile(r"\b(pay|paid|paying|payment|due|bhar|bhara|bhar diya|chuka\w*)\b", re.I)
FASTING = re.compile(r"\bfast(ing)?\b", re.I)
RECEIVED = re.compile(r"\b(got|received|was refunded|was returned|have been refunded)\b", re.I)
STOP = {"the", "for", "from", "with", "and", "visit", "class", "classes", "session", "appointment", "bill", "fee", "fees"}


def subject(s: Sample) -> Tuple[str, str]:
    """(role, words): what the item is about, from the brief code wrote. role: thing, person or refund."""
    b, t = s.brief, s.type_name
    cut = lambda sep: b.split(sep)[0].strip()
    if t == "repeat_daily":
        return "thing", cut(", ")
    if t in ("repeat_weekdays", "repeat_weekday_range"):
        return "thing", cut(" every ")
    if t in ("repeat_monthly", "income", "plain_bill"):
        return "thing", cut(" of ")
    if t == "range":
        return "thing", cut(" from ")
    if t in ("plain_appointment", "appointment", "keep_ready") or t.startswith("dated_"):
        return "thing", cut(" on ")
    if t == "someone_comes":
        return "thing", re.match(r"the (.+?) comes", b).group(1)
    if t == "deadline":
        return "thing", re.match(r"must (.+?) by ", b).group(1)
    if t == "owe_by_me":
        return "person", re.match(r"the person owes (.+?) (₹|Rs|\d)", b).group(1).strip()
    if t == "receivable":
        m = re.match(r"(.+?) (owes the person|will return)", b)
        if m:
            return "person", m.group(1)
        return "refund", re.search(r" from (.+?) is due", b).group(1)
    raise ValueError(f"no subject for {t}")


def minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def meaning_problems(sample: Sample, s: str) -> List[str]:
    out: List[str] = []
    item, kind = sample.item, sample.item["kind"]
    try:
        role, about = (None, "") if sample.brief.startswith("template:") else subject(sample)   # templates name it by construction
    except (ValueError, AttributeError):
        role, about = None, ""
    # money words only in money items (or when the item's own name has them: "pay the advance", "tuition fees")
    if kind not in ("bill", "receivable", "income", "update") and not MONEY_WORDS.search(about):
        found = MONEY_WORDS.search(s)
        if found:
            out.append(f"money word {found.group(0)!r} in a {kind} item")
    # a change that is done or cancelled says nothing about paying (builder's final check, 5 Dec: "Annapurna Flour Mill
    # payment done today" was labelled done; it reads as paid)
    if kind == "update" and item.get("action") in ("done", "cancelled") and PAYMENT_WORDS.search(s):
        out.append(f"reads as a payment ({PAYMENT_WORDS.search(s).group(0)!r}) for a {item['action']} change")
    # fasting only before a medical visit (final check, 5 Dec: "visit the bank on Apr 3 at 6:15 pm for fasting")
    if FASTING.search(s) and not re.search(r"blood test|doctor", about or s, re.I):
        out.append("fasting for a visit that is not medical")
    # money still to come is not said as already received (final check, 5 Dec: "Got Rs 13,500 refund from Flipkart")
    if kind == "receivable" and RECEIVED.search(s):
        out.append(f"says the money already came ({RECEIVED.search(s).group(0)!r})")
    # a word for part of the day must fit every time said
    times = [minutes(t) for t in [item.get("time"), *item.get("extra_times", [])] if t]
    parts = [fits for pattern, fits in DAY_PARTS.values() if pattern.search(s)]
    if times and parts and not all(any(fits(m) for fits in parts) for m in times):
        out.append("part of the day does not fit the time")
    # English sentences name what the item is about (a person's name for a birthday or anniversary)
    if about and sample.lang != "hi" and role == "thing":
        name = re.match(r"([A-Z][a-z]+)'s ", about)
        if name and name.group(1).lower() not in s.lower():
            out.append(f"does not name {name.group(1)}")
        words = [w for w in re.findall(r"[a-z]+", about.lower()) if len(w) >= 3 and w not in STOP]
        if words and not any(re.search(rf"\b{w[:4]}", s, re.I) for w in words):
            out.append(f"does not say what it is about ({about})")
    return out
