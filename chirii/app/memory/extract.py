"""
Turns one sentence the user tells Chirii into a structured memory item: what kind of thing it is, and its dates, times,
amounts and repeats.

This is plain code, not the language model. Dates and amounts are what a memory assistant must never get wrong, and
code reads "₹1,95,000", "the 5th of every month" or "between 9 and 11 am" the same way every time. The model is used
later only to word answers. Sentences the rules don't understand are still kept, as notes, so nothing the user says
is lost.

Year rule (changed in S5): a date without a year is the next one, counting from a month before the day it was said
(said in December, "8 January" is next January and "25 November" is last month; said in June, "12 December" is this
coming December). In a past-tense sentence ("was delivered on 25 November") it is the nearest date on or before.
"""

import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
_WD = "|".join(WEEKDAYS)

NEGATED = re.compile(rf"\bnot\s+(?:on\s+)?(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?(?:\s+(?:of\s+)?(?:{_M})\b)?", re.I)
# S4d: "from" is optional ("moved to 5 to 7 March", "between 16 and 19 March", "15-30 March")
DATE_RANGE = re.compile(rf"\b(?:from\s+|between\s+)?{_D}(?:\s+(?:of\s+)?({_M}))?\s*(?:to|till|until|and|-|–)\s*{_D}\s+(?:of\s+)?({_M})\b", re.I)
DAY_MONTH = re.compile(rf"\b{_D}(?:\s+of)?\s+({_M})\b\.?", re.I)
MONTH_DAY = re.compile(rf"\b({_M})\.?\s+{_D}\b", re.I)
_ORD = r"(\d{1,2})(?:st|nd|rd|th)"
MONTHLY = re.compile(rf"(?:\bon\s+)?(?:\bthe\s+)?\b{_D}\s+(?:of\s+)?(?:every|each)\s+month\b|\b{_ORD}\s+of\s+(?:the\s+)?month\b"
                     rf"|\bevery\s+month\s+on\s+(?:the\s+)?{_D}\b|\bmonthly\s+on\s+(?:the\s+)?{_D}\b", re.I)
_WDX = _WD + r"|mon|tues?|wed|thur?s?|fri|sat|sun"  # short forms only after "every", where they can't be other words
# "every" is required: "from Monday to Friday next week" is one week's range, not a weekly repeat
WEEK_RANGE = re.compile(rf"\bevery\s+({_WDX})\s*(?:to|till|through|-|–)\s*({_WDX})\b|\b(?:every|on)\s+weekdays?\b", re.I)
WEEKLY = re.compile(rf"\bevery\s+((?:{_WDX})(?:\s*,\s*(?:{_WDX}))*(?:\s*(?:,\s*)?(?:and|&)\s+(?:{_WDX}))?)\b", re.I)
NEXT_WEEKDAY = re.compile(rf"\b(?:(?:next|this|on)\s+)?({_WD})\b(?:\s+ko\b)?", re.I)
# A day with no month ("by the 15th", "22nd", "18 tareekh") is the next such day from when it was said
BARE_DAY = re.compile(r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b(?!\s+(?:of\s+)?(?:every|each|the\s+month|month))|\b(\d{1,2})\s*(?:tareekh|tarikh|tarik)\b", re.I)
RELATIVE = {"today": 0, "tonight": 0, "aaj": 0, "tomorrow": 1, "tmrw": 1, "tmr": 1, "tomorow": 1, "day after tomorrow": 2,
            "parso": 2, "yesterday": -1}
# Hindi "kal" means tomorrow or yesterday; the verb tells which
KAL = re.compile(r"\bkal\b", re.I)
HINDI_PAST = re.compile(r"\b(tha|thi|the|gaya|gayi|gaye|kiya|kiye|liya|diya|hua|hui|aaya|aayi)\b", re.I)

_T = r"(\d{1,2})(?:[:.](\d{2}))?"
_AP = r"(a\.?m\.?|p\.?m\.?)"
TIME_BETWEEN = re.compile(rf"\bbetween\s+{_T}\s*{_AP}?\s+and\s+{_T}\s*{_AP}", re.I)
TIME_RANGE = re.compile(rf"\b(?:from\s+)?{_T}\s*{_AP}?\s*(?:to|till|until|-|–)\s*{_T}\s*{_AP}", re.I)
TIME_ONE = re.compile(rf"\b{_T}\s*{_AP}(?![a-z])", re.I)
ENDS_AT = re.compile(rf"\bends?\s+(?:at\s+)?{_T}\s*{_AP}", re.I)
NOON = re.compile(r"\b(noon|midday)\b", re.I)
# "subah 10 baje" is 10 am, "shaam 6 baje" 6 pm. "11 baje" alone could be either, so it is left unread.
BAJE = re.compile(r"\b(subah|savere|dopahar|dopehar|shaam|sham|raat)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(?:baje|bje)\b", re.I)

AMOUNT_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr)\s*(\d(?:[\d,]*\d)?(?:\.\d+)?)(\s*(?:lakhs?|lacs?))?", re.I)
AMOUNT_AFTER = re.compile(r"\b(\d(?:[\d,]*\d)?(?:\.\d+)?)(\s*(?:lakhs?|lacs?))?\s*rupees\b", re.I)
# Without ₹ or "rupees", a number counts as money only in a sentence about paying, and only if it isn't a day, time
# or quantity: "electricity bill 1350", "Car EMI 12,400", "around 8k".
PLAIN_AMOUNT = re.compile(r"(?<![\d.,:])(\d{1,3}(?:,\d{2,3})+|\d{3,7})(?![\d.,:]|\s*(?:st|nd|rd|th|am|pm|a\.m|p\.m|kg|g|ml|mg|litres?|km|days?|hours?|mins?)\b)", re.I)
THOUSANDS = re.compile(r"\b(\d+(?:\.\d+)?)\s*k\b", re.I)

DOSE_TIMES = re.compile(r"\b(before breakfast|after breakfast|before lunch|after lunch|before dinner|after dinner|at night|"
                        r"in the morning|in the evening|at bedtime|night|morning|evening)\b", re.I)

PAID = re.compile(r"(?<!\bbe )(?<!\bto )\bpaid\b", re.I)
MOVED = re.compile(r"^\s*correction\b|\b(moved|postponed|rescheduled|extended|preponed|shifted|changed)\b|\bnow\s+(?:on|at)\b", re.I)
CANCELLED = re.compile(r"\b(cancelled|canceled|called off)\b", re.I)
# S4d: "Returned the library book today", "Patel cleared their dues today": something finished, said when it happened
AMOUNT_CHANGE = re.compile(r"\b(corrected|revised|reduced|increased|raised|lowered|hiked|updated)\b|"
                           r"\bnow\s+(?:only\s+|just\s+)?(?:₹|rs\.?\s*|inr\s*)?\d|\b(?:changed|revised|reduced|increased)\s+to\s+(?:₹|rs)", re.I)
DONE = re.compile(r"\b(returned|sent back|submitted|collected|picked up|finished|completed|renewed|cleared|settled|filed|done)\b", re.I)
DONE_WHEN = re.compile(r"\b(today|yesterday|just|already|this morning|now)\b", re.I)
SAME_TIME = re.compile(r"\bsame time\b", re.I)

FIRST_RULES: List[Tuple[str, re.Pattern]] = [
    ("medicine", re.compile(r"\b\d+\s*(mg|ml|mcg|iu)\b|\b(tablets?|capsules?|syrup|insulin|vitamin|eye ?drops|medicines?)\b", re.I)),
    ("receivable", re.compile(r"\bowes?\b|\bon credit\b", re.I)),
    ("income", re.compile(r"\b(credited|salary|pension)\b", re.I)),
]
# Checked after the first rules, before the others: a fee is a bill even on a school bus; a surgery is an appointment
# even if the user "needs to be there by 7"; "remind me to renew" or "book" is a task even when it mentions a train.
STRONG_BILL_WORDS = re.compile(r"\b(bill|fees?|emis?|premiums?|rent|insurance|tax|subscriptions?|recharge|renews?|renewal)\b", re.I)
# S4f: things the person pays. A sentence with one of these (and nothing owed to the person) is never money to receive,
# whoever chooses the kind (run (e4): Qwen labelled two renewals as money owed to the person).
PAYABLE_WORDS = re.compile(r"\b(bill|fees?|emis?|premiums?|rent|kiraya|subscriptions?|recharge|renews?|renewal|membership)\b", re.I)
OWED_TO_PERSON = re.compile(r"\bowes?\b|\bowed\b|\bon credit\b|\b(credited|salary|pension|refund)\b", re.I)
STRONG_APPOINTMENT_WORDS = re.compile(r"\b(appointment|check-?up|checkup|surgery|operation|doctor|dentist|meeting|interview|scan)\b", re.I)
TASK_FIRST_WORDS = re.compile(r"\b(remind me|renew|need to|have to|has to|must)\b"
                              r"|^\s*(submit|collect|deposit|file|apply|send|buy|call|return)\b"
                              r"|\bbook\s+(?:the\s+|a\s+|an\s+|my\s+)?(?:train|flight|bus|tickets?|tatkal|cylinder|gas|appointment|slot|hall|cab|taxi|room|hotel)\b"
                              r"|\b(jaana|jana|karna|karni|lena|leni|dena|deni|bharna|bharni)\s+(hai|h)\b", re.I)
AT_TIME = re.compile(r"\bat\s+(\d{1,2}([:.]\d{2})?\s*(am|pm|a\.m\.|p\.m\.)?|noon|\d{1,2}\s*noon|midnight)\b", re.I)
DEADLINE_WORDS = re.compile(r"\b(by|due|before|deadline|last date|till|until|latest|remind me)\b", re.I)
# an action the person does at that time stays a task ("Laundry pickup at 6 pm on 10 December"), unless someone else
# is the one coming ("the supplier comes at noon to collect…")
PERSON_ACTION = re.compile(r"\b(pick-?up|pick up|drop-?off|drop off|submit|deposit|collect|return|deliver|send|post)\b", re.I)
SOMEONE_COMES = re.compile(r"\b(comes|coming|will come|visits?|visiting|arrives?|arriving)\b", re.I)
TASK_VERB_FIRST = re.compile(r"^\s*(submit|collect|deposit|file|apply|send|buy|call|return|pay|book|renew|pick up|get)\b", re.I)
MONEY_CONTEXT = re.compile(r"\b(bill|fees?|emi|premium|rent|insurance|tax|subscription|recharge|renews?|renewal|due|pay|paid|owes?|credit card|debit|loan)\b", re.I)
KIND_RULES: List[Tuple[str, re.Pattern]] = [
    ("exam", re.compile(r"\bexams?\b", re.I)),
    ("travel", re.compile(r"\b(train|flight|bus)\b|\bpnr\b", re.I)),
    ("shift", re.compile(r"\bshift\b", re.I)),
    ("important_date", re.compile(r"\b(birthday|anniversary|engagement)\b", re.I)),
]
BILL_WORDS = re.compile(r"\b(bill|fees?|emi|premium|rent|pay|paid|due|insurance|tax|subscription|recharge|renews?|renewal)\b", re.I)
TASK_WORDS = re.compile(r"\b(must|need to|have to|has to|last date|deposit|collect|submit|update|form|pickup|will be ready|return)\b"
                        r"|\bby\s+\d|\bbefore\b", re.I)
APPOINTMENT_WORDS = re.compile(r"\b(appointment|check-?up|checkup|doctor|dentist|visit|meeting)\b", re.I)
_REL = (r"(?i:mother|mom|mum|mummy|amma|ammi|father|dad|papa|appa|abba|sister|didi|akka|brother|bhaiya|bhai|anna|son|daughter|"
        r"child|husband|wife|grandmother|grandfather|paati|nani|dadi|thatha|nana|dada|granddaughter|grandson|cousin|nephew|niece|"
        r"aunt|uncle|friend|roommate|colleague|neighbour|neighbor)")
PROFILE = re.compile(r"^\s*(?i:i am|i'm|my name is)\s+(?-i:[A-Z][a-z]+)\b|\b(?i:call|calls) me\s+(?-i:[A-Z][a-z]+)\b")
PERSON = re.compile(rf"\b(?i:my)\s+(?:(?i:elder|younger|older|little)\s+)?{_REL}\s+(?-i:[A-Z][a-z]+)\b|\b(?-i:[A-Z][a-z]+)\s+is\s+(?i:my)\s+"
                    rf"(?:(?i:elder|younger|older|little)\s+)?{_REL}\b|\b{_REL}'s\s+(?i:name)\s+is\b|\b(?-i:[A-Z][a-z]+)'s\s+{_REL}\s+(?:is\s+)?(?-i:[A-Z])"
                    rf"|^\s*{_REL}\b(?:,|\s+(?i:lives|stays|works))")
PERSON_EVENT = re.compile(r"\b(visit|visiting|coming|arriv\w*|engaged|engagement|married|marriage|wedding|surgery|check-?up|appointment|"
                          r"exam|exams|birthday|anniversary|party|function|puja|trip|owes|paid|due)\b", re.I)
NOTE_START = re.compile(r"^\s*note\b|\bsaid\s*:|\blist\b", re.I)


@dataclass
class Item:
    kind: str
    text: str
    said_on: str
    date: Optional[str] = None
    end_date: Optional[str] = None
    time: Optional[str] = None
    end_time: Optional[str] = None
    amount: Optional[int] = None
    day_of_month: Optional[int] = None
    weekdays: List[str] = field(default_factory=list)
    dose_times: List[str] = field(default_factory=list)
    other_dates: List[str] = field(default_factory=list)
    other_times: List[str] = field(default_factory=list)
    other_amounts: List[int] = field(default_factory=list)
    action: Optional[str] = None      # updates only: paid, moved or cancelled (S7 reader also: changed, part_paid, done)
    every_day: bool = False           # S7: every day / every night / daily / roz (set by the S7 reader only)
    keep_time: bool = False           # updates only: "same time"
    source: str = "rules"             # rules, model (Qwen filled what the rules missed), or rules after a rejected model reply
    needs_review: bool = False        # the app should ask the user to check this item

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PAST_TENSE = re.compile(r"\b(was|were|went|did|had|paid|delivered|happened|came|got|received|returned|submitted|finished|"
                        r"completed|attended|visited|bought|ago)\b", re.I)
# "must be paid by 18 December", "has to be submitted", "will be delivered": not the past
FUTURE_MARK = re.compile(r"\b(must|should|will|shall|need to|needs to|has to|have to|to be|is due|are due|due on|due by|remind me)\b"
                         r"|\bby\s+\d", re.I)


def _year_for(month: int, day: int, said_on: date, text: str = "") -> Optional[date]:
    """S5 (found by the scale set's own check): the nearest-date rule read "12 December", said on 1 June, as last
    December. Now a sentence in the past tense takes the nearest date on or before the day it was said; any other
    takes the next date on or after a month before it was said ("25 November" said on 5 December is still last
    month; "12 December" said in June is this coming December)."""
    candidates = []
    for year in (said_on.year - 1, said_on.year, said_on.year + 1):
        try:
            candidates.append(date(year, month, day))
        except ValueError:
            pass
    if not candidates:
        return None
    if PAST_TENSE.search(text) and not FUTURE_MARK.search(text):
        past = [d for d in candidates if d <= said_on]
        return max(past) if past else min(candidates, key=lambda d: abs((d - said_on).days))
    upcoming = [d for d in candidates if d >= said_on - timedelta(days=31)]
    return min(upcoming) if upcoming else max(candidates)


def _hhmm(hour: str, minute: Optional[str], ampm: Optional[str]) -> Optional[str]:
    h, m = int(hour), int(minute or 0)
    if ampm:
        pm = ampm.lower().startswith("p")
        if not 1 <= h <= 12:
            return None
        h = (h % 12) + (12 if pm else 0)
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return f"{h:02d}:{m:02d}"


def find_amounts(text: str) -> List[Tuple[int, int]]:
    """(position, amount in rupees) for every amount written with ₹, Rs, INR or 'rupees'. In a sentence about paying,
    with no such amount, a plain number ("bill 1350", "EMI 12,400", "8k") is read as rupees too."""
    found = {}
    for pattern in (AMOUNT_BEFORE, AMOUNT_AFTER):
        for m in pattern.finditer(text):
            raw = m.group(1).replace(",", "")
            if not re.fullmatch(r"\d+(\.\d+)?", raw):
                continue
            value = float(raw) * (100_000 if m.group(2) else 1)
            found.setdefault(m.start(), round(value))
    if not found and MONEY_CONTEXT.search(text):
        for m in THOUSANDS.finditer(text):
            found.setdefault(m.start(), round(float(m.group(1)) * 1000))
        for m in PLAIN_AMOUNT.finditer(text):
            raw = m.group(1).replace(",", "")
            # "Dec 2026" is a year, but "owes me 2000" is money: only a number right after a month name is a year
            is_year = re.fullmatch(r"(19|20)\d\d", raw) and re.search(rf"\b(?:{_M})\.?,?\s*(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s*)?$", text[:m.start()], re.I)
            if not is_year:
                found.setdefault(m.start(), int(raw))
    return sorted(found.items())


def find_times(text: str) -> Tuple[List[Tuple[int, str]], Optional[str]]:
    """(position, HH:MM) for each start time, and an end time if the sentence gives one."""
    starts: List[Tuple[int, str]] = []
    end: Optional[str] = None
    used: List[Tuple[int, int]] = []

    def free(m: re.Match) -> bool:
        return all(m.end() <= a or m.start() >= b for a, b in used)

    for pattern in (TIME_BETWEEN, TIME_RANGE):
        for m in pattern.finditer(text):
            if not free(m):
                continue
            h1, m1, ap1, h2, m2, ap2 = m.groups()
            first = _hhmm(h1, m1, ap1 or ap2)
            second = _hhmm(h2, m2, ap2)
            if first and second:
                starts.append((m.start(), first))
                end = end or second
                used.append(m.span())
    for m in ENDS_AT.finditer(text):
        t = _hhmm(*m.groups())
        if t and free(m):
            end = t
            used.append(m.span())
    for m in TIME_ONE.finditer(text):
        if free(m):
            t = _hhmm(*m.groups())
            if t:
                starts.append((m.start(), t))
                used.append(m.span())
    for m in BAJE.finditer(text):
        part, hour, minute = m.group(1).lower(), int(m.group(2)), int(m.group(3) or 0)
        if 1 <= hour <= 12 and minute < 60:
            pm = part.startswith(("shaam", "sham", "raat")) or (part.startswith("dop") and hour != 11)
            starts.append((m.start(), f"{hour % 12 + (12 if pm else 0):02d}:{minute:02d}"))
    for m in NOON.finditer(text):
        starts.append((m.start(), "12:00"))
    return sorted(starts), end


def find_dates(text: str, said_on: date) -> Tuple[List[Tuple[int, date]], Optional[date]]:
    """(position, date) for each date, and an end date for 'from 14 to 18 December'."""
    found: Dict[int, date] = {}
    end: Optional[date] = None
    used: List[Tuple[int, int]] = []
    for m in DATE_RANGE.finditer(text):
        d1, mon1, d2, mon2 = m.groups()
        month2 = MONTHS[mon2.lower()]
        first = _year_for(MONTHS[mon1.lower()] if mon1 else month2, int(d1), said_on, text)
        last = _year_for(month2, int(d2), said_on, text)
        if first and last:
            found[m.start()] = first
            end = last
            used.append(m.span())
    for pattern, order in ((DAY_MONTH, "dm"), (MONTH_DAY, "md")):
        for m in pattern.finditer(text):
            if any(a <= m.start() < b for a, b in used):
                continue
            day, mon = (m.group(1), m.group(2)) if order == "dm" else (m.group(2), m.group(1))
            d = _year_for(MONTHS[mon.lower()], int(day), said_on, text)
            if d:
                found.setdefault(m.start(), d)
    if not found and not MONTHLY.search(text):
        for m in BARE_DAY.finditer(text):
            day = int(m.group(1) or m.group(2))
            index = said_on.month - 1 + (0 if day >= said_on.day else 1)
            try:
                found[m.start()] = date(said_on.year + index // 12, index % 12 + 1, day)
            except ValueError:
                pass
    if not found:
        lowered = text.lower()
        for phrase in sorted(RELATIVE, key=len, reverse=True):
            m = re.search(rf"\b{phrase}\b(?!'s)", lowered)
            if m:
                found[m.start()] = said_on + timedelta(days=RELATIVE[phrase])
                break
    if not found:
        m = KAL.search(text)
        if m:
            found[m.start()] = said_on + timedelta(days=-1 if HINDI_PAST.search(text) else 1)
    if not found and not WEEKLY.search(text):
        m = NEXT_WEEKDAY.search(text)
        if m:
            target = WEEKDAYS.index(m.group(1).capitalize())
            ahead = (target - said_on.weekday()) % 7 or 7
            found[m.start()] = said_on + timedelta(days=ahead)
    return sorted(found.items()), end


def classify(text: str, has_amount: bool, has_date: bool, has_time: bool, weekly: bool) -> str:
    if NOTE_START.search(text):
        return "note"
    if (PAID.search(text) or MOVED.search(text) or CANCELLED.search(text) or (DONE.search(text) and DONE_WHEN.search(text))
            or (has_amount and AMOUNT_CHANGE.search(text))):
        return "update"
    for kind, pattern in FIRST_RULES:
        if pattern.search(text):
            return kind
    # S4e: who the person is, and who the people in their life are. A sentence about an event (a visit, a wedding, a
    # surgery) keeps its event kind; people facts are still read from it at question time.
    if PROFILE.search(text):
        return "profile"
    if PERSON.search(text) and not PERSON_EVENT.search(text) and not has_time:
        return "person"
    if PERSON.search(text) and has_date and not has_time and re.search(r"\b(visit\w*|coming|arriv\w*|engaged|married|wedding)\b", text, re.I):
        return "important_date"   # a dated event about a family member: "my brother Kabir is visiting on 8 May"
    if has_amount and (STRONG_BILL_WORDS.search(text) or MONTHLY.search(text)):
        return "bill"  # an amount that repeats every month ("maintenance of ₹2,400 on the 4th of every month") is a bill
    if (has_date or has_time) and STRONG_APPOINTMENT_WORDS.search(text):
        return "appointment"
    # S6b: something that happens on a day AT a time ("…on 16 November at 11 am, parents must come"; "the supplier comes
    # on 8 December at 12 noon to collect ₹14,300") is an event, not a deadline. A deadline says by/due/before/until,
    # and an instruction that starts with its verb ("Submit the form on 5 May at 5 pm") stays a task.
    if (has_date and has_time and AT_TIME.search(text) and not DEADLINE_WORDS.search(text)
            and not TASK_VERB_FIRST.search(text) and not any(p.search(text) for _, p in KIND_RULES)
            and (not PERSON_ACTION.search(text) or SOMEONE_COMES.search(text))):
        return "appointment"
    if TASK_FIRST_WORDS.search(text):
        return "task"
    if has_date and STRONG_BILL_WORDS.search(text):
        return "bill"  # a bill with no amount: kept as a bill, and the card says the amount is missing
    for kind, pattern in KIND_RULES:
        if pattern.search(text):
            return kind
    if has_amount and BILL_WORDS.search(text):
        return "bill"
    if weekly:
        return "routine"
    if TASK_WORDS.search(text):
        return "task"
    if has_time or APPOINTMENT_WORDS.search(text):
        return "appointment"
    # A date alone doesn't say what kind of thing this is ("Electrician 4 o'clock today"). Before 21 Nov these became
    # important dates with no flag; now they are notes, which sends them to the hybrid reader and to the user to check.
    return "note"


def extract(text: str, said_on: date) -> Item:
    """One sentence → one structured item."""
    clean = NEGATED.sub(" ", text)
    amounts = find_amounts(clean)
    times, end_time = find_times(clean)
    dates, end_date = find_dates(clean, said_on)
    monthly = MONTHLY.search(clean)
    weekly = WEEKLY.search(clean)
    weekdays = []
    span = WEEK_RANGE.search(clean)
    if span:
        # S6c: a range of weekdays ("every Monday to Friday", "Mon-Sat", "every weekday") is every day in it; it was
        # read as its first day only
        a, b = ((0, 4) if not span.group(1) else
                tuple(next(i for i, w in enumerate(WEEKDAYS) if w.lower().startswith(g.lower()[:3])) for g in span.group(1, 2)))
        weekdays = [WEEKDAYS[(a + k) % 7] for k in range((b - a) % 7 + 1)]
    elif weekly:
        for short in re.findall(rf"\b({_WDX})\b", weekly.group(1), re.I):
            full = next(w for w in WEEKDAYS if w.lower().startswith(short.lower()[:3]))
            if full not in weekdays:
                weekdays.append(full)

    kind = classify(text, bool(amounts), bool(dates or monthly), bool(times), bool(weekdays))
    item = Item(kind=kind, text=text.strip(), said_on=said_on.isoformat())
    if dates:
        item.date = dates[0][1].isoformat()
        item.other_dates = [d.isoformat() for _, d in dates[1:]]
    if end_date:
        item.end_date = end_date.isoformat()
    if times:
        item.time = times[0][1]
        item.other_times = [t for _, t in times[1:]]
    item.end_time = end_time
    if amounts:
        item.amount = amounts[0][1]
        item.other_amounts = [a for _, a in amounts[1:]]
    if monthly:
        item.day_of_month = int(next(g for g in monthly.groups() if g))
    item.weekdays = weekdays
    if kind == "medicine":
        item.dose_times = [m.group(1).lower() for m in DOSE_TIMES.finditer(text)]
    if kind == "update":
        # S6c: a new amount ("corrected … now ₹25,900", "revised to ₹8,900") is a change, even when the sentence also says
        # why ("after I returned the tins"); before, "returned … now" was read as done and the bill marked paid
        changed_amount = bool(amounts) and AMOUNT_CHANGE.search(text)
        item.action = ("cancelled" if CANCELLED.search(text) else "paid" if PAID.search(text)
                       else "moved" if changed_amount
                       else "done" if DONE.search(text) and DONE_WHEN.search(text) and not MOVED.search(text) else "moved")
        item.keep_time = bool(SAME_TIME.search(text))
    return item
