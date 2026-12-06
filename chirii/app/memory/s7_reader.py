"""
S7 reader (chirii/PLAN.md, S7): Qwen reads every sentence into a memory item, and code only checks.

1. Qwen gets the S7 reader prompt (chirii/s7/reader.py, the same prompt the fine-tune was trained on) and answers in
   the S7 JSON: kind, date, end_date, time, extra_times, amount, day_of_month, weekdays, every_day, action.
2. Code checks every value against the sentence itself (and the day it was said):
   - every date, time, amount and day of the month must be one the sentence says or that follows from it;
   - weekdays only with words that say the thing repeats weekly, and only days the sentence names (or a range of them);
   - every_day only with words that say it happens every day; a day of the month only with a word for every month;
   - the kind must not contradict a strong signal: a payment word with nothing owed to the person means the person
     pays; "owes me" or money to come back means the person receives; "I owe" means the person pays;
   - a change must say what it does (an action), and a move or change must give a new value.
3. If every check passes, Qwen's reading is the item. If any check fails (or the model is unavailable), the rules'
   reading is used and the card asks the person to check (`needs_review`).

The reader is the same for plain Qwen and the fine-tune: only the model file served by llama-server differs. The
setting `CHIRII_READER_MODE` chooses it (`qwen_first`); the default stays `rules_first` (HybridExtractor) until the S7
bars pass. Every use is logged with counts only (no text).
"""

import json
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set

from chirii.app.llm.client import ChatModel, LLMError
from chirii.app.logging_setup import log_event
from chirii.app.memory.extract import MONTHS, OWED_TO_PERSON, PAYABLE_WORDS, WEEKDAYS, Item, extract
from chirii.app.memory.hybrid import grounded_amounts, grounded_dates, grounded_days_of_month, grounded_times
from chirii.s7 import reader as s7

STORE_KINDS = {"bill", "appointment", "task", "medicine", "routine", "important_date", "exam", "travel", "shift", "income",
               "receivable", "note", "update"}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
# "3 se 7 March", "5 to 9 March", "12-16 June", "5th to 9th March": both ends (the rules' parser misses the first day of
# "3 se 7 March", PROGRESS 5 Dec)
DAY_SPAN = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:se|to|till|until|-|–)\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_M})\b", re.I)
NEXT_WEEKDAY = re.compile(r"\bnext\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
HINDI_WEEKDAYS = {"Monday": r"som\s?v?w?aa?r", "Tuesday": r"mangal\s?v?w?aa?r", "Wednesday": r"budh\s?v?w?aa?r",
                  "Thursday": r"(?:guru|brihaspati)\s?v?w?aa?r", "Friday": r"shukra?\s?v?w?aa?r",
                  "Saturday": r"shani\s?v?w?aa?r", "Sunday": r"(?:ravi\s?v?w?aa?r|itv?aa?r|etv?aa?r)"}
SHORT_DAY = {w: rf"{w[:3]}(?:{w[3:].lower()}|s|\.)?" for w in WEEKDAYS}
WEEKDAY_SPAN = re.compile(r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?\s*(?:to|till|through|se|-|–)\s*(mon|tue|wed|thu|fri|sat|sun)[a-z]*\b", re.I)
WEEKLY_WORDS = re.compile(r"\b(every|each|weekly|har|alternate|weekdays?|weekends?)\b|\b(mondays|tuesdays|wednesdays|thursdays|"
                          r"fridays|saturdays|sundays)\b|\bon\s+(mon|tue|wed|thu|fri|sat|sun)[a-z]*\s*(?:,|and|&|to|-|–)", re.I)
DAILY_WORDS = re.compile(r"\b(every ?day|everyday|daily|nightly|every (morning|night|evening|afternoon)|each (day|morning|night|evening)|"
                         r"roz|rozana|roj|har (din|roz|raat|subah|shaam)|(once|twice|thrice|\w+ times) a day|a day|per day|"
                         r"din mein|din me)\b", re.I)
MONTHLY_WORDS = re.compile(r"\b(every|each|har)\s+(month|mahine|mahina)\b|\bmonthly\b|\bof the month\b|\bmahine\s+(ki|ko|ke)\b|"
                           r"\bper month\b|\ba month\b", re.I)
# money coming to the person: said outright ("owes me", "mujhe wapas dega", a refund), or a word for income
OWED_TO_ME = re.compile(r"\bowes? me\b|\bowe me\b|\b(?:will|to)\s+(?:return|pay back|give back|repay)\s+(?:me|my)\b|"
                        r"\bmujhe\b.*\b(?:lene|lena|milne|milega|milenge|wapas)\b|\bwapas\s+(?:dega|degi|denge|karega|karegi)\b|\brefund\b", re.I)
INCOME_WORDS = re.compile(r"\b(?:credited|salary|pension|stipend)\b", re.I)
# the person pays: "I owe", "I have to pay", "mujhe dena hai", "… deni hai", "bharna hai"
I_OWE = re.compile(r"\bi owe\b|\bi (?:have|need) to (?:pay|return|give)\b|\bmujhe\b.*\b(?:dena|dene|deni|lautana|chukana)\b|"
                   r"\b(?:dena|deni|dene)\s+(?:hai|hain|h|he)\b|\bbhar(?:na|ni|ne)\s+(?:hai|hain|h|he)\b", re.I)
# a word for part of the day, and the clock times it can go with (as in chirii/s7/verify.py)
DAY_PARTS = [(re.compile(r"\b(morning|subah|savere)\b", re.I), lambda m: 4 * 60 <= m < 12 * 60),
             (re.compile(r"\b(afternoon|dopahar|dopehar)\b", re.I), lambda m: 11 * 60 <= m < 17 * 60),
             (re.compile(r"\b(evening|shaam|sham)\b", re.I), lambda m: 15 * 60 <= m < 21 * 60),
             (re.compile(r"\b(night|tonight|raat)\b", re.I), lambda m: m >= 18 * 60 or m < 4 * 60)]
REPEAT_KINDS_NEED_REPEAT = {"routine"}


def said_dates(text: str, said_on: date) -> Set[date]:
    """Every day the sentence names or that follows from it: the app's rules (hybrid.grounded_dates), plus both ends of
    a span of days in one month and "next <weekday>" up to two weeks ahead."""
    found = set(grounded_dates(text, said_on))
    for m in DAY_SPAN.finditer(text):
        month = MONTHS[m.group(3).lower()]
        for year in (said_on.year, said_on.year + 1):
            for day in (int(m.group(1)), int(m.group(2))):
                try:
                    found.add(date(year, month, day))
                except ValueError:
                    pass
    for m in NEXT_WEEKDAY.finditer(text):
        index = WEEKDAYS.index(m.group(1).capitalize())
        found |= {said_on + timedelta(days=k) for k in range(1, 15) if (said_on + timedelta(days=k)).weekday() == index}
    for name, pattern in HINDI_WEEKDAYS.items():
        if re.search(rf"\b{pattern}\b", text, re.I):
            index = WEEKDAYS.index(name)
            found |= {said_on + timedelta(days=k) for k in range(0, 15) if (said_on + timedelta(days=k)).weekday() == index}
    return found


def said_weekdays(text: str) -> Set[str]:
    """The weekdays the sentence names (full, short or Hindi names), with every day inside a named range ("Mon-Fri",
    "Monday to Friday"), Monday to Friday for "weekdays" and Saturday and Sunday for "weekends"."""
    named = {w for w in WEEKDAYS if re.search(rf"\b{SHORT_DAY[w]}\b", text, re.I) or re.search(rf"\b{HINDI_WEEKDAYS[w]}\b", text, re.I)}
    for m in WEEKDAY_SPAN.finditer(text):
        a, b = (next(i for i, w in enumerate(WEEKDAYS) if w.lower().startswith(g.lower())) for g in m.group(1, 2))
        named |= {WEEKDAYS[(a + k) % 7] for k in range((b - a) % 7 + 1)}
    if re.search(r"\bweekdays\b|\bevery weekday\b", text, re.I):
        named |= set(WEEKDAYS[:5])
    if re.search(r"\bweekends?\b", text, re.I):
        named |= {"Saturday", "Sunday"}
    return named


def check(reply: Dict[str, Any], text: str, said_on: date, rules: Optional[Item] = None) -> List[str]:
    """Problems with a reading. Empty means every value is said in the sentence and the kind fits it. `rules` is the
    rules' reading of the same sentence: a day or time the rules found must not be left out."""
    if not isinstance(reply, dict):
        return ["not an object"]
    out: List[str] = []
    kind = reply.get("kind")
    if kind not in s7.KINDS:
        out.append("kind")
    dates = said_dates(text, said_on)
    for name in ("date", "end_date"):
        value = reply.get(name)
        if value:
            try:
                if date.fromisoformat(value) not in dates:
                    out.append(name)
            except (TypeError, ValueError):
                out.append(name)
    if reply.get("date") and reply.get("end_date") and str(reply["end_date"]) < str(reply["date"]):
        out.append("end_date before date")
    times = grounded_times(text)
    for value in [reply.get("time"), *(reply.get("extra_times") or [])]:
        if value and value not in times:
            out.append("time")
    if reply.get("extra_times") and not reply.get("time"):
        out.append("extra_times without time")
    # a word for part of the day must fit every time ("every night at 10" is 22:00)
    clock = [int(v[:2]) * 60 + int(v[3:5]) for v in [reply.get("time"), *(reply.get("extra_times") or [])]
             if isinstance(v, str) and re.fullmatch(r"\d{2}:\d{2}", v)]
    fits = [fit for pattern, fit in DAY_PARTS if pattern.search(text)]
    if clock and fits and not all(any(fit(m) for fit in fits) for m in clock):
        out.append("time does not fit the part of the day said")
    amount = reply.get("amount")
    if amount is not None and (not isinstance(amount, int) or amount not in grounded_amounts(text)):
        out.append("amount")
    dom = reply.get("day_of_month")
    if dom is not None:
        if dom not in grounded_days_of_month(text):
            out.append("day_of_month")
        elif not MONTHLY_WORDS.search(text):
            out.append("day_of_month without a word for every month")
    weekdays = reply.get("weekdays") or []
    if weekdays:
        if not set(weekdays) <= said_weekdays(text):
            out.append("weekdays")
        elif not (WEEKLY_WORDS.search(text) or WEEKDAY_SPAN.search(text)):
            out.append("weekdays without a word for every week")
    if reply.get("every_day") and not DAILY_WORDS.search(text):
        out.append("every_day without a word for every day")
    repeats = bool(weekdays or reply.get("every_day") or dom is not None)
    if kind in REPEAT_KINDS_NEED_REPEAT and not repeats:
        out.append(f"{kind} with no repeat")
    # nothing the sentence clearly says is left out: a day or time the rules found (not for changes, whose own date
    # words like "paid today" are news about now)
    if rules is not None and kind != "update":
        if rules.date and not reply.get("date") and not repeats:
            out.append("a day said in the sentence is left out")
        if rules.time and not reply.get("time"):
            out.append("a time said in the sentence is left out")
    # who pays whom
    if kind in ("receivable", "income") and PAYABLE_WORDS.search(text) and not OWED_TO_PERSON.search(text):
        out.append("kind: a payment word, nothing owed to the person")
    if kind in ("receivable", "income") and I_OWE.search(text) and not OWED_TO_ME.search(text):
        out.append("kind: the person owes")
    if kind == "bill" and (OWED_TO_ME.search(text) or INCOME_WORDS.search(text)) and not I_OWE.search(text):
        out.append("kind: money to the person")
    # changes
    action = reply.get("action")
    if kind == "update":
        if action not in s7.ACTIONS:
            out.append("update with no action")
        elif action == "part_paid" and amount is None:
            out.append("part payment with no amount")
        elif action in ("moved", "changed") and not any(reply.get(k) not in (None, [], False) for k in
                                                        ("date", "time", "amount", "day_of_month", "weekdays")):
            out.append("a change with no new value")
    elif action is not None:
        out.append("action on an item that is not a change")
    return out


def to_item(reply: Dict[str, Any], text: str, said_on: date, rules: Item) -> Item:
    """A checked reading as the app's item. Values only the rules know (dose words, "same time", other dates and amounts
    that the reading doesn't use, the end of a time range) are kept from the rules' reading."""
    kind = reply["kind"]
    item = Item(kind=kind, text=text.strip(), said_on=said_on.isoformat())
    item.date, item.end_date, item.time = reply.get("date"), reply.get("end_date"), reply.get("time")
    item.other_times = sorted(t for t in reply.get("extra_times") or [] if t != item.time)
    item.amount, item.day_of_month = reply.get("amount"), reply.get("day_of_month")
    item.weekdays = [w for w in WEEKDAYS if w in (reply.get("weekdays") or [])]
    item.every_day = bool(reply.get("every_day"))
    item.action = reply.get("action") if kind == "update" else None
    item.keep_time = rules.keep_time if kind == "update" else False
    item.end_time = rules.end_time if rules.time and rules.time == item.time else None
    item.dose_times = list(rules.dose_times) if kind == "medicine" else []
    used = {item.date, item.end_date}
    item.other_dates = [d for d in rules.other_dates if d not in used]
    item.other_amounts = [a for a in rules.other_amounts if a != item.amount]
    item.source = "model"
    return item


class S7Reader:
    """The S7 reader: Qwen first, code checks, the rules' reading with a check card when a check fails."""

    def __init__(self, model: ChatModel, max_tokens: int = 200):
        self.model, self.max_tokens = model, max_tokens
        self.last: Dict[str, Any] = {}          # the last raw reading and its problems (for eval runners; never logged)

    def __call__(self, text: str, said_on: date) -> Item:
        rules = extract(text, said_on)
        try:
            raw = self.model.chat(s7.messages(text, said_on), max_tokens=self.max_tokens, json_schema=s7.schema(),
                                  purpose="read").text
            reply = json.loads(raw)
        except (LLMError, ValueError) as error:
            self.last = {"reply": None, "problems": [f"model: {type(error).__name__}"]}
            return self._fallback(rules, "rules (model unavailable)", "error", 1)
        problems = check(reply, text, said_on, rules)
        if not problems and reply["kind"] not in STORE_KINDS:
            # a person or profile sentence: the rules' people code reads these
            problems = [f"kind {reply['kind']} is read by the rules"]
            self.last = {"reply": reply, "problems": problems}
            rules.source = "rules (person or profile)"
            log_event("s7_read", status="rules", item_type=rules.kind, stage="S7")
            return rules
        self.last = {"reply": reply, "problems": problems}
        if problems:
            return self._fallback(rules, "rules (model reply rejected)", "rejected", len(problems))
        item = to_item(reply, text, said_on, rules)
        log_event("s7_read", status="accepted", item_type=item.kind, stage="S7")
        return item

    @staticmethod
    def _fallback(rules: Item, source: str, status: str, count: int) -> Item:
        rules.needs_review = True
        rules.source = source
        log_event("s7_read", status=status, item_type=rules.kind, result_count=count, stage="S7")
        return rules


def make_extractor(mode: str, model: ChatModel):
    """The sentence reader for a reader mode: `rules_first` (today's default) or `qwen_first` (S7)."""
    from chirii.app.memory.hybrid import HybridExtractor
    if mode == "qwen_first":
        return S7Reader(model)
    if mode == "rules_first":
        return HybridExtractor(model)
    raise ValueError(f"unknown reader mode {mode!r}")
