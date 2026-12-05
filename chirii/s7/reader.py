"""
The S7 reader format: the exact prompt Qwen sees for one sentence, and the JSON it must answer with. Training data and
the app's S7 reader both use these functions, so what is trained is what runs.

Output fields (chirii/PLAN.md, S7 "Reader output"):
    kind          bill, task, appointment, medicine, routine, important_date, exam, travel, shift, income, receivable,
                  note, person, profile or update
    date          YYYY-MM-DD or null (for a range, the first day)
    end_date      YYYY-MM-DD or null
    time          HH:MM (24-hour) or null: the first time
    extra_times   every other time said, earliest first
    amount        whole rupees or null (for a part payment: the amount paid)
    day_of_month  1-31 or null ("on the 10th of every month")
    weekdays      weekly days, Monday first
    every_day     true for every day / every night / daily / roz
    action        updates only: moved, changed, paid, part_paid, cancelled or done; otherwise null
"""

import json
from datetime import date
from typing import Any, Dict, List

KINDS = ["bill", "task", "appointment", "medicine", "routine", "important_date", "exam", "travel", "shift", "income",
         "receivable", "note", "person", "profile", "update"]
ACTIONS = ["moved", "changed", "paid", "part_paid", "cancelled", "done"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FIELDS = ["kind", "date", "end_date", "time", "extra_times", "amount", "day_of_month", "weekdays", "every_day", "action"]

KIND_HELP = {
    "bill": "money the person must pay (a bill, fee, EMI, rent, premium, a supplier, cash to keep ready for a delivery)",
    "task": "something the person must do, often by a deadline",
    "appointment": "something that happens at a time: a visit, a meeting, a class on one day, someone coming",
    "medicine": "a medicine and when to take it",
    "routine": "something that repeats on set weekdays (gym, classes, tuition)",
    "important_date": "a birthday, anniversary, festival or family occasion",
    "exam": "an exam or test",
    "travel": "a journey: train, bus, flight",
    "shift": "a work shift",
    "income": "money the person regularly gets (salary, pension)",
    "receivable": "money someone owes the person or will pay back to them, or a refund due to them",
    "note": "information with no date or time to act on",
    "person": "who someone in the person's life is",
    "profile": "about the person themself",
    "update": "a change to something said before: moved, new time, new amount, paid, part paid, cancelled or done",
}


def system_prompt(said_on: date) -> str:
    kinds = "\n".join(f"- {k}: {v}" for k, v in KIND_HELP.items())
    return (
        "You turn one sentence that a person told their personal memory assistant into a memory item in JSON. The "
        "sentence may be casual, misspelt, or mix English with Hindi words.\n"
        f"It was said on {WEEKDAYS[said_on.weekday()]}, {said_on.day} {said_on.strftime('%B %Y')} ({said_on.isoformat()}).\n\n"
        f"kind is one of:\n{kinds}\n\n"
        "Fields:\n"
        "- date: the day it happens or is due, YYYY-MM-DD; work out words like tomorrow, kal, Friday or 'the 15th' from "
        "the day it was said. For a range, the first day. null if no day is given.\n"
        "- end_date: the last day of a range, else null.\n"
        "- time: the first time, 24-hour HH:MM, else null. extra_times: any other times, earliest first, else [].\n"
        "- amount: rupees as a whole number (1.5k means 1500); for a part payment, the amount paid. Else null.\n"
        "- day_of_month: for something every month, the day number, else null.\n"
        "- weekdays: for something every week, the weekday names (Monday to Friday means all five), else [].\n"
        "- every_day: true only if it happens every day or every night (daily, roz, har din), else false.\n"
        "- action: only for an update: moved (new date or time), changed (new amount), paid, part_paid, cancelled or "
        "done; else null.\n"
        "Never guess. Use null or [] for anything the sentence does not say."
    )


def messages(text: str, said_on: date) -> List[Dict[str, str]]:
    return [{"role": "system", "content": system_prompt(said_on)}, {"role": "user", "content": text}]


def blank() -> Dict[str, Any]:
    return {"kind": "note", "date": None, "end_date": None, "time": None, "extra_times": [], "amount": None,
            "day_of_month": None, "weekdays": [], "every_day": False, "action": None}


def target(item: Dict[str, Any]) -> str:
    """The JSON answer for an item, all fields, in a fixed order."""
    full = blank()
    full.update({k: v for k, v in item.items() if k in FIELDS})
    full["weekdays"] = sorted(full["weekdays"], key=WEEKDAYS.index)
    full["extra_times"] = sorted(full["extra_times"])
    return json.dumps({k: full[k] for k in FIELDS}, ensure_ascii=False)


# No minimum/maximum on the integers: tried 5 Dec, and with llama.cpp b12359 a bounded integer made the 7B pad every
# amount out towards the bound (1350 -> 13500000), far worse than the unbounded run-on it was meant to stop (about 5%
# of read-backs, e.g. "Rs 700" -> 7000000000000000; those sentences are dropped, which is safe). The S7 app reader
# must check amounts against the sentence in code for the same reason.
def schema() -> Dict[str, Any]:
    """The JSON schema llama-server constrains the reply to (values are checked against the sentence afterwards)."""
    nullable = lambda t: {"anyOf": [{"type": t}, {"type": "null"}]}
    return {"type": "object", "properties": {
        "kind": {"type": "string", "enum": KINDS}, "date": nullable("string"), "end_date": nullable("string"),
        "time": nullable("string"), "extra_times": {"type": "array", "items": {"type": "string"}},
        "amount": nullable("integer"), "day_of_month": nullable("integer"),
        "weekdays": {"type": "array", "items": {"type": "string", "enum": WEEKDAYS}}, "every_day": {"type": "boolean"},
        "action": {"anyOf": [{"type": "string", "enum": ACTIONS}, {"type": "null"}]}},
        "required": FIELDS}
