"""
Format check for S7's evaluation sets (chirii/eval/S7_EVAL_SPEC.md). It reads `s7_x1.jsonl` and `s7_q1.jsonl` (or,
with `x2`, S7b's `s7_x2.jsonl` and `s7_q2.jsonl`, written from the same spec in S7B_EVAL_SPEC.md) and reports whether
they match the spec and what the S7 evaluation reads. It never changes the files: their content is the
task writer's and the owner's (as for the held-out set).

    python -m chirii.eval.check_s7_eval [folder]        # X1 and Q1
    python -m chirii.eval.check_s7_eval x2 [folder]     # X2 and Q2 (S7b)

Errors mean the evaluation cannot use an entry as written. Warnings point at things the owner should look at (a gold
value that the sentence doesn't seem to say, a group below its minimum count); they are judged by the owner.
"""

import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

from chirii.eval.check_heldout_format import PERSONAS, check as check_tasks

FOLDER = Path(__file__).parent
GROUPS = ["R", "C", "K", "M"]
KINDS = {"bill", "task", "appointment", "medicine", "routine", "important_date", "exam", "travel", "shift", "income",
         "receivable", "note"}
GOLD_FIELDS = {"type", "date", "end_date", "times", "amount", "day_of_month", "weekdays", "every_day"}
ACTIONS = {"moved", "changed", "paid", "part_paid", "cancelled", "done"}
RESULT_FIELDS = {"date", "times", "amount", "day_of_month", "weekdays", "paid_amount", "status"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
X_FIELDS = {"id", "group", "persona", "hinglish", "context", "said", "said_on", "gold", "note"}


def _iso(value: Any) -> bool:
    try:
        date.fromisoformat(value)
        return isinstance(value, str) and len(value) == 10
    except (TypeError, ValueError):
        return False


def _times_ok(times: Any) -> bool:
    return (isinstance(times, list) and bool(times) and times == sorted(times)
            and all(isinstance(t, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t) for t in times))


def value_errors(values: Dict[str, Any], where: str) -> List[str]:
    errors = []
    for key in ("date", "end_date"):
        if key in values and not _iso(values[key]):
            errors.append(f"{where}: {key} must be YYYY-MM-DD")
    if "times" in values and not _times_ok(values["times"]):
        errors.append(f"{where}: times must be a list of HH:MM, earliest first")
    for key in ("amount", "paid_amount"):
        if key in values and not (isinstance(values[key], int) and values[key] >= 0):
            errors.append(f"{where}: {key} must be whole rupees")
    if "day_of_month" in values and not (isinstance(values["day_of_month"], int) and 1 <= values["day_of_month"] <= 31):
        errors.append(f"{where}: day_of_month must be 1-31")
    if "weekdays" in values:
        w = values["weekdays"]
        if not (isinstance(w, list) and w and set(w) <= set(WEEKDAYS) and w == sorted(w, key=WEEKDAYS.index)):
            errors.append(f"{where}: weekdays must be weekday names, Monday first")
    if "every_day" in values and values["every_day"] is not True:
        errors.append(f"{where}: every_day is true or left out")
    return errors


def amounts_in(text: str) -> set:
    """Rupee amounts written in the sentence (₹1,500, 1500 rs, 1.5k), for the grounding warning only."""
    found = set()
    for m in re.finditer(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(k|lakh)?|([\d,]+(?:\.\d+)?)\s*(k|lakh)?\s*(?:rs\b|rupees|/-)",
                         text, re.I):
        number, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        try:
            value = float(number.replace(",", ""))
        except ValueError:
            continue
        value *= 1000 if (unit or "").lower() == "k" else 100000 if (unit or "").lower() == "lakh" else 1
        found.add(int(round(value)))
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*k\b", text, re.I):
        found.add(int(round(float(m.group(1)) * 1000)))
    return found


def x_problems(entry: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    errors, warnings = [], []
    xid = entry.get("id", "?")
    missing, extra = X_FIELDS - set(entry), set(entry) - X_FIELDS
    if missing:
        return [f"{xid}: missing fields {sorted(missing)}"], []
    if extra:
        warnings.append(f"{xid}: extra fields {sorted(extra)} (ignored)")
    if entry["group"] not in GROUPS:
        errors.append(f"{xid}: group {entry['group']!r}")
    if entry["persona"] not in PERSONAS:
        errors.append(f"{xid}: persona {entry['persona']!r}")
    if not isinstance(entry["hinglish"], bool):
        errors.append(f"{xid}: hinglish must be true or false")
    if not isinstance(entry["said"], str) or not entry["said"].strip():
        errors.append(f"{xid}: empty sentence")
    if not _iso(entry["said_on"]):
        return errors + [f"{xid}: said_on must be YYYY-MM-DD"], warnings
    context = entry["context"]
    if not isinstance(context, list):
        return errors + [f"{xid}: context must be a list"], warnings
    previous = None
    for i, c in enumerate(context):
        if not isinstance(c, dict) or not isinstance(c.get("said"), str) or not _iso(c.get("said_on")):
            errors.append(f"{xid}.context[{i}]: needs said and said_on")
            continue
        if c["said_on"] > entry["said_on"]:
            errors.append(f"{xid}.context[{i}]: said after the tested sentence")
        if previous and c["said_on"] < previous:
            warnings.append(f"{xid}: context is not in the order it was said")
        previous = c["said_on"]
    gold = entry["gold"]
    if not isinstance(gold, dict):
        return errors + [f"{xid}: gold must be an object"], warnings
    if entry["group"] == "C":
        if gold.get("type") != "update":
            errors.append(f"{xid}: a group C gold has type update")
        if gold.get("action") not in ACTIONS:
            errors.append(f"{xid}: action must be one of {sorted(ACTIONS)}")
        if not isinstance(gold.get("changes"), int) or not 0 <= gold["changes"] < len(context):
            errors.append(f"{xid}: changes must be the index of a context sentence")
        result = gold.get("result")
        if not isinstance(result, dict) or not result or set(result) - RESULT_FIELDS:
            errors.append(f"{xid}: result must hold the changed values ({sorted(RESULT_FIELDS)})")
        else:
            errors += value_errors(result, f"{xid}.result")
            if "status" in result and result["status"] not in ("paid", "cancelled", "done"):
                errors.append(f"{xid}.result: status must be paid, cancelled or done")
    else:
        if gold.get("type") not in KINDS:
            errors.append(f"{xid}: gold type must be one of {sorted(KINDS)}")
        if set(gold) - GOLD_FIELDS:
            errors.append(f"{xid}: unknown gold fields {sorted(set(gold) - GOLD_FIELDS)}")
        errors += value_errors(gold, f"{xid}.gold")
        if "amount" in gold and amounts_in(entry["said"]) and gold["amount"] not in amounts_in(entry["said"]):
            warnings.append(f"{xid}: gold amount {gold['amount']} is not written in the sentence")
        if gold.get("weekdays") or gold.get("every_day") or gold.get("day_of_month"):
            if entry["group"] not in ("R", "M", "K"):
                warnings.append(f"{xid}: a repeat outside group R")
    return errors, warnings


SUBTYPE_HINTS = {  # rough counts the spec asks for, only as warnings: the owner judges them
    "R": [("every day", lambda g: g.get("every_day")), ("weekdays", lambda g: g.get("weekdays")),
          ("day of month", lambda g: g.get("day_of_month")), ("date range", lambda g: g.get("end_date")),
          ("several times", lambda g: len(g.get("times") or []) >= 2)],
    "C": [(a, (lambda a: lambda g: g.get("action") == a)(a)) for a in ("moved", "changed", "part_paid", "paid", "cancelled", "done")],
    "K": [(k, (lambda k: lambda g: g.get("type") == k)(k)) for k in ("bill", "receivable", "income", "appointment", "task")],
}
MINIMUM = {"every day": 5, "weekdays": 6, "day of month": 3, "date range": 3, "several times": 2, "moved": 6, "changed": 3,
           "part_paid": 2, "paid": 2, "cancelled": 2, "done": 2, "receivable": 4, "income": 2, "appointment": 4, "task": 4}


def check_x1(path: Path) -> Tuple[List[str], List[str]]:
    errors, warnings, entries = [], [], []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"line {n}: not valid JSON ({e.msg})")
    if len(entries) != 80:
        errors.append(f"{len(entries)} sentences, not 80")
    if [e.get("id") for e in entries] != [f"X-{i:02d}" for i in range(1, len(entries) + 1)]:
        errors.append("ids must be X-01 … X-80 in order")
    groups = [e.get("group") for e in entries]
    if groups != sorted(groups, key=lambda g: GROUPS.index(g) if g in GROUPS else 9):
        errors.append("sentences must be in group order R, C, K, M")
    counts = Counter(groups)
    errors += [f"group {g}: {counts[g]} sentences, not 20" for g in GROUPS if counts[g] != 20]
    for e in entries:
        er, wa = x_problems(e)
        errors += er
        warnings += wa
    for g in GROUPS:
        hinglish = sum(1 for e in entries if e.get("group") == g and e.get("hinglish") is True)
        if not 3 <= hinglish <= 8:
            warnings.append(f"group {g}: {hinglish} Hinglish sentences (the spec says about 5)")
        golds = [e.get("gold") or {} for e in entries if e.get("group") == g]
        for name, test in SUBTYPE_HINTS.get(g, []):
            n = sum(1 for gold in golds if test(gold))
            if n < MINIMUM.get(name, 0):
                warnings.append(f"group {g}: {n} '{name}' sentences, the spec asks for at least {MINIMUM[name]}")
    if len({e.get("said") for e in entries}) != len(entries):
        errors.append("the same sentence appears twice")
    return errors, warnings


def files(argv: List[str]) -> Tuple[Path, Path]:
    """The X and Q files to check: X1 and Q1 by default, X2 and Q2 with `x2` first."""
    n = "1"
    if argv and argv[0].lower() in ("x1", "x2"):
        n, argv = argv[0][1], argv[1:]
    folder = Path(argv[0]) if argv else FOLDER
    return folder / f"s7_x{n}.jsonl", folder / f"s7_q{n}.jsonl"


def main(argv: List[str]) -> int:
    x1, q1 = files(argv)
    total = 0
    for path, run in ((x1, check_x1), (q1, lambda p: check_tasks(p, "q1"))):
        if not path.exists():
            print(f"{path} does not exist yet: copy the task writer's file there first.")
            total += 1
            continue
        errors, warnings = run(path)
        for e in errors:
            print("ERROR  ", e)
        for w in warnings:
            print("warning", w)
        print(f"{path.name}: {len(errors)} errors, {len(warnings)} warnings. The file was not changed.")
        total += len(errors)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
