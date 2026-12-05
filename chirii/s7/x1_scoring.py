"""
How a reader output is compared with an X1 `gold` (chirii/CRITERIA.md, "X1 scoring rule"; gold format in
chirii/eval/S7_EVAL_SPEC.md). Written 5 Dec 2026 before any training and without opening X1.

The reader (chirii/s7/reader.py) answers with kind, date, end_date, time, extra_times, amount, day_of_month, weekdays,
every_day and action. X1's gold uses type, times (every time, earliest first) and, for a change, the changed item's
new values under `result`. Two mappings matter:
- times: the reader's time plus extra_times, as a set;
- a part payment: the reader gives the amount paid now as `amount` with action part_paid; the gold gives the amount
  paid so far as `result.paid_amount`. So paid_amount = what the earlier item had paid before + the reader's amount.
"""

from typing import Any, Dict, List, Optional

ITEM_FIELDS = ("date", "end_date", "times", "amount", "day_of_month", "weekdays", "every_day")
RESULT_FIELDS = ("date", "times", "amount", "day_of_month", "weekdays", "paid_amount", "status")


def times_of(reading: Dict[str, Any]) -> List[str]:
    return sorted({t for t in [reading.get("time"), *(reading.get("extra_times") or [])] if t})


def as_gold_item(reading: Dict[str, Any]) -> Dict[str, Any]:
    """A reader output for groups R, K and M in gold's shape; empty fields left out."""
    out: Dict[str, Any] = {"type": reading["kind"]}
    values = {"date": reading.get("date"), "end_date": reading.get("end_date"), "times": times_of(reading),
              "amount": reading.get("amount"), "day_of_month": reading.get("day_of_month"),
              "weekdays": reading.get("weekdays") or [], "every_day": bool(reading.get("every_day"))}
    out.update({k: v for k, v in values.items() if v not in (None, [], False)})
    return out


def change_result(reading: Dict[str, Any], earlier: Dict[str, Any]) -> Dict[str, Any]:
    """What a change reading does to the earlier item, in gold's `result` shape."""
    action = reading.get("action")
    if action == "paid":
        return {"status": "paid"}
    if action == "cancelled":
        return {"status": "cancelled"}
    if action == "done":
        return {"status": "done"}
    if action == "part_paid":
        return {"paid_amount": (earlier.get("paid_amount") or 0) + (reading.get("amount") or 0)}
    result = {"date": reading.get("date"), "times": times_of(reading), "amount": reading.get("amount"),
              "day_of_month": reading.get("day_of_month"), "weekdays": reading.get("weekdays") or []}
    return {k: v for k, v in result.items() if v not in (None, [])}


def _same(key: str, a: Any, b: Any) -> bool:
    if key in ("times", "weekdays"):
        return set(a or []) == set(b or [])
    if key == "every_day":
        return bool(a) == bool(b)
    return a == b


def score(gold: Dict[str, Any], reading: Optional[Dict[str, Any]], earlier: Optional[Dict[str, Any]] = None) -> bool:
    """True if the reading is right under the X1 rule. `earlier` (gold item shape) is needed for group C."""
    if reading is None:
        return False
    if gold["type"] != "update":
        got = as_gold_item(reading)
        return all(_same(k, gold.get(k), got.get(k)) for k in ("type", *ITEM_FIELDS))
    if reading.get("kind") != "update" or reading.get("action") != gold["action"]:
        return False
    earlier = earlier or {}
    got = change_result(reading, earlier)
    want = gold["result"]
    for key in RESULT_FIELDS:
        if key in want:
            if not _same(key, want[key], got.get(key)):
                return False
        elif key in got and not _same(key, earlier.get(key), got[key]):
            # the group C exception: a value the change leaves unchanged may be repeated if it matches exactly
            return False
    return True
