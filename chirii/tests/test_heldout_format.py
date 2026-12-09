"""The held-out format check (S6): accepts a well-formed file, reports problems, never changes the file."""

import copy
import json

from chirii.eval.check_heldout_format import PERSONAS, TYPES, check

EXAMPLE = {"persona": "priya", "type": "lookup", "today": "2027-02-10", "question": "how much is the water purifier service?",
           "memory": [{"said": "Aquaguard service is due on 18 Feb, ₹650.", "said_on": "2027-02-01",
                       "item": {"type": "bill", "title": "water purifier service", "date": "2027-02-18", "amount": 650}}],
           "rules": {"must_include": [{"amount": 650}]}, "allow": [], "note": "₹650.", "scored": True}


def write(tmp_path, tasks):
    path = tmp_path / "heldout_tasks.jsonl"
    path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")
    return path


def thirty():
    tasks, n = [], 1
    for kind in TYPES:
        for person in PERSONAS:
            t = dict(copy.deepcopy(EXAMPLE), id=f"H-{n:02d}", type=kind, persona=person)
            if kind == "unknown":
                t["rules"] = {"abstain": True, "must_not": [{"amount": 650}]}
            if kind == "plan":
                t["rules"] = {"must_include": [{"amount": 650}], "order": [{"amount": 650}]}
            tasks.append(t)
            n += 1
    return tasks


def test_a_well_formed_file_passes_and_is_not_changed(tmp_path):
    path = write(tmp_path, thirty())
    before = path.read_bytes()
    assert check(path) == ([], [])
    assert path.read_bytes() == before


def test_problems_are_reported(tmp_path):
    tasks = thirty()
    tasks[0]["memory"][0]["said_on"] = "2027-03-01"                   # after today
    tasks[1]["rules"]["must_include"] = [{"amount": "₹650"}]            # not whole rupees
    tasks[2]["rules"]["must_include"] = [{"date": "2027-02-20"}]        # needed, but in no item
    tasks[15]["rules"] = {"must_not": [{"amount": 650}]}                # unknown without abstain
    del tasks[29]
    errors, warnings = check(write(tmp_path, tasks))
    text = "\n".join(errors + warnings)
    for expected in ("29 tasks, not 30", "said_on is after today", "amount must be whole rupees",
                     "must_include date 2027-02-20 is in no item", "an unknown task needs abstain", "update x arjun: 0 tasks"):
        assert expected in text, expected


# F1 (S6b): 20 tasks, F-01 … F-20, the weighted mix, each person 4 times and never twice in one type.
F1_MIX = {"lookup": 3, "date_window": 3, "plan": 4, "unknown": 3, "semantic": 4, "update": 3}


def twenty():
    tasks, n, start = [], 1, 0
    for kind in TYPES:
        for k in range(F1_MIX[kind]):
            person = PERSONAS[(start + k) % len(PERSONAS)]
            t = dict(copy.deepcopy(EXAMPLE), id=f"F-{n:02d}", type=kind, persona=person)
            if kind == "unknown":
                t["rules"] = {"abstain": True, "must_not": [{"amount": 650}]}
            if kind == "plan":
                t["rules"] = {"must_include": [{"amount": 650}], "order": [{"amount": 650}]}
            tasks.append(t)
            n += 1
        start += F1_MIX[kind]
    return tasks


def write_f1(tmp_path, tasks):
    path = tmp_path / "f1_tasks.jsonl"
    path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")
    return path


def test_f1_well_formed_passes_and_is_not_changed(tmp_path):
    from chirii.eval.check_heldout_format import set_for
    path = write_f1(tmp_path, twenty())
    assert set_for(path) == "f1"
    before = path.read_bytes()
    assert check(path, "f1") == ([], [])
    assert path.read_bytes() == before


def test_f1_problems_are_reported(tmp_path):
    tasks = twenty()
    tasks[1]["persona"] = tasks[0]["persona"]          # same person twice in lookup
    tasks[19]["id"] = "H-20"                             # wrong id letter
    tasks[5], tasks[6] = tasks[6], tasks[5]              # a plan task before a date_window task
    errors, _ = check(write_f1(tmp_path, tasks), "f1")
    text = "\n".join(errors)
    for expected in ("not at most 1", "ids must be F-01", "grouped by type", "tasks, not 4"):
        assert expected in text, expected


def test_the_held_out_file_is_still_checked_as_before(tmp_path):
    from chirii.eval.check_heldout_format import set_for
    assert set_for(tmp_path / "heldout_tasks.jsonl") == "heldout"


def test_f2_and_q2_use_the_specs_they_were_copied_from(tmp_path):
    """S7b: F2 is written from F1's spec and Q2 from Q1's, so they are checked the same way."""
    from chirii.eval.check_heldout_format import set_for
    assert set_for(tmp_path / "f2_tasks.jsonl") == "f1"
    assert set_for(tmp_path / "s7_q2.jsonl") == "q1"
    assert set_for(tmp_path / "s7_q1.jsonl") == "q1"
    path = tmp_path / "f2_tasks.jsonl"
    path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in twenty()) + "\n", encoding="utf-8")
    assert check(path, set_for(path)) == ([], [])
