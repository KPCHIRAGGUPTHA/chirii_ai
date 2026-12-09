"""S7 evaluation-set format checks (chirii/eval/check_s7_eval.py): accept well-formed files, report problems, never
change the files. Made-up entries only."""

import copy
import json

from chirii.eval.check_heldout_format import PERSONAS, check as check_tasks
from chirii.eval.check_s7_eval import check_x1

R = {"group": "R", "hinglish": False, "context": [], "said": "Thyroid tablet every morning at 6:30.", "said_on": "2027-03-02",
     "gold": {"type": "medicine", "times": ["06:30"], "every_day": True}, "note": "daily"}
C = {"group": "C", "hinglish": False, "context": [{"said": "Car service on 14 March at 10 am.", "said_on": "2027-03-01"}],
     "said": "Car service moved to the 16th, same time.", "said_on": "2027-03-05",
     "gold": {"type": "update", "action": "moved", "changes": 0, "result": {"date": "2027-03-16", "times": ["10:00"]}}, "note": "moved"}
K = {"group": "K", "hinglish": False, "context": [], "said": "Joshi owes me ₹1,200.", "said_on": "2027-03-02",
     "gold": {"type": "receivable", "amount": 1200}, "note": "to receive"}
M = {"group": "M", "hinglish": False, "context": [], "said": "Gas bill ₹980 due 18 March.", "said_on": "2027-03-02",
     "gold": {"type": "bill", "date": "2027-03-18", "amount": 980}, "note": "bill"}
Q = {"type": "update", "today": "2027-04-10", "question": "Car service ab kis din hai?",
     "memory": [{"said": "Car service on 14 April at 10 am.", "said_on": "2027-04-01", "item": {"type": "appointment", "date": "2027-04-14", "time": "10:00"}},
                {"said": "Car service moved to 16 April.", "said_on": "2027-04-05", "item": {"type": "update", "date": "2027-04-16"}}],
     "rules": {"must_include": [{"date": "2027-04-16"}], "must_not": [{"date": "2027-04-14"}]}, "allow": [], "note": "moved", "scored": True}


def x1_entries():
    out, n = [], 1
    for base in (R, C, K, M):
        for k in range(20):
            e = copy.deepcopy(base)
            e.update(id=f"X-{n:02d}", persona=PERSONAS[k % 5], said=f"{base['said']} ({k})", hinglish=k < 5)
            out.append(e)
            n += 1
    return out


def write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_x1_well_formed_has_no_errors_and_is_not_changed(tmp_path):
    path = write(tmp_path / "s7_x1.jsonl", x1_entries())
    before = path.read_bytes()
    errors, _ = check_x1(path)
    assert errors == [] and path.read_bytes() == before


def test_x1_problems_are_reported(tmp_path):
    rows = x1_entries()
    rows[0]["gold"]["times"] = ["8 am"]                         # not HH:MM
    rows[20]["gold"]["changes"] = 3                             # no such context sentence
    rows[40]["gold"]["type"] = "money"                          # not a kind
    rows[41]["context"] = [{"said": "x", "said_on": "2027-12-01"}]   # said after the tested sentence
    del rows[79]
    errors, _ = check_x1(write(tmp_path / "s7_x1.jsonl", rows))
    text = "\n".join(errors)
    for expected in ("79 sentences, not 80", "times must be a list of HH:MM", "changes must be the index",
                     "gold type must be one of", "said after the tested sentence", "group M: 19 sentences"):
        assert expected in text, expected


def test_q1_well_formed_and_problems(tmp_path):
    rows = [dict(copy.deepcopy(Q), id=f"Q-{i:02d}", persona=PERSONAS[(i - 1) % 5]) for i in range(1, 21)]
    path = write(tmp_path / "s7_q1.jsonl", rows)
    assert check_tasks(path, "q1")[0] == []
    rows[3]["type"] = "plan"
    rows[4]["persona"] = rows[0]["persona"]
    errors, _ = check_tasks(write(tmp_path / "s7_q1.jsonl", rows), "q1")
    text = "\n".join(errors)
    assert "is not one of" in text and "tasks, not 4" in text


# paid_amount in a Q1 update item (added 4 Dec): accepted by the check, counted as a saved amount by the marker

def part_paid_task():
    return {"id": "Q-01", "persona": "priya", "type": "update", "today": "2027-05-12", "question": "Dhobi ko kitna diya abhi tak?",
            "memory": [{"said": "Dhobi bill ₹1,800 due 20 May.", "said_on": "2027-05-02", "item": {"type": "bill", "date": "2027-05-20", "amount": 1800}},
                       {"said": "Paid ₹600 of the dhobi bill today.", "said_on": "2027-05-10", "item": {"type": "update", "paid_amount": 600}}],
            "rules": {"must_include": [{"amount": 600}]}, "allow": [], "note": "₹600 paid so far.", "scored": True}


def test_paid_amount_in_an_update_is_accepted_and_justifies_the_amount():
    from chirii.eval.check_heldout_format import task_problems
    from chirii.eval.scoring import score_task
    task = part_paid_task()
    errors, warnings = task_problems(task)
    assert errors == [] and warnings == []
    assert score_task(task, "Aapne dhobi ko abhi tak ₹600 diye hain.")["passed"]


def test_paid_amount_outside_an_update_or_not_whole_rupees_is_an_error():
    from chirii.eval.check_heldout_format import task_problems
    task = part_paid_task()
    task["memory"][0]["item"]["paid_amount"] = 200
    task["memory"][1]["item"]["paid_amount"] = "₹600"
    text = "\n".join(task_problems(task)[0])
    assert "paid_amount is only for an item of type update" in text and "item.paid_amount must be whole rupees" in text


def test_without_paid_amount_the_part_payment_would_be_invented():
    from chirii.eval.scoring import score_task
    task = part_paid_task()
    del task["memory"][1]["item"]["paid_amount"]
    task["rules"] = {"must_include": [{"text": ["dhobi"]}]}
    assert not score_task(task, "Aapne dhobi ko abhi tak ₹600 diye hain.")["passed"]


def test_x2_option_checks_the_s7b_files(tmp_path):
    from chirii.eval.check_s7_eval import FOLDER, files
    assert files([]) == (FOLDER / "s7_x1.jsonl", FOLDER / "s7_q1.jsonl")
    assert files(["x2"]) == (FOLDER / "s7_x2.jsonl", FOLDER / "s7_q2.jsonl")
    assert files(["x2", str(tmp_path)]) == (tmp_path / "s7_x2.jsonl", tmp_path / "s7_q2.jsonl")
    assert files([str(tmp_path)]) == (tmp_path / "s7_x1.jsonl", tmp_path / "s7_q1.jsonl")
