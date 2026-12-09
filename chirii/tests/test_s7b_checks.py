"""S7b (b): stronger checks in the S7 reader, so that a wrong reading is flagged instead of saved (chirii/PLAN.md, S7b).

One test group per cause found in the six unflagged X1 errors (docs/PROGRESS.md, 9 Dec): a change with no words for it,
a kind that contradicts the sentence, and a bare day of the month read in the wrong month; and the store's guard
against a part payment bigger than what is owed. Every sentence is the builder's own; none is from any evaluation set.
"""

from datetime import date

import pytest

from chirii.app.memory.embeddings import HashEmbedder
from chirii.app.memory.extract import extract
from chirii.app.memory.s7_reader import S7Reader, bare_day_date, check
from chirii.app.memory.store import MemoryStore
from chirii.tests.test_s7_reader import SECRET, Scripted, reading

ON = date(2027, 6, 2)   # a Wednesday


def problems(text, **values):
    return check(reading(**values), text, ON, extract(text, ON))


# ---------------------------------------------------------------- cause A: a change needs its own words

@pytest.mark.parametrize("text, values, problem", [
    ("Bhaiya ne rent badha diya, ab ₹14,000 mahina", dict(kind="update", action="part_paid", amount=14000),
     "part_paid with no payment word"),
    ("Sunil ka ₹1,200 baaki hai, 10 tareekh ko lautayega", dict(kind="update", action="part_paid", amount=1200),
     "part_paid with no payment word"),
    ("Gas cylinder ka ₹905 dena hai", dict(kind="update", action="paid", amount=905), "paid with no payment word"),
    ("Plumber parso subah 9 baje aayega", dict(kind="update", action="moved", time="09:00"),
     "moved with no word for a change"),
    ("Mess fee ₹3,000 due on 15 June", dict(kind="update", action="changed", amount=3000, date="2027-06-15"),
     "changed with no word for a change"),
    ("Cricket match on 12 June at 5 pm", dict(kind="update", action="cancelled"), "cancelled with no word for cancelling"),
])
def test_a_change_with_no_words_for_it_is_caught(text, values, problem):
    assert problem in problems(text, **values)


@pytest.mark.parametrize("text, values", [
    ("Paid ₹500 of the milk bill today", dict(kind="update", action="part_paid", amount=500)),
    ("Doodhwale ko 800 de diye", dict(kind="update", action="part_paid", amount=800)),
    ("Sunil ne ₹500 lauta diye", dict(kind="update", action="part_paid", amount=500)),
    ("Maid ka ₹2,000 pay kiya", dict(kind="update", action="part_paid", amount=2000)),
    ("Bijli ka bill bhar diya", dict(kind="update", action="paid")),
    ("Rent ab ₹14,000 ho gaya", dict(kind="update", action="changed", amount=14000)),
    ("Tuition fee increased to ₹3,500", dict(kind="update", action="changed", amount=3500)),
    ("Dentist moved to 11 June, same time", dict(kind="update", action="moved", date="2027-06-11")),
    ("PTA meeting 9 June ki jagah 10 June ko hai", dict(kind="update", action="moved", date="2027-06-10")),
    ("Yoga class kal nahi hogi", dict(kind="update", action="cancelled")),
    ("Team lunch on Friday is called off", dict(kind="update", action="cancelled")),
])
def test_changes_with_their_words_still_pass(text, values):
    assert problems(text, **values) == []


# ---------------------------------------------------------------- cause B: the kind must fit the sentence

@pytest.mark.parametrize("text, values, problem", [
    ("Bonus of ₹20,000 will be credited on 30 June", dict(kind="receivable", amount=20000, date="2027-06-30"),
     "kind: income, nobody owes it"),
    ("Newspaper boy comes every day at 6:30 am", dict(kind="appointment", time="06:30", every_day=True),
     "kind: a repeat read as appointment"),
    ("Submit the timesheet every Friday by 5 pm", dict(kind="task", time="17:00", weekdays=["Friday"]),
     "kind: a repeat read as task"),
])
def test_a_kind_that_contradicts_the_sentence_is_caught(text, values, problem):
    assert problem in problems(text, **values)


@pytest.mark.parametrize("text, values", [
    ("Bonus of ₹20,000 will be credited on 30 June", dict(kind="income", amount=20000, date="2027-06-30")),
    ("Refund of ₹640 will be credited on 9 June", dict(kind="receivable", amount=640, date="2027-06-09")),
    ("Newspaper boy comes every day at 6:30 am", dict(kind="routine", time="06:30", every_day=True)),
    ("Submit the timesheet every Friday by 5 pm", dict(kind="routine", time="17:00", weekdays=["Friday"])),
    ("Electrician comes on 9 June at 3 pm", dict(kind="appointment", date="2027-06-09", time="15:00")),
])
def test_kinds_that_fit_still_pass(text, values):
    assert problems(text, **values) == []


# ---------------------------------------------------------------- cause C: a bare day of the month

@pytest.mark.parametrize("text, wrong, right", [
    ("Pay the society maintenance by the 5th", "2027-07-05", "2027-06-05"),     # later this month
    ("Pay the tailor by the 1st", "2027-06-01", "2027-07-01"),                  # already past: next month
    ("College fees agle mahine 10 tareekh tak bharni hai", "2027-06-10", "2027-07-10"),
    ("Is mahine 28 tareekh tak form bharna hai", "2027-07-28", "2027-06-28"),
])
def test_a_bare_day_is_read_in_the_month_meant(text, wrong, right):
    kind = "bill" if "Pay" in text or "fees" in text else "task"
    assert "date: not the month the sentence means" in problems(text, kind=kind, date=wrong)
    assert "date: not the month the sentence means" not in problems(text, kind=kind, date=right)


def test_bare_day_date_and_named_months_are_left_alone():
    assert bare_day_date(2, "by the 2nd", ON) == date(2027, 6, 2)          # the same day counts as this month
    assert bare_day_date(31, "by the 31st", ON) == date(2027, 7, 31)
    assert bare_day_date(31, "by the 31st this month", ON) is None         # June has no 31st
    # a month named: the existing checks decide, not this one
    assert "date: not the month the sentence means" not in problems("Pay rent on 5 July", kind="bill", date="2027-07-05")


# ---------------------------------------------------------------- the store: a part payment bigger than what is owed

def store_with(tmp_path, *replies):
    return MemoryStore(tmp_path, "u", SECRET, HashEmbedder(), extractor=S7Reader(Scripted(*replies)))


def test_a_part_payment_over_the_amount_owed_is_not_applied(tmp_path):
    store = store_with(tmp_path, reading(kind="bill", amount=4500, date="2027-06-20"),
                       reading(kind="update", action="part_paid", amount=5000))
    bill = store.add("Tailor bill ₹4,500 due 20 June", ON)["item"]
    result = store.add("Paid ₹5,000 of the tailor bill", date(2027, 6, 4))
    assert result["linked_to"] is None and result["changes"] == []
    assert result["item"]["status"] == "unlinked" and result["item"]["needs_review"] is True
    assert result["understood"]["uncertain"]
    after = store.get(bill["id"])
    assert after["status"] == "active" and after["paid_amount"] == 0


def test_paying_exactly_what_is_left_still_pays_the_item(tmp_path):
    store = store_with(tmp_path, reading(kind="bill", amount=4500, date="2027-06-20"),
                       reading(kind="update", action="part_paid", amount=4500))
    bill = store.add("Tailor bill ₹4,500 due 20 June", ON)["item"]
    result = store.add("Paid ₹4,500 of the tailor bill", date(2027, 6, 4))
    assert result["linked_to"] == bill["id"] and store.get(bill["id"])["status"] == "paid"
