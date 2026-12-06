"""The S7 reader (chirii/app/memory/s7_reader.py) on the builder's own made-up sentences (none from any evaluation set)."""

import json
from datetime import date

import pytest

from chirii.app.config import Settings
from chirii.app.llm.client import LLMError, LLMReply
from chirii.app.memory.embeddings import HashEmbedder
from chirii.app.memory.hybrid import HybridExtractor
from chirii.app.memory.s7_reader import S7Reader, check, make_extractor, said_dates, said_weekdays
from chirii.app.memory.store import MemoryStore
from chirii.s7.reader import blank

SECRET = "s7-reader-test-secret-not-for-real-data-0000000000"
ON = date(2027, 6, 2)   # a Wednesday


def reading(**values):
    out = blank()
    out.update(values)
    return out


class Scripted:
    """A model that gives the next scripted reply (a dict, or an exception to raise)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, max_tokens=256, json_schema=None, purpose=""):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMReply(text=reply if isinstance(reply, str) else json.dumps(reply), tokens_in=0, tokens_out=0, duration_ms=0)


# ---------------------------------------------------------------- values must be said

@pytest.mark.parametrize("text, values", [
    ("Vit D sachet every Sunday at 9 am", dict(kind="medicine", time="09:00", weekdays=["Sunday"])),
    ("Yoga class Mon to Fri 6:30 am", dict(kind="routine", time="06:30", weekdays=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])),
    ("Thyroid goli roz subah 7 baje", dict(kind="medicine", time="07:00", every_day=True)),
    ("BP tablet twice a day at 9 am and 9 pm", dict(kind="medicine", time="09:00", extra_times=["21:00"], every_day=True)),
    ("Society maintenance ₹2,350 on the 7th of every month", dict(kind="bill", amount=2350, day_of_month=7)),
    ("Nephew's exams 14 se 18 June", dict(kind="exam", date="2027-06-14", end_date="2027-06-18")),
    ("Leave from 21st to 25th June", dict(kind="shift", date="2027-06-21", end_date="2027-06-25")),
    ("Dentist next Friday at 4:15 pm", dict(kind="appointment", date="2027-06-11", time="16:15")),
    ("Farhan owes me 1.8k", dict(kind="receivable", amount=1800)),
    ("I owe Deepa ₹650 for the movie tickets", dict(kind="bill", amount=650)),
    ("Keep ₹1,040 ready for the cylinder delivery tomorrow", dict(kind="bill", amount=1040, date="2027-06-03")),
    ("Pension credited on the 1st of every month", dict(kind="income", day_of_month=1)),
    ("Plumber comes kal 11 baje", dict(kind="appointment", date="2027-06-03", time="11:00")),
    ("Dentist moved to 9 June, same time", dict(kind="update", action="moved", date="2027-06-09")),
    ("Paid ₹3,000 of the tailor's bill", dict(kind="update", action="part_paid", amount=3000)),
    ("Gym membership cancelled", dict(kind="update", action="cancelled")),
    ("Tuition har Mangalvaar aur Shukravaar shaam 5 baje", dict(kind="routine", time="17:00", weekdays=["Tuesday", "Friday"])),
    ("The wifi password is on the fridge", dict(kind="note")),
])
def test_right_readings_pass(text, values):
    assert check(reading(**values), text, ON) == []


@pytest.mark.parametrize("text, values, problem", [
    ("Dentist on 9 June", dict(kind="appointment", date="2027-06-10"), "date"),
    ("Dentist on 9 June at 4 pm", dict(kind="appointment", date="2027-06-09", time="15:00"), "time"),
    ("Gas bill ₹1,350 due 8 June", dict(kind="bill", amount=13500000, date="2027-06-08"), "amount"),
    ("Dentist on Friday at 4 pm", dict(kind="appointment", time="16:00", weekdays=["Friday"]), "weekdays without a word for every week"),
    ("Swimming every Tuesday", dict(kind="routine", weekdays=["Tuesday", "Thursday"]), "weekdays"),
    ("Metformin at 8 am", dict(kind="medicine", time="08:00", every_day=True), "every_day without a word for every day"),
    ("Rent ₹14,000 due on the 5th", dict(kind="bill", amount=14000, day_of_month=5), "day_of_month without a word for every month"),
    ("Electricity bill ₹1,200 due 10 June", dict(kind="receivable", amount=1200, date="2027-06-10"), "kind: a payment word, nothing owed to the person"),
    ("Farhan owes me ₹900", dict(kind="bill", amount=900), "kind: money to the person"),
    ("I owe Farhan ₹900", dict(kind="receivable", amount=900), "kind: the person owes"),
    ("Dentist postponed", dict(kind="update", action="moved"), "a change with no new value"),
    ("Paid some of the tailor's bill", dict(kind="update", action="part_paid"), "part payment with no amount"),
    ("Tailor bill settled", dict(kind="update"), "update with no action"),
    ("Dentist on 9 June", dict(kind="appointment", date="2027-06-09", action="moved"), "action on an item that is not a change"),
])
def test_wrong_readings_are_caught(text, values, problem):
    assert problem in check(reading(**values), text, ON)


def test_said_dates_and_weekdays():
    assert {date(2027, 3, 3), date(2027, 3, 7)} <= said_dates("Exams 3 se 7 March", ON) | said_dates("Exams 3 se 7 March", date(2027, 2, 20))
    assert date(2027, 6, 11) in said_dates("next Friday", ON)
    assert said_weekdays("Mon-Sat gym") == {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"}
    assert said_weekdays("every weekend") == {"Saturday", "Sunday"}
    assert said_weekdays("har Itvaar") == {"Sunday"}


# ---------------------------------------------------------------- reader: model first, rules with a check card

def test_accepted_reading_becomes_the_item():
    model = Scripted(reading(kind="medicine", time="09:00", extra_times=["21:00"], every_day=True))
    item = S7Reader(model)("BP tablet twice a day at 9 am and 9 pm", ON)
    assert (item.kind, item.time, item.other_times, item.every_day, item.source, item.needs_review) == (
        "medicine", "09:00", ["21:00"], True, "model", False)
    assert "said on Wednesday, 2 June 2027" in model.calls[0][0]["content"]


def test_rejected_reading_uses_the_rules_and_asks_to_check():
    model = Scripted(reading(kind="bill", amount=99999, date="2027-06-08"))
    item = S7Reader(model)("Gas bill ₹1,350 due 8 June", ON)
    assert (item.kind, item.amount, item.date, item.needs_review, item.source) == ("bill", 1350, "2027-06-08", True,
                                                                                  "rules (model reply rejected)")


@pytest.mark.parametrize("failure", [LLMError("down"), "not json"])
def test_no_model_uses_the_rules_and_asks_to_check(failure):
    item = S7Reader(Scripted(failure))("Gas bill ₹1,350 due 8 June", ON)
    assert item.needs_review and item.source == "rules (model unavailable)" and item.amount == 1350


def test_person_sentences_stay_with_the_rules():
    item = S7Reader(Scripted(reading(kind="person")))("My sister Kavya lives in Pune", ON)
    assert item.source == "rules (person or profile)" and not item.needs_review


def test_make_extractor_and_default_mode():
    assert isinstance(make_extractor("qwen_first", Scripted()), S7Reader)
    assert isinstance(make_extractor("rules_first", Scripted()), HybridExtractor)
    with pytest.raises(ValueError):
        make_extractor("other", Scripted())
    assert Settings(secret_key=SECRET).reader_mode == "rules_first"     # plain Qwen, rules first, until the bars pass


# ---------------------------------------------------------------- the store keeps the new readings

def test_every_day_is_stored_and_listed_every_day(tmp_path):
    model = Scripted(reading(kind="routine", time="06:00", every_day=True))
    store = MemoryStore(tmp_path, "u", SECRET, HashEmbedder(), extractor=S7Reader(model))
    item = store.add("Walk every morning at 6 am", ON)["item"]
    assert item["every_day"] is True
    days = {e["day"] for e in store.agenda(date(2027, 6, 3), date(2027, 6, 9))}
    assert len(days) == 7


def test_part_payment_and_changed_amount_apply_to_the_earlier_item(tmp_path):
    model = Scripted(reading(kind="bill", amount=5000, date="2027-06-20"),
                     reading(kind="update", action="part_paid", amount=2000),
                     reading(kind="update", action="changed", amount=4500))
    store = MemoryStore(tmp_path, "u", SECRET, HashEmbedder(), extractor=S7Reader(model))
    bill = store.add("Tailor bill ₹5,000 due 20 June", ON)["item"]
    paid = store.add("Paid ₹2,000 of the tailor bill", date(2027, 6, 4))
    assert paid["linked_to"] == bill["id"] and store.get(bill["id"])["paid_amount"] == 2000
    changed = store.add("Tailor bill corrected, now ₹4,500", date(2027, 6, 5))
    assert changed["linked_to"] == bill["id"] and store.get(bill["id"])["amount"] == 4500


def test_rules_reader_is_unchanged_by_the_new_column(tmp_path):
    store = MemoryStore(tmp_path, "u", SECRET, HashEmbedder())
    item = store.add("Metformin after breakfast", ON)["item"]
    assert item["every_day"] is False and item["source"] == "rules"


# ---------------------------------------------------------------- checks added after the builder's own-sentence check (6 Dec)

@pytest.mark.parametrize("text, values, problem", [
    ("Calcium tablet every night at 10", dict(kind="medicine", time="10:00", every_day=True), "time does not fit the part of the day said"),
    ("Kal dopahar 2 baje bank jaana hai", dict(kind="routine", time="14:00"), "routine with no repeat"),
    ("Kal dopahar 2 baje bank jaana hai", dict(kind="task", time="14:00"), "a day said in the sentence is left out"),
    ("Courier pickup on 9 June at 4 pm", dict(kind="appointment", date="2027-06-09"), "a time said in the sentence is left out"),
    ("Har mahine 3 tareekh ko maid ki salary ₹6,000 deni hai", dict(kind="income", amount=6000, day_of_month=3), "kind: the person owes"),
    ("Salary credited on the 1st of every month", dict(kind="bill", day_of_month=1), "kind: money to the person"),
])
def test_checks_from_own_sentences(text, values, problem):
    from chirii.app.memory.extract import extract
    assert problem in check(reading(**values), text, ON, extract(text, ON))


@pytest.mark.parametrize("text, values", [
    ("Calcium tablet every night at 10", dict(kind="medicine", time="22:00", every_day=True)),
    ("Kal dopahar 2 baje bank jaana hai", dict(kind="task", date="2027-06-03", time="14:00")),
    ("Har mahine 3 tareekh ko maid ki salary ₹6,000 deni hai", dict(kind="bill", amount=6000, day_of_month=3)),
    ("Rakesh ₹700 wapas dega Monday ko", dict(kind="receivable", amount=700, date="2027-06-07")),
    ("Paid the plumber today", dict(kind="update", action="paid")),
])
def test_own_sentences_still_pass(text, values):
    from chirii.app.memory.extract import extract
    assert check(reading(**values), text, ON, extract(text, ON)) == []
