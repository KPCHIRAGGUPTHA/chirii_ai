"""S7 data pipeline, offline (no model): the sampler, the reader target, the verifier and the link check. Made-up
sentences only."""

import json
import random
from datetime import date

import pytest

from chirii.app.memory import store as store_module
from chirii.s7 import reader
from chirii.s7.build_data import links, reader_attempt
from chirii.s7.sampler import Sample, sample
from chirii.s7.verify import problems

D = date(2027, 3, 10)


@pytest.fixture(autouse=True)
def fresh():
    store_module._open.clear()
    yield
    store_module._open.clear()


def test_the_sampler_is_reproducible_and_targets_are_valid_json():
    a = [sample(random.Random(k)) for k in range(300)]
    b = [sample(random.Random(k)) for k in range(300)]
    assert [x.item for x in a] == [y.item for y in b]
    for s in a:
        t = json.loads(reader.target(s.item))
        assert list(t) == reader.FIELDS and t["kind"] in reader.KINDS
        if t["kind"] == "update":
            assert t["action"] in reader.ACTIONS and s.earlier is not None


@pytest.mark.parametrize("s,text,ok", [
    (Sample("repeat_daily", "en", D, {"kind": "medicine", "time": "08:00", "extra_times": ["20:00"], "every_day": True}, "", ["daily", "8 am", "8 pm"]),
     "I take Metformin 500 daily at 8 am and 8 pm.", True),
    (Sample("repeat_weekday_range", "hi", D, {"kind": "routine", "time": "09:00", "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]}, "",
            ["every Monday to Friday", "9 am"]), "College lectures every Monday to Friday 9 am se hain.", True),
    (Sample("keep_ready", "en", D, {"kind": "bill", "date": "2027-03-14", "amount": 905}, "", ["14 March", "₹905"]),
     "Gas delivery on 14 March, keep ₹905 cash ready.", True),
    (Sample("receivable", "en", D, {"kind": "receivable", "date": "2027-03-20", "amount": 1500}, "", ["₹1,500", "20 March", "Rahul"]),
     "Rahul will return ₹1,500 to me on 20 March.", True),
    (Sample("update_paid", "en", D, {"kind": "update", "action": "paid"}, "", ["paid"]), "Paid the electricity bill in full today.", True),
    (Sample("deadline", "en", D, {"kind": "task", "date": "2027-03-15"}, "", ["15 March", "by"]), "Have to submit the form by 15 March.", True),
    # wrong: an extra time; the person pays instead of receiving; a date the item doesn't have; a missing amount
    (Sample("appointment", "en", D, {"kind": "appointment", "date": "2027-03-15", "time": "17:00"}, "", ["15 March", "5 pm"]),
     "Dentist on 15 March at 5 pm, and gym at 7 am.", False),
    (Sample("receivable", "en", D, {"kind": "receivable", "amount": 1200}, "", ["₹1,200", "Joshi"]), "I owe Joshi ₹1,200.", False),
    (Sample("repeat_daily", "en", D, {"kind": "medicine", "time": "21:00", "every_day": True}, "", ["every night", "9 pm"]),
     "Amlodipine every night at 9 pm from 12 March.", False),
    (Sample("plain_bill", "en", D, {"kind": "bill", "date": "2027-03-20", "amount": 640}, "", ["₹640", "20 March"]), "Water bill due 20 March.", False),
])
def test_the_verifier(s, text, ok):
    assert (problems(s, text) == []) is ok, problems(s, text)


def test_a_change_must_link_to_its_earlier_sentence(tmp_path):
    earlier = Sample("plain_appointment", "en", date(2027, 3, 1), {"kind": "appointment", "date": "2027-03-14", "time": "10:00"}, "", [])
    change = Sample("update_moved_date", "en", date(2027, 3, 5), {"kind": "update", "date": "2027-03-16", "action": "moved"}, "", [], earlier)
    assert links(earlier, "Car service on 14 March at 10 am.", change, "Car service moved to 16 March, same time.", tmp_path, "k1")
    assert not links(earlier, "Car service on 14 March at 10 am.", change, "Haircut moved to 16 March.", tmp_path, "k2")


class FakeWriter:
    """Writes the brief's phrases into a sentence, so the attempt runs without a model."""
    def sentence(self, s):
        return f"Note: {' '.join(s.phrases)}."


def test_an_attempt_records_its_verdict(tmp_path):
    record = reader_attempt(1, FakeWriter(), tmp_path)
    assert set(record) >= {"i", "type", "said", "item", "problems", "kept"}
