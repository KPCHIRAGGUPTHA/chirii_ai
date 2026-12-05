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


# ---- 5 Dec fixes after the first full build (made-up sentences)

@pytest.mark.parametrize("text", ["Pension of Rs 28,000 comes on the 1st of every month.",
                                  "Har month 5 tareekh ko rent dena hai, Rs 15,000."])
def test_every_month_is_not_read_as_weekly(text):
    s = Sample("repeat_monthly", "en", D, {"kind": "bill", "amount": 28000 if "28" in text else 15000,
                                          "day_of_month": 1 if "1st" in text else 5}, "", [])
    assert "says weekly" not in problems(s, text)


def test_every_monday_is_still_weekly():
    s = Sample("plain_bill", "en", D, {"kind": "bill", "date": "2027-03-15", "amount": 900}, "", [])
    assert "says weekly" in problems(s, "Pay the Rs 900 milk bill every Monday, next one on 15 March.")


def test_the_reader_schema_leaves_integers_unbounded():
    # a bounded integer made llama.cpp b12359 pad amounts towards the bound (5 Dec); keep them plain
    for field in ("amount", "day_of_month"):
        assert reader.schema()["properties"][field] == {"anyOf": [{"type": "integer"}, {"type": "null"}]}


def test_the_sampler_can_draw_only_some_types():
    got = {sample(random.Random(k), ["income", "repeat_monthly"]).type_name for k in range(200)}
    assert got == {"income", "repeat_monthly"}
    with pytest.raises(ValueError):
        sample(random.Random(0), ["no_such_type"])


class FakeAnswerWriter:
    """Asks a fixed question and answers with every saved value, so an answer attempt runs without a model."""
    def chat(self, messages, max_tokens=120, temperature=None):
        if "Reply with the question only" in messages[0]["content"]:
            return "Gas bill kitna hai?"
        return "Gas bill Rs 1,180 hai, 20 March ko due."


def pool_row(k, said_on, item, said):
    return {"i": k, "type": "plain_bill", "lang": "en", "said_on": said_on, "item": item, "said": said, "kept": True}


def test_an_answer_attempt_asks_near_the_day_it_was_said_and_can_ask_one_field(tmp_path):
    from chirii.s7.build_data import answer_attempt
    pool = [pool_row(0, "2027-03-08", {"kind": "bill", "date": "2027-03-20", "amount": 1180}, "Gas bill Rs 1,180 due 20 March."),
            pool_row(1, "2027-03-02", {"kind": "appointment", "date": "2027-03-25", "time": "11:00"}, "Dentist on 25 March at 11 am."),
            pool_row(2, "2027-02-20", {"kind": "task", "date": "2027-03-30"}, "Renew the passport by 30 March."),
            pool_row(3, "2027-01-15", {"kind": "important_date", "date": "2027-04-02"}, "Asha's birthday is on 2 April."),
            pool_row(4, "2025-01-01", {"kind": "bill", "date": "2025-01-10", "amount": 500}, "Old bill Rs 500 due 10 Jan.")]
    kept = 0
    for k in range(8):
        record = answer_attempt(k, FakeAnswerWriter(), pool, tmp_path, only_fields=["amount"])
        assert "the item is already past" not in record["problems"]
        if record.get("field"):
            assert record["field"] == "amount"
        kept += record["kept"]
    assert kept >= 1                      # the gas bill, asked a few days after it was said, with 3 sentences before it


# ---- 5 Dec: code-template monthly bills and income (no 7B)

def test_templates_pass_the_verifier_and_vary():
    from chirii.s7 import templates
    for kind, type_name in (("monthly", "repeat_monthly"), ("income", "income")):
        records = templates.make(kind, 60, 3)
        kept = [r for r in records if r["kept"]]
        assert len(kept) == 60 and all(r["type"] == type_name and r["source"] == "template" for r in kept)
        assert all(r["item"]["day_of_month"] and r["item"]["amount"] for r in kept)
        assert len({r["template"] for r in kept}) >= 15
    assert len(templates.MONTHLY_EN) + len(templates.MONTHLY_HI) >= 25
    assert len(templates.INCOME_EN) + len(templates.INCOME_HI) >= 25


def test_rebalancing_cuts_templates_first_and_caps_their_share():
    import random as rnd
    from chirii.s7 import balance
    ex = [{"id": f"m{k}", "stage": "reader", "type": "repeat_monthly"} for k in range(10)] + \
         [{"id": f"t{k}", "stage": "reader", "type": "repeat_monthly", "source": "template"} for k in range(10)]
    kept, cut = balance.downsample(ex, lambda e: e["type"], {"repeat_monthly": 0.5}, 20, rnd.Random(1))
    assert len(kept) == 15 and all(e.get("source") == "template" for e in cut)
    ex = [{"id": f"m{k}", "stage": "reader", "type": "x"} for k in range(90)] + \
         [{"id": f"t{k}", "stage": "reader", "type": "y", "source": "template"} for k in range(30)]
    kept, cut = balance.cap_templates(ex, rnd.Random(1))
    assert sum(e.get("source") == "template" for e in kept) == 10 and len(cut) == 20
