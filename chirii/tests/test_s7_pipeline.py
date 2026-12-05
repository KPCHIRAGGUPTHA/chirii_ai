"""S7 data pipeline, offline (no model): the sampler, the reader target, the verifier and the link check. Made-up
sentences only."""

import re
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


# ---- 5 Dec, after the owner's check of 20: meaning checks, template questions, stricter answer checks

@pytest.mark.parametrize("s,text,problem", [
    (Sample("range", "en", D, {"kind": "shift", "date": "2027-03-20", "end_date": "2027-03-25"}, "night shift from 20 to 25 March", []),
     "My salary will be delayed from 20 to 25 March.", "money word"),
    (Sample("repeat_daily", "en", D, {"kind": "medicine", "time": "13:15", "extra_times": [], "every_day": True}, "Vitamin D3, every night, at 1:15 pm", []),
     "Vitamin D3 every night at 1:15 pm.", "part of the day"),
    (Sample("dated_important_date", "en", D, {"kind": "important_date", "date": "2027-05-26"}, "Mohan's wedding anniversary on 26 May", []),
     "My wedding anniversary is on 26 May.", "does not name Mohan"),
    (Sample("repeat_weekdays", "en", D, {"kind": "routine", "time": "18:00", "weekdays": ["Monday"]}, "cricket practice every Monday at 6 pm", []),
     "Football every Monday at 6 pm.", "does not say what it is about"),
])
def test_the_verifier_catches_a_sentence_that_means_something_else(s, text, problem):
    assert any(p.startswith(problem) for p in problems(s, text))


def test_the_meaning_checks_pass_good_sentences():
    ok = [(Sample("repeat_daily", "en", D, {"kind": "medicine", "time": "21:00", "extra_times": [], "every_day": True}, "Calcium tablet, every night, at 9 pm", []),
           "Calcium tablet every night at 9 pm."),
          (Sample("range", "en", D, {"kind": "shift", "date": "2027-03-20", "end_date": "2027-03-25"}, "night shift from 20 to 25 March", []),
           "Night shift from 20 to 25 March."),
          (Sample("repeat_weekdays", "en", D, {"kind": "routine", "time": "06:30", "weekdays": ["Monday"]}, "swimming every Monday at 6:30 am", []),
           "I swim every Monday at 6:30 am.")]
    for s, text in ok:
        assert not [p for p in problems(s, text) if not p.startswith("missing phrase")]


def test_template_questions_ask_the_right_way_round():
    from chirii.s7.rework import question
    owe = Sample("owe_by_me", "en", D, {"kind": "bill", "date": "2027-03-20", "amount": 900}, "the person owes Zoya ₹900 and must return it by 20 March", [])
    comes = Sample("someone_comes", "en", D, {"kind": "appointment", "date": "2027-03-20", "time": "10:00"}, "the carpenter comes to the house on 20 March at 10 am", [])
    for i in range(10):
        assert "dene" in question(i, "date", owe, owe.item) or "lautana" in question(i, "date", owe, owe.item)
        assert "aayega" in question(i, "date", comes, comes.item)
        assert "Zoya" in question(i, "amount", owe, owe.item)


def test_answer_checks_catch_a_repeated_question_and_need_every_time():
    from chirii.s7.rework import must_include, repeats_question
    assert repeats_question("Gym karna hai kitne baje? 12:30 pm.", ["Gym karna hai kitne baje?"])
    assert repeats_question("Gym karna hai 12:30 pm pe.", ["Gym karna hai kitne baje?"])        # opens with its first words
    assert not repeats_question("12:30 pm pe gym hai.", ["Gym karna hai kitne baje?"])
    assert must_include("time", {"time": "07:45", "extra_times": ["13:45"]}) == [{"time": "07:45"}, {"time": "13:45"}]


def test_fact_lines_show_every_time_and_mark_a_corrected_amount(tmp_path):
    from chirii.app.assistant import fact_line_v2
    from chirii.app.formatting import when_text
    assert when_text({"kind": "medicine", "time": "07:45", "other_times": ["13:45"]}) == ["at 7:45 am and 1:45 pm"]
    item = {"kind": "bill", "text": "Exam fee 35.4k due 4th October.", "date": "2027-10-04", "end_date": None, "time": None,
            "amount": 37800, "paid_amount": 0, "status": "open", "confirmed": True, "other_dates": []}
    line = fact_line_v2(item, [{"field": "amount", "old_value": "35400", "new_value": "37800"}], date(2027, 9, 20), "Exam fee kitna hai?")
    assert "35.4k" not in line and "with values changed since left out" in line and "₹37,800" in line


# ---------------------------------------------------------------- final check before training (5 Dec)

def _hi_samples(n=400):
    import random
    from chirii.s7.sampler import sample
    out = []
    k = 0
    while len(out) < n:
        s = sample(random.Random(90_000 + k))
        k += 1
        if s.lang == "hi":
            out.append(s)
    return out


def test_hinglish_templates_have_twenty_phrasings_per_type():
    from chirii.s7 import hinglish
    c = hinglish.counts()
    per_type = {"receivable": c["receivable_owes"] + c["receivable_return"] + c["receivable_refund"],
                "owe_by_me": c["owe_dated"] + c["owe"], "repeat_daily": c["daily_medicine"] + c["daily_routine"]}
    others = {k: v for k, v in c.items() if not k.startswith(("receivable_", "owe", "daily_"))}
    assert all(v >= 20 for v in {**per_type, **others}.values()), {**per_type, **others}


def test_hinglish_templates_pass_the_verifier_on_fresh_items():
    from chirii.s7 import hinglish
    samples = _hi_samples()
    made = [hinglish.make(s, i) for i, s in enumerate(samples)]
    assert sum(m["kept"] for m in made) >= 0.98 * len(made)
    assert len({m["template"] for m in made}) > 150          # varied, not one phrasing per type


def test_hinglish_change_sentences_name_the_earlier_item():
    from chirii.s7 import hinglish
    for i, s in enumerate(x for x in _hi_samples() if x.type_name.startswith("update_")):
        m = hinglish.make(s, i)
        assert hinglish.linked(s, m["said"]), m["said"]


def test_hinglish_times_always_say_the_part_of_the_day_or_am_pm():
    import random
    from chirii.s7.hinglish import hi_time
    rng = random.Random(1)
    for t in ("07:00", "09:30", "13:15", "18:45", "21:00", "12:00"):
        for _ in range(20):
            p = hi_time(rng, t)
            assert re.search(r"subah|dopahar|shaam|raat|am|pm|noon", p), p


def test_a_done_change_that_reads_as_paid_is_rejected():
    s = _update_sample("done")
    assert any("reads as a payment" in p for p in problems(s, "Annapurna Flour Mill payment done today."))
    assert not any("reads as a payment" in p for p in problems(s, "The car service is done already."))


def test_fasting_only_before_a_medical_visit():
    from chirii.s7.sampler import Sample
    item = {"kind": "appointment", "date": "2029-04-03", "time": "18:15"}
    bank = Sample("appointment", "en", date(2029, 3, 20), item, "bank visit on Apr 3 at 6:15 pm, fasting", ["Apr 3", "6:15 pm"])
    lab = Sample("appointment", "en", date(2029, 3, 20), {**item, "time": "08:15"},
                 "blood test at the lab on Apr 3 at 8:15 am, fasting", ["Apr 3", "8:15 am"])
    assert any("fasting" in p for p in problems(bank, "I need to visit the bank on Apr 3 at 6:15 pm for fasting."))
    assert not any("fasting" in p for p in problems(lab, "Blood test at the lab on Apr 3 at 8:15 am, fasting."))


def test_money_still_to_come_is_not_said_as_received():
    from chirii.s7.sampler import Sample
    s = Sample("receivable", "in", date(2028, 7, 20), {"kind": "receivable", "date": "2028-08-03", "amount": 13500},
               "a refund of Rs 13,500 from Flipkart is due to the person by 3 Aug", ["Rs 13,500", "3 Aug"])
    assert any("already came" in p for p in problems(s, "Got Rs 13,500 refund from Flipkart by 3 Aug."))
    assert not any("already came" in p for p in problems(s, "Refund of Rs 13,500 from Flipkart due by 3 Aug."))


def _update_sample(action):
    earlier = Sample("plain_bill", "en", date(2028, 3, 10), {"kind": "bill", "date": "2028-03-25", "amount": 20000},
                     "Annapurna Flour Mill of ₹20,000 due 25 March", ["₹20,000", "25 March"])
    return Sample(f"update_{action}", "in", date(2028, 3, 22), {"kind": "update", "action": action},
                  f"the Annapurna Flour Mill is done/finished today", [], earlier)
