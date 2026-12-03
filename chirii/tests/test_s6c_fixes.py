"""S6c: the four code-caused F1 gaps and the S6b name side effect, as general rules tested on the builder's own examples
(never on F1 or held-out sentences). chirii/PLAN.md, S6c."""

from datetime import date

import pytest

from chirii.app.assistant import Assistant
from chirii.app.memory import store as store_module
from chirii.app.memory.embeddings import HashEmbedder
from chirii.app.memory.extract import extract
from chirii.app.memory.store import MemoryStore
from chirii.app.periods import read_period
from chirii.app.planner import medicine_text, plan_draft
from chirii.app.router import route, specific_terms, window_focus
from chirii.tests.test_slice import FakeModel

SECRET = "test-secret-that-is-long-enough-for-hmac-0123456789"
MON = date(2027, 5, 10)       # a Monday


@pytest.fixture(autouse=True)
def fresh():
    store_module._open.clear()
    yield
    store_module._open.clear()


def store_with(tmp_path, sentences, said_on=MON):
    s = MemoryStore(tmp_path, "u", SECRET, HashEmbedder())
    for t in sentences:
        r = s.add(t, said_on)
        s.confirm(r["item"]["id"])
    return s


# ---------------------------------------------------------------- 1. Hinglish period questions about money

class TestHinglishPeriods:

    @pytest.mark.parametrize("question,start,end", [
        ("Agle 5 din mein kya kya bharna hai?", MON, date(2027, 5, 15)),
        ("Agle hafte kya kya dena hai?", date(2027, 5, 17), date(2027, 5, 23)),
        ("Is hafte kitna paisa lena hai?", MON, date(2027, 5, 16)),
        ("Agle mahine ka rent kab hai?", date(2027, 6, 1), date(2027, 6, 30)),
    ])
    def test_hindi_period_words(self, question, start, end):
        p = read_period(question, MON)
        assert p is not None and (p.start, p.end) == (start, end)

    @pytest.mark.parametrize("question,focus", [
        ("Next 7 days mein kitne paise dene hain?", ["pay"]),
        ("This week kya kya bharna hai?", ["pay"]),
        ("Is hafte kitna paisa lena hai?", ["owed"]),
        ("Agle 10 din mein kya kya paise dene ya lene hain?", ["owed", "pay"]),
        ("Bills this weekend?", ["pay"]),
    ])
    def test_money_in_a_period_is_a_memory_list(self, tmp_path, question, focus):
        s = store_with(tmp_path, ["Milk bill ₹1,900 due 14 May.", "Rakesh will return ₹3,000 on 13 May."])
        r = route(question, MON, None, s.items(include_updates=False))
        assert r.kind == "window" and r.personal
        assert sorted(window_focus(question)) == sorted(focus)

    def test_paying_and_receiving_are_both_listed(self, tmp_path):
        s = store_with(tmp_path, ["Milk bill ₹1,900 due 14 May.", "Rakesh owes me ₹3,000, he will return it on 13 May.",
                                  "Dentist on 12 May at 5 pm."])
        a = Assistant(s, FakeModel()).ask("Agle 10 din mein kya kya paise dene ya lene hain?", MON)
        assert "1,900" in a.text and "3,000" in a.text and "Dentist" not in a.text

    @pytest.mark.parametrize("question", ["What is the capital of Bihar?", "Dena Bank kab bana tha?"])
    def test_without_a_period_general_questions_stay_general(self, tmp_path, question):
        s = store_with(tmp_path, ["Milk bill ₹1,900 due 14 May."])
        assert route(question, MON, None, s.items(include_updates=False)).kind == "general"


# ---------------------------------------------------------------- 2. medicine times in a plan

class TestMedicineTimes:

    def test_clock_times_are_kept(self, tmp_path):
        s = store_with(tmp_path, ["Thyronorm 50 mcg at 6:30 am every day.", "Atorvastatin 10 mg at 9 pm daily.",
                                  "Vitamin D sachet after breakfast on Sundays."])
        meds = [i for i in s.items(include_updates=False) if i["kind"] == "medicine"]
        text = medicine_text(meds)
        assert "6:30 am" in text and "9:00 pm" in text

    def test_named_dose_times_stay(self):
        med = {"text": "Crocin 650 after lunch.", "dose_times": ["after lunch"], "time": None, "other_times": []}
        assert medicine_text([med]) == "Medicines: Crocin 650 (after lunch)."

    def test_the_plan_shows_them(self, tmp_path):
        s = store_with(tmp_path, ["Thyronorm 50 mcg at 6:30 am every day.", "Physio on 11 May at 4 pm."])
        text = plan_draft(s, date(2027, 5, 11), date(2027, 5, 11), MON).text
        assert "6:30 am" in text and "4:00 pm" in text


# ---------------------------------------------------------------- 3. weekday ranges

class TestWeekdayRanges:

    @pytest.mark.parametrize("sentence,days", [
        ("Coaching every Monday to Saturday, 7 to 8 am.", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]),
        ("Office cab every Mon-Fri at 8:15 am.", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]),
        ("Morning walk every weekday at 6 am.", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]),
        ("Dance class every Friday to Sunday at 5 pm.", ["Friday", "Saturday", "Sunday"]),
        ("Gym every Tuesday and Thursday at 7 am.", ["Tuesday", "Thursday"]),
    ])
    def test_every_day_in_the_range(self, sentence, days):
        assert extract(sentence, MON).weekdays == days

    def test_a_one_week_range_is_not_a_repeat(self):
        assert extract("Conference from Monday to Friday next week.", MON).weekdays == []

    def test_a_wednesday_plan_has_the_weekday_classes(self, tmp_path):
        s = store_with(tmp_path, ["College lectures every Monday to Friday, 9 am to 1 pm."])
        text = plan_draft(s, date(2027, 5, 12), date(2027, 5, 12), MON).text
        assert "9:00 am" in text


# ---------------------------------------------------------------- 4. a corrected amount is a change, not paid

class TestCorrectedAmount:

    @pytest.mark.parametrize("sentence", [
        "Vendor revised the bill after I returned 2 boxes, now ₹8,900.",
        "Society maintenance corrected: now ₹2,150 after the refund, same date.",
        "Ravi Traders reduced the bill to ₹6,400 since I sent back the damaged sacks.",
    ])
    def test_read_as_a_change(self, sentence):
        item = extract(sentence, MON)
        assert item.kind == "update" and item.action == "moved" and item.amount is not None

    def test_the_bill_gets_the_new_amount_and_stays_unpaid(self, tmp_path):
        s = store_with(tmp_path, ["Ravi Traders bill ₹7,200 due 20 May.", "Phone bill ₹499 due 18 May."])
        s.add("Ravi Traders reduced the bill to ₹6,400 since I sent back the damaged sacks.", date(2027, 5, 11))
        ravi = [i for i in s.items(include_updates=False) if "Ravi" in i["text"]][0]
        assert ravi["amount"] == 6400 and ravi["status"] == "active" and ravi["date"] == "2027-05-20"

    @pytest.mark.parametrize("sentence,action", [
        ("Paid the milk bill today.", "paid"),
        ("Returned the library book today.", "done"),
        ("Dentist moved to 21 May.", "moved"),
    ])
    def test_other_updates_unchanged(self, sentence, action):
        assert extract(sentence, MON).action == action

    def test_one_named_items_amount_in_a_period_is_a_lookup(self, tmp_path):
        s = store_with(tmp_path, ["Ravi Traders bill ₹7,200 due 20 May.", "Phone bill ₹499 due 18 May."])
        saved = s.items(include_updates=False)
        assert route("What's the final amount for Ravi Traders this month?", MON, None, saved).kind == "lookup"
        assert route("How much do I have to pay this month?", MON, None, saved).kind == "window"


# ---------------------------------------------------------------- 5. ordinary nouns are not names

class TestNotNames:

    @pytest.mark.parametrize("question,noun", [
        ("Shop ka insurance renewal kab hai?", "Shop"), ("Ghar ka rent kitna hai?", "Ghar"),
        ("Gaadi ki service kab hai?", "Gaadi"), ("Bijli ka bill kitna aaya?", "Bijli"),
    ])
    def test_a_noun_first_is_not_a_name(self, question, noun):
        assert f"!{noun}" not in specific_terms(question)

    def test_names_first_still_work(self):
        assert "!Rohan" in specific_terms("Rohan ki fees kab hai?")
        assert "!Kavya" in specific_terms("Kavya's dance recital is when?")


# ---------------------------------------------------------------- 6. runners record the memories behind an answer

class TestGivenMemories:

    def test_the_memories_given_are_recorded(self, tmp_path):
        from chirii.eval.given import given_memories
        s = store_with(tmp_path, ["Prof. Rao said the lab record must be hand-written.", "Mess fee ₹14,000 due 30 May."])
        a = Assistant(s, FakeModel(["The lab record must be hand-written."])).ask("What did Prof. Rao say about the lab record?", MON)
        rec = given_memories(s, a)
        assert any("hand-written" in g["said"] for g in rec["given"])

    def test_code_answers_record_their_items(self, tmp_path):
        from chirii.eval.given import given_memories
        s = store_with(tmp_path, ["Mess fee ₹14,000 due 13 May.", "Phone bill ₹499 due 14 May."])
        a = Assistant(s, FakeModel()).ask("What do I have to pay this week?", MON)
        said = [g["said"] for g in given_memories(s, a)["given"]]
        assert any("Mess fee" in t for t in said) and any("Phone bill" in t for t in said)
