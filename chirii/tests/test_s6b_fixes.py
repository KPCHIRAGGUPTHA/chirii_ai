"""S6b: one general rule per cause of the code-caused held-out failures, tested on the builder's own new examples
(never on held-out or F1 sentences). chirii/PLAN.md, "S6b: code fixes by cause"."""

from datetime import date

import pytest

from chirii.app.assistant import Assistant, join_continuation
from chirii.app.formatting import make_title
from chirii.app.memory import store as store_module
from chirii.app.memory.embeddings import HashEmbedder
from chirii.app.memory.extract import extract
from chirii.app.memory.hybrid import HybridExtractor
from chirii.app.memory.store import MemoryStore, same_word
from chirii.app.router import needed_terms, route, specific_terms
from chirii.eval.scoring import asked_period, score_task
from chirii.tests.test_slice import FakeModel, item_json

SECRET = "test-secret-that-is-long-enough-for-hmac-0123456789"
MON = date(2027, 5, 10)       # a Monday


@pytest.fixture(autouse=True)
def fresh():
    store_module._open.clear()
    yield
    store_module._open.clear()


def store_with(tmp_path, sentences, said_on=MON, extractor=None):
    s = MemoryStore(tmp_path, "u", SECRET, HashEmbedder(), extractor=extractor)
    for t in sentences:
        r = s.add(t, said_on)
        s.confirm(r["item"]["id"])
    return s


# ---------------------------------------------------------------- 1. router: note questions, named debts, note advice

class TestRouterNotes:

    NOTES = ["Principal said: from next week school starts at 8:30 instead of 8.",
             "Canteen manager told us the new menu rules apply from next month: no outside food.",
             "Water bill ₹380 due 20 May.", "Yoga every Tuesday at 6 am.", "Dentist on 18 May at 5 pm."]

    @pytest.mark.parametrize("question", [
        "What did the principal say about next week?",
        "What's changing at the canteen from next month?",
        "Any news about the school timings from next week?",
        "What are the new canteen rules from next month?",
    ])
    def test_a_question_about_what_was_said_is_a_note_question(self, tmp_path, question):
        s = store_with(tmp_path, self.NOTES)
        assert route(question, MON, None, s.items(include_updates=False)).kind == "meaning"

    @pytest.mark.parametrize("question,kind", [
        ("What bills are due next week?", "window"),
        ("Anything happening next week?", "window"),
        ("What do I have to pay next month?", "window"),
        ("Which appointments do I have next week?", "window"),
        ("What's my plan for next week?", "plan"),
    ])
    def test_a_question_asking_for_dated_things_is_still_a_list(self, tmp_path, question, kind):
        s = store_with(tmp_path, self.NOTES)
        assert route(question, MON, None, s.items(include_updates=False)).kind == kind


class TestRouterNamedDebts:

    SAVED = ["Verma uncle owes me ₹2,200 for the cement bags.", "Rent ₹15,000 on the 1st of every month."]

    @pytest.mark.parametrize("question", [
        "Joshi ka udhaar kitna baaki hai?",
        "How much did Mehta borrow?",
        "Kitna baaki hai Desai ka?",
        "How much does Fernandes owe?",
    ])
    def test_money_owed_by_a_named_person_is_a_memory_question(self, tmp_path, question):
        s = store_with(tmp_path, self.SAVED)
        r = route(question, MON, None, s.items(include_updates=False))
        assert r.kind in ("lookup", "status") and r.personal

    def test_the_answer_says_nothing_is_saved_about_that_person(self, tmp_path):
        s = store_with(tmp_path, self.SAVED)
        a = Assistant(s, FakeModel()).ask("Joshi ka udhaar kitna baaki hai?", MON)
        assert "Joshi" in a.text and "don't have" in a.text and "2,200" not in a.text

    @pytest.mark.parametrize("question", ["When was Gandhi born?", "Who wrote Godaan?", "What is the capital of Kerala?"])
    def test_general_questions_with_names_stay_general(self, tmp_path, question):
        s = store_with(tmp_path, self.SAVED)
        assert route(question, MON, None, s.items(include_updates=False)).kind == "general"


class TestRouterNoteAdvice:

    SAVED = ["Ma'am said the chemistry practical will test only titration, and we must carry a lab coat.",
             "Bus pass renewal ₹600 due 25 May.", "Cricket practice every Saturday at 7 am."]

    @pytest.mark.parametrize("question", ["What should I prepare for the chemistry practical?",
                                          "what should i study for the practical?",
                                          "What should I bring for the titration practical?"])
    def test_what_should_i_about_a_saved_note_is_a_note_question(self, tmp_path, question):
        s = store_with(tmp_path, self.SAVED)
        assert route(question, MON, None, s.items(include_updates=False)).kind == "meaning"

    @pytest.mark.parametrize("question", ["What should I cook for dinner tonight?", "What should I do to sleep better?"])
    def test_advice_with_no_matching_note_stays_advice(self, tmp_path, question):
        s = store_with(tmp_path, self.SAVED)
        assert route(question, MON, None, s.items(include_updates=False)).kind in ("writing", "mixed")


# ---------------------------------------------------------------- 2. specific-item check: the right person

class TestThePersonAsked:

    SAVED = ["Anjali's parent-teacher meeting on 22 May at 9 am.", "Rohan's school bus fee ₹3,000 due 28 May.",
             "Mom's cataract check-up on 25 May at 11 am."]

    @pytest.mark.parametrize("question,name", [
        ("Rohan's parent-teacher meeting is when?", "Rohan"),
        ("When is Rohan's parent-teacher meeting?", "Rohan"),
        ("Rohan ki parent-teacher meeting kab hai?", "Rohan"),
    ])
    def test_another_persons_item_is_not_given(self, tmp_path, question, name):
        s = store_with(tmp_path, self.SAVED)
        a = Assistant(s, FakeModel()).ask(question, MON)
        assert "don't have" in a.text and name in a.text
        assert "22 May" not in a.text and "9:00" not in a.text and "9 am" not in a.text

    def test_a_first_word_that_owns_something_is_a_name(self):
        assert "!Rohan" in specific_terms("Rohan's parent-teacher meeting is when?")
        assert "!Shinde" not in specific_terms("When is the meeting?")
        assert not any(t.lower() == "!mom" for t in specific_terms("Mom's check-up kab hai?"))
        assert not any(t.lower() == "!aaj" for t in specific_terms("Aaj ka plan bata do."))

    def test_the_right_persons_item_is_still_found(self, tmp_path):
        s = store_with(tmp_path, self.SAVED)
        r = route("Anjali's parent-teacher meeting is when?", MON, None, s.items(include_updates=False))
        a = Assistant(s, FakeModel(["Anjali's parent-teacher meeting is on Saturday 22 May at 9:00 am."])).ask(
            "Anjali's parent-teacher meeting is when?", MON)
        assert r.kind == "lookup" and "don't have" not in a.text


# ---------------------------------------------------------------- 3. specific-item check: context words

class TestContextWords:

    def test_context_words_are_dropped_only_when_a_thing_remains(self):
        assert needed_terms(["!Rohit", "college", "exams"]) == ["!Rohit", "exams"]
        assert needed_terms(["school"]) == ["school"]                       # "When is the school fee due?"
        assert needed_terms(["!Divya", "school"]) == ["!Divya", "school"]   # nothing else names the thing
        assert needed_terms(["office", "party"]) == ["party"]

    def test_a_note_without_the_context_word_answers(self, tmp_path):
        s = store_with(tmp_path, ["Tanvi's coach called: Tanvi must bring her own racket to the tournament or she can't play.",
                                  "Electricity bill ₹1,240 due 21 May."])
        a = Assistant(s, FakeModel()).ask("Tanvi ke school wale kya bole about the tournament?", MON)
        assert a.route in ("lookup", "meaning") and "nothing about" not in a.text
        assert any("racket" in f for f in a.facts)          # the note was given to the model to answer from

    def test_a_missing_thing_is_still_refused(self, tmp_path):
        s = store_with(tmp_path, ["Tanvi's coach called about the tournament.", "Electricity bill ₹1,240 due 21 May."])
        a = Assistant(s, FakeModel()).ask("When is Tanvi's school annual day?", MON)
        assert "nothing about" in a.text or "don't have" in a.text


# ---------------------------------------------------------------- 4. update linking: short forms and stems

class TestLinking:

    def test_same_word(self):
        assert same_word("physio", "physiotherapy") and same_word("tuitions", "tuition")
        assert not same_word("train", "training") and not same_word("gas", "gastro")

    @pytest.mark.parametrize("first,change,field,new", [
        ("Physiotherapy every Monday and Thursday at 5 pm at City Clinic.", "Physio moved to 6 pm from this week, same days.", "time", "18:00"),
        ("Appointment with the eye specialist on 20 May at 10 am.", "Eye specialist appt postponed to 24 May.", "date", "2027-05-24"),
        ("Neha's birthday party on 15 May at 7 pm.", "Neha's bday party shifted to 16 May.", "date", "2027-05-16"),
        ("Badminton coaching every Saturday at 7 am.", "Coaching shifted to 8 am from this week.", "time", "08:00"),
    ])
    def test_a_change_with_a_short_form_is_linked(self, tmp_path, first, change, field, new):
        s = store_with(tmp_path, [first])
        r = s.add(change, date(2027, 5, 11))
        assert r["linked_to"] is not None, r
        target = s.get(r["linked_to"]) if isinstance(r["linked_to"], int) else s.get(r["linked_to"]["id"])
        assert target[field] == new

    def test_a_change_about_something_else_is_not_linked(self, tmp_path):
        s = store_with(tmp_path, ["Gas bill ₹900 due 15 May.", "Physiotherapy every Monday at 5 pm."])
        r = s.add("Water bill moved to 19 May.", date(2027, 5, 11))
        gas = [i for i in s.items(include_updates=False) if "Gas" in i["text"]][0]
        assert gas["date"] == "2027-05-15"


# ---------------------------------------------------------------- 5. extraction: events at a time are not deadlines

class TestEventAtATime:

    @pytest.mark.parametrize("sentence,kind", [
        ("Annual day at Rohan's school on 14 June at 5 pm, parents must attend.", "appointment"),
        ("Plumber comes on 3 June at 11 am to fix the kitchen tap.", "appointment"),
        ("Courier guy will come on 2 June at 4 pm to collect the parcel.", "appointment"),
        ("Society meeting on 6 June at 7 pm, everyone has to be there.", "appointment"),
        ("Dry-cleaning pickup at 7 pm on 9 June.", "task"),
        ("Submit the project report on 5 June at 5 pm.", "task"),
        ("Project report due on 5 June by 5 pm.", "task"),
        ("Train to Pune on 5 June at 6 am.", "travel"),
        ("Mid-term exam on 9 June at 10 am.", "exam"),
    ])
    def test_kind(self, sentence, kind):
        assert extract(sentence, MON).kind == kind


# ---------------------------------------------------------------- 6. Qwen's weekdays only for repeats

class TestOneOffWeekday:

    def test_a_weekday_naming_a_date_is_not_a_repeat(self, tmp_path):
        reply = item_json(kind="important_date", date="2027-06-24", weekdays=["Thursday"])
        model = FakeModel([reply])
        s = store_with(tmp_path, ["Rath Yatra this year falls on Thursday, 24 June."], extractor=HybridExtractor(model))
        item = s.items(include_updates=False)[0]
        assert item["weekdays"] == [] and item["date"] == "2027-06-24"
        days = list(s.occurrences(item, date(2027, 6, 1), date(2027, 6, 30)))
        assert days == [date(2027, 6, 24)]

    def test_a_repeat_keeps_its_weekdays(self, tmp_path):
        reply = item_json(kind="routine", time=None, weekdays=["Thursday"])
        model = FakeModel([reply])
        s = store_with(tmp_path, ["Sitar lessons happen each Thursday."], extractor=HybridExtractor(model))
        item = s.items(include_updates=False)[0]
        assert item["weekdays"] == ["Thursday"]


# ---------------------------------------------------------------- 7. wording

class TestWording:

    @pytest.mark.parametrize("sentence,title", [
        ("Swimming every Monday, Wednesday and Friday at 6 am.", "Swimming"),
        ("Thyronorm every morning at 7 am before tea.", "Thyronorm"),
        ("Every Sunday at 10 am I call Nani.", None),         # nothing before "every": the title is not emptied
    ])
    def test_titles_drop_the_repeat(self, sentence, title):
        made = make_title(sentence)
        assert made.strip()
        if title:
            assert made == title

    def test_a_continuation_is_joined_to_the_lead(self):
        assert join_continuation("Your Friday has a dentist visit at 5 pm,", "and a call at 8 pm.") == \
            ("Your Friday has a dentist visit at 5 pm and a call at 8 pm.", "")
        assert join_continuation("Your Friday is busy.", "and then dinner.")[1] == ""
        assert join_continuation("Your Friday is busy.", "Have a good day!") == ("Your Friday is busy.", "Have a good day!")


# ---------------------------------------------------------------- 8. marker: whole months

class TestMarkerMonths:

    @pytest.mark.parametrize("question,today,period", [
        ("What's due in September?", date(2027, 8, 20), (date(2027, 9, 1), date(2027, 9, 30))),
        ("What do I have to pay during March?", date(2027, 5, 2), (date(2028, 3, 1), date(2028, 3, 31))),
        ("Anything due in May?", date(2027, 5, 10), (date(2027, 5, 1), date(2027, 5, 31))),
        ("What's coming up next month?", date(2027, 12, 10), (date(2028, 1, 1), date(2028, 1, 31))),
        ("What happens in the month of February 2028?", date(2027, 6, 1), (date(2028, 2, 1), date(2028, 2, 29))),
    ])
    def test_asked_period(self, question, today, period):
        assert asked_period(question, today) == period

    def test_the_month_end_is_not_invented(self):
        task = {"id": "T-1", "today": "2027-08-20", "question": "What's due in September?", "memory": [
            {"said": "Library fine ₹50 due 7 September.", "item": {"type": "bill", "date": "2027-09-07", "amount": 50}}],
            "rules": {"must_include": [{"amount": 50}]}, "allow": []}
        reply = "Due in September (Wednesday 1 September to Thursday 30 September):\n- Tuesday 7 September: Library fine, ₹50"
        assert score_task(task, reply)["passed"]
