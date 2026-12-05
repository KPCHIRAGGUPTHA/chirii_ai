"""The X1 scoring rule on made-up items (not from X1)."""

from chirii.s7.x1_scoring import change_result, score


def reading(**values):
    base = {"kind": "note", "date": None, "end_date": None, "time": None, "extra_times": [], "amount": None,
            "day_of_month": None, "weekdays": [], "every_day": False, "action": None}
    base.update(values)
    return base


def test_part_paid_amount_is_scored_as_paid_amount():
    earlier = {"type": "bill", "date": "2027-03-20", "amount": 5000}
    gold = {"type": "update", "action": "part_paid", "changes": 0, "result": {"paid_amount": 2000}}
    r = reading(kind="update", action="part_paid", amount=2000)
    assert change_result(r, earlier) == {"paid_amount": 2000}
    assert score(gold, r, earlier)
    assert not score(gold, reading(kind="update", action="part_paid", amount=3000), earlier)
    assert not score(gold, reading(kind="update", action="paid"), earlier)


def test_a_second_part_payment_adds_to_what_was_paid():
    earlier = {"type": "bill", "date": "2027-03-20", "amount": 5000, "paid_amount": 1000}
    gold = {"type": "update", "action": "part_paid", "changes": 0, "result": {"paid_amount": 3000}}
    assert score(gold, reading(kind="update", action="part_paid", amount=2000), earlier)


def test_group_c_may_repeat_an_unchanged_value_exactly():
    earlier = {"type": "appointment", "date": "2027-03-14", "times": ["10:00"]}
    gold = {"type": "update", "action": "moved", "changes": 0, "result": {"date": "2027-03-16"}}
    assert score(gold, reading(kind="update", action="moved", date="2027-03-16", time="10:00"), earlier)
    assert not score(gold, reading(kind="update", action="moved", date="2027-03-16", time="11:00"), earlier)


def test_items_need_every_gold_field_and_nothing_else():
    gold = {"type": "medicine", "times": ["08:00", "20:00"], "every_day": True}
    assert score(gold, reading(kind="medicine", time="08:00", extra_times=["20:00"], every_day=True))
    assert not score(gold, reading(kind="medicine", time="08:00", every_day=True))
    assert not score(gold, reading(kind="medicine", time="08:00", extra_times=["20:00"], every_day=True, amount=50))
