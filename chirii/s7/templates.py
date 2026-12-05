"""
Monthly bills and monthly income written from code templates, not by the 7B (owner, 5 Dec). The 7B's read-back ran
amounts on into huge numbers for these sentences, so few of its sentences survived (54 monthly, 11 income of the 5 Dec
build). Code fixes every value as for the 7B's sentences (chirii/s7/sampler.py); the same verifier (chirii/s7/verify.py)
checks every sentence; only the 7B read-back is skipped, because the template says by construction who pays whom.

Templates are the builder's own, fictional, and written fresh for S7 (not from any evaluation set); the finish stage's
contamination check covers them like every other example.
"""

import random
from datetime import date
from typing import Any, Dict, List, Tuple

from chirii.s7.sampler import Sample, amount_phrase, amount_value, said_on_day
from chirii.s7.verify import problems

BILLS = ["rent", "home loan EMI", "car loan EMI", "tuition fees", "maid's salary", "society maintenance", "SIP",
         "milk bill", "school van fee", "cook's salary", "driver's salary", "insurance premium", "chit fund",
         "gym fee", "internet bill", "education loan EMI"]
BILL_RANGE = {"milk bill": (600, 4000), "internet bill": (400, 2000), "gym fee": (800, 3500), "SIP": (500, 25000),
              "school van fee": (1000, 4000)}
INCOMES = ["salary", "pension", "FD interest", "rent from the tenant", "shop rent", "tuition income", "consulting fee"]
INCOME_RANGE = {"FD interest": (2000, 30000), "shop rent": (8000, 45000), "tuition income": (5000, 30000)}
FEMININE = {"salary", "pension", "tuition income", "consulting fee"}      # Hinglish verb agreement: aati / aata

EN_DAYS = ["on the {d} of every month", "on the {d} of each month", "every month on the {d}"]
HI_DAYS = ["har mahine {n} tareekh ko", "har mahine ki {n} tareekh ko", "every month {d} ko"]

MONTHLY_EN = [
    "{What} of {amt} {when}.", "Pay {what} {amt} {when}.", "{What} {amt}, due {when}.", "I pay {amt} {what} {when}.",
    "{What} is {amt}, to be paid {when}.", "Remember: {what} {amt} {when}.", "{What} - {amt} - {when}",
    "my {what} is {amt} n its due {when}", "{amt} {what} {when}.", "Need to pay {what} ({amt}) {when}.",
    "{What}: {amt}, {when}.", "{What} {amt} gets debited {when}.", "Set aside {amt} for {what} {when}.",
    "{What} of {amt} is due {when}.", "pay {what} {amt} {when}", "{What} {amt} payable {when}.",
    "I give {amt} for {what} {when}.", "{What} amount {amt}, paid {when}.", "The {what} of {amt} has to be paid {when}.",
    "{What} {amt} {when}, dont forget", "{amt} for {what}, {when}.", "{What} goes out {when}, {amt}.",
    "Keep paying {what} {amt} {when}.", "{What} ({amt}) {when}.", "note: {what} {amt} {when}",
    "Monthly {what} of {amt}, paid {when}.",
]
MONTHLY_HI = [
    "{When} {what} {amt} dena hai.", "{What} {amt} {when} bharna hai.", "{What} ka {amt} {when} dena hai.",
    "{When} {what} {amt}.", "{amt} {what} {when} jaata hai.", "{What} {amt} hai, {when}.",
    "{When} {what} ke {amt} dene hote hain.", "{What} {when} {amt} pay karna hai.",
]
INCOME_EN = [
    "My {what} of {amt} comes {when}.", "I get {amt} {what} {when}.", "{What} {amt} is credited {when}.",
    "I receive {amt} as {what} {when}.", "{What}: {amt}, comes {when}.", "{amt} {what} gets credited {when}.",
    "Receive {what} of {amt} {when}.", "{What} of {amt} arrives {when}.", "I receive {amt} {what} {when}.",
    "{What} {amt} comes in {when}.", "my {what} {amt} comes {when}", "{What} of {amt} is paid to me {when}.",
    "{amt} {what} {when}, credited to my account.", "{What} ({amt}) comes {when}.", "I am paid {amt} {what} {when}.",
    "{What} is {amt}, credited {when}.", "Expect {what} {amt} {when}.", "{What} money {amt} comes {when}.",
    "{When} I get my {what} of {amt}.", "{What} {amt} reaches my account {when}.", "income: {what} {amt} {when}",
    "{What} of {amt} gets deposited {when}.", "I earn {amt} {what}, it comes {when}.", "{amt} {what} comes {when}.",
    "Getting {what} {amt} {when}.", "{What} credited {when}, {amt}.",
]
INCOME_HI = [
    "{When} {what} {amt} {aati}.", "{What} {amt} {when} {milti}.", "{When} {amt} {what} credit hoti hai.",
    "{What} ke {amt} {when} aate hain.", "{What} {amt} hai, {when} {aati}.", "{When} {what} ke {amt} milte hain.",
    "{amt} {what} {when} account mein {aati}.",
]


# at least 20 Hinglish phrasings each (owner, 5 Dec): the lists above are replaced by the Hinglish template set
from chirii.s7.hinglish import T as _HINGLISH  # noqa: E402
MONTHLY_HI, INCOME_HI = _HINGLISH["monthly"], _HINGLISH["income"]


def day_suffix(d: int) -> str:
    return "th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")


def write(rng: random.Random, kind: str, lang: str, said_on: date) -> Tuple[Sample, str]:
    """One code-fixed item and its template sentence. kind: "monthly" (a bill) or "income"."""
    if kind == "monthly":
        what = rng.choice(BILLS)
        low, high = BILL_RANGE.get(what, (1500, 35000))
        day = rng.choice([1, 2, 3, 5, 5, 7, 10, 10, 12, 15, 20, 25, 28])
        templates = MONTHLY_HI if lang == "hi" else MONTHLY_EN
        item = {"kind": "bill"}
    else:
        what = rng.choice(INCOMES)
        low, high = INCOME_RANGE.get(what, (8000, 90000))
        day = rng.choice([1, 1, 2, 5, 7, 10, 25, 28, 30])
        templates = INCOME_HI if lang == "hi" else INCOME_EN
        item = {"kind": "income"}
    a = amount_value(rng, low, high)
    amt = amount_phrase(rng, a)
    d = f"{day}{day_suffix(day)}"
    when = rng.choice(HI_DAYS if lang == "hi" else EN_DAYS).format(d=d, n=day)
    template = rng.choice(templates)
    fem = what in FEMININE
    text = template.format(what=what, What=what[0].upper() + what[1:], amt=amt, when=when,
                           When=when[0].upper() + when[1:], aati="aati hai" if fem else "aata hai",
                           milti="milti hai" if fem else "milta hai")
    item.update(amount=a, day_of_month=day)
    type_name = "repeat_monthly" if kind == "monthly" else "income"
    return Sample(type_name, lang, said_on, item, f"template: {template}", [amt, when]), text


def make(kind: str, n: int, seed: int) -> List[Dict[str, Any]]:
    """Attempts until n pass the verifier (records shaped like reader attempts, marked source "template")."""
    out: List[Dict[str, Any]] = []
    k = 0
    while sum(r["kept"] for r in out) < n and k < n * 20:
        rng = random.Random(seed * 100_000 + k)
        lang = rng.choices(["en", "in", "hi"], weights=[45, 35, 20])[0]
        s, text = write(rng, kind, lang, said_on_day(rng))
        found = problems(s, text)
        out.append({"i": k, "source": "template", "type": s.type_name, "lang": lang, "said_on": s.said_on.isoformat(),
                    "item": s.item, "said": text, "template": s.brief[len("template: "):], "problems": found,
                    "kept": not found})
        k += 1
    return out
