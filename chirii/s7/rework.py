"""
S7 data rework after the owner's check of 20 (5 Dec). No new 7B writing: only a yes/no fluency check by the 7B.

1. Re-verify: every kept reader sentence is re-checked with the verifier, its sample regenerated from its seed.
2. Answers: each kept answer gets a code-template Hinglish question (kab / kis din / kab tak / kitne baje / kitna /
   kitne paise) in place of the 7B's question, its prompt is rebuilt by the app as it is now (all times in "Current
   details", a corrected amount marked), and the 7B's answer is re-marked: it must give every value asked (every
   time of the item), no date, time or amount from another fact, must not repeat the question, and must pass the
   fluency check.
3. Hinglish reader sentences written by the 7B must pass the fluency check ("Is this a natural, meaningful sentence?").

Results go to rework_*.jsonl; the finish stage uses them. Resumable: the fluency answers are cached.
"""

import argparse
import json
import random
import re
import shutil
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chirii.s7 import templates
from chirii.s7.build_data import (FIRST_READER_ATTEMPTS, OUT, SECRET, SEED, Capture, log, rows, said_days, task_item,
                                  to_item)
from chirii.s7.sampler import Sample, sample
from chirii.s7.verify import problems, subject

TOPUP_TYPES = ["income", "repeat_monthly", "owe_by_me"]      # the reader top-up's --types (5 Dec)
FIRST_ANSWER_ATTEMPTS = 3560                                  # answers before the "how much" top-up (5 Dec)


# ---------------------------------------------------------------- regenerating samples and their subjects

def regenerate(r: Dict[str, Any]) -> Sample:
    """The reader row's sample, drawn again from its seed (as build_data.reader_attempt drew it)."""
    s = sample(random.Random(SEED * 1000 + r["i"]), None if r["i"] < FIRST_READER_ATTEMPTS else TOPUP_TYPES)
    if s.item != r["item"] or s.type_name != r["type"]:
        raise ValueError(f"reader row {r['i']} does not regenerate")
    return s


Q = {   # Hinglish question templates by (field, what the item is); {S} at the start of a sentence, {s} inside one
    ("date", "thing"): ["{S} kab hai?", "{S} kis din hai?", "Kab hai {s}?", "{S} ki date kya hai?", "{S} kaunse din hai?",
                        "{S} kab ka hai?", "Kis din hai {s}?", "{S} kab hai, yaad hai?"],
    ("date", "due"): ["{S} kab tak bharna hai?", "{S} kab tak dena hai?", "{S} ki last date kya hai?", "{S} kab due hai?",
                      "Kab tak dena hai {s}?", "{S} kis din tak bharna hai?"],
    ("date", "task"): ["{S} kab tak karna hai?", "Kab tak {s}?", "{S} ki last date kya hai?", "{S} kis din tak karna hai?"],
    ("date", "range"): ["{S} kab se kab tak hai?", "{S} kis din se kis din tak hai?", "{S} kab hai?"],
    ("date", "owe"): ["{S} ko paise kab tak dene hain?", "{S} ko kab tak lautana hai?", "Kab tak dene hain {s} ko paise?"],
    ("date", "comes"): ["{S} kis din aayega?", "{S} kab aayega?", "Kis din aayega {s}?"],
    ("time", "do"): ["{S} kitne baje dena hai?", "Kitne baje dena hai {s}?", "{S} ka time kya hai?"],
    ("date", "person"): ["{S} kab paise wapas karega?", "{S} se paise kab milenge?", "{S} kis din paise lautayega?"],
    ("date", "refund"): ["{S} se refund kab aayega?", "{S} ka refund kab tak milega?"],
    ("time", "thing"): ["{S} kitne baje hai?", "Kitne baje hai {s}?", "{S} ka time kya hai?", "{S} kis time pe hai?",
                        "{S} kitne baje?", "{S} kitne baje se hai?"],
    ("time", "medicine"): ["{S} kitne baje leni hai?", "{S} kab kab leni hai, kitne baje?", "Kitne baje leni hai {s}?",
                           "{S} ka time kya hai?"],
    ("time", "comes"): ["{S} kitne baje aayega?", "Kitne baje aayega {s}?", "{S} ka time kya hai?"],
    ("amount", "thing"): ["{S} kitna hai?", "{S} ke kitne paise dene hain?", "{S} kitne ka hai?", "{S} ka amount kitna hai?",
                          "Kitna dena hai {s} ka?", "{S} kitne paise ka hai?"],
    ("amount", "ready"): ["{S} ke liye kitna cash ready rakhna hai?", "{S} ke liye kitne paise chahiye?"],
    ("amount", "income"): ["{S} kitni aati hai?", "{S} kitna milta hai?", "Har mahine {s} kitna aata hai?",
                           "{S} ke kitne paise aate hain?"],
    ("amount", "owe"): ["{S} ko kitne paise dene hain?", "{S} ko kitna lautana hai?", "Kitna dena hai {s} ko?"],
    ("amount", "person"): ["{S} se kitne paise milne hain?", "{S} kitna wapas karega?", "{S} ko kitne diye the, kitna milna hai?"],
    ("amount", "refund"): ["{S} se kitna refund aana hai?", "{S} ka refund kitne ka hai?"],
}


DOING = {"water the plants": "plants ko paani", "feed the dog": "dog ko khana"}   # routines said as a verb


def question(i: int, field: str, s: Sample, asked: Dict[str, Any]) -> str:
    """A code-template Hinglish question about the asked item's field."""
    role, words = subject(s)
    kind = asked["kind"]
    if field == "date":
        group = ("range" if asked.get("end_date") else "owe" if s.type_name == "owe_by_me" else "comes"
                 if s.type_name == "someone_comes" else "person" if role == "person" else "refund" if role == "refund"
                 else "task" if kind == "task" else "due" if kind == "bill" else "thing")
    elif field == "time":
        group = ("medicine" if kind == "medicine" else "comes" if s.type_name == "someone_comes"
                 else "do" if words in DOING else "thing")
    else:
        group = ("owe" if s.type_name == "owe_by_me" else "person" if role == "person" else "refund" if role == "refund"
                 else "ready" if s.type_name == "keep_ready" else "income" if kind == "income" else "thing")
    template = random.Random(SEED * 9000 + i).choice(Q[(field, group)])
    words = DOING.get(words, words)
    words = re.sub(r"^(the|a|an|my)\s+", "", words, flags=re.I)
    return template.replace("{S}", words[:1].upper() + words[1:]).replace("{s}", words)


# ---------------------------------------------------------------- replaying an answer attempt

def replay(i: int, pool: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The target, the other sentences, today and the asked field of answer attempt i, as the answers stage drew them
    (the first run's logic before the top-up, the fixed logic after)."""
    rng = random.Random(SEED * 7000 + i)
    target = rng.choice([r for r in pool if any(r["item"].get(k) is not None for k in ("date", "time", "amount"))
                         and r["item"].get("action") in (None, "moved", "changed")])
    if i < FIRST_ANSWER_ATTEMPTS:
        others = rng.sample([r for r in pool if r is not target], rng.randrange(3, 8))
        only = None
    else:
        today = max(said_days(target)) + timedelta(days=rng.randrange(0, 3))
        near = [r for r in pool if r is not target and all(today - timedelta(days=120) <= d <= today for d in said_days(r))]
        if len(near) < 3:
            return None
        others = rng.sample(near, min(len(near), rng.randrange(3, 8)))
        only = ["amount"]
    entries = []
    for r in others + [target]:
        if r.get("earlier"):
            entries.append((r["earlier"]["said"], date.fromisoformat(r["earlier"]["said_on"]), r["earlier"]["item"]))
        entries.append((r["said"], date.fromisoformat(r["said_on"]), r["item"]))
    entries.sort(key=lambda e: e[1])
    asked = target["item"] if target["item"]["kind"] != "update" else \
        {**target["earlier"]["item"], **{k: v for k, v in target["item"].items() if v is not None and k not in ("kind", "action")}}
    fields = [k for k in ("date", "time", "amount") if asked.get(k) is not None and (not only or k in only)]
    if not fields:
        return None
    field = rng.choice(fields)
    if i < FIRST_ANSWER_ATTEMPTS:
        today = max(e[1] for e in entries) + timedelta(days=rng.randrange(0, 3))
    return {"target": target, "entries": entries, "asked": asked, "field": field, "today": today}


# ---------------------------------------------------------------- checks

def fluent(text: str, url: str, model: str) -> bool:
    """The 7B's yes/no at temperature 0: is this a natural, meaningful sentence?"""
    body = {"model": model, "temperature": 0, "max_tokens": 2,
            "messages": [{"role": "system", "content": "You judge short messages written by people in India, in English "
                                                       "or Hinglish (Hindi in Latin letters mixed with English). Reply with "
                                                       "one word: yes or no."},
                         {"role": "user", "content": f"Is this a natural, meaningful sentence?\n\n{text}"}]}
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    return reply.strip().lower().startswith("yes")


def words_of(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def repeats_question(answer: str, questions: List[str]) -> bool:
    """The answer contains a question, or opens with a question's first three words."""
    a = words_of(answer)
    a_text = " ".join(a)
    for q in questions:
        w = words_of(q)
        if len(w) >= 3 and (" ".join(w) in a_text or a[:3] == w[:3]):
            return True
    return False


def must_include(field: str, asked: Dict[str, Any]) -> List[Dict[str, Any]]:
    if field == "time":
        return [{"time": t} for t in [asked["time"], *asked.get("extra_times", [])]]
    if field == "date":
        return [{"date": asked["date"]}] + ([{"date": asked["end_date"]}] if asked.get("end_date") else [])
    return [{"amount": asked["amount"]}]


def answer_problems(answer: str, old_question: str, new_question: str, plan: Dict[str, Any], given_lines: str) -> List[str]:
    from chirii.app.memory.extract import find_times
    from chirii.eval.scoring import invented_facts, score_task
    entries, asked, field, today = plan["entries"], plan["asked"], plan["field"], plan["today"]
    task = {"id": "x", "today": today.isoformat(), "question": new_question, "allow": [],
            "memory": [{"said": t, "item": task_item(it)} for t, _, it in entries],
            "rules": {"must_include": must_include(field, asked)}}
    found = score_task(task, answer)["failures"]
    # nothing from another fact: values must belong to the asked item (its sentence and its change)
    target = plan["target"]
    own = [(target["said"], target["item"])] + ([(target["earlier"]["said"], target["earlier"]["item"])] if target.get("earlier") else [])
    alone = {**task, "memory": [{"said": t, "item": task_item(it)} for t, it in own]}
    other = {k: v for k, v in invented_facts(answer, alone).items() if v}
    if other:
        found.append(f"value from another fact {other}")
    times = {asked.get("time"), *asked.get("extra_times", [])} - {None}
    said_times = {t for _, t in find_times(answer)[0]}          # resolved clock times (7:15 pm is 19:15 only)
    if said_times - times:
        found.append(f"time from another fact {sorted(said_times - times)}")
    if repeats_question(answer, [old_question, new_question]):
        found.append("repeats the question")
    return found


# ---------------------------------------------------------------- stages

def stage_reverify() -> None:
    """Re-run the verifier on every kept reader sentence (regenerated samples) and every template sentence."""
    out, dropped = [], 0
    for r in rows("reader_attempts.jsonl"):
        if not r["kept"]:
            continue
        s = regenerate(r)
        found = problems(s, r["said"])
        if r.get("earlier"):
            found += [f"earlier: {p}" for p in problems(s.earlier, r["earlier"]["said"])]
        out.append({"id": f"r{r['i']}", "problems": found})
        dropped += bool(found)
    again = templates.make("monthly", 200, SEED + 11) + templates.make("income", 150, SEED + 12)
    stored = {(r["type"], r["i"]): r for r in rows("template_attempts.jsonl")}
    for r in again:
        if r["kept"]:
            same = stored.get((r["type"], r["i"]), {}).get("said") == r["said"]
            found = [] if same else ["does not regenerate"]
            out.append({"id": f"t{r['type'][:3]}{r['i']}", "problems": found})
            dropped += bool(found)
    (OUT / "rework_reverify.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    log(f"rework reverify: {len(out)} checked, {dropped} fail the verifier now")


class FluencyCache:
    def __init__(self, url: str, model: str):
        self.url, self.model, self.lock = url, model, threading.Lock()
        self.path = OUT / "rework_fluency.jsonl"
        self.known = {r["text"]: r["fluent"] for r in rows("rework_fluency.jsonl")} if self.path.exists() else {}

    def __call__(self, text: str) -> bool:
        if text in self.known:
            return self.known[text]
        verdict = fluent(text, self.url, self.model)
        with self.lock:
            self.known[text] = verdict
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"text": text, "fluent": verdict}, ensure_ascii=False) + "\n")
        return verdict


def stage_fluency(args) -> None:
    """The 7B's yes/no on every Hinglish reader sentence it wrote."""
    check = FluencyCache(args.url, args.model)
    texts = [r["said"] for r in rows("reader_attempts.jsonl") if r["kept"] and r["lang"] == "hi"]
    with ThreadPoolExecutor(args.workers) as pool:
        verdicts = list(pool.map(check, texts))
    log(f"rework fluency (reader, Hinglish): {len(texts)} checked, {verdicts.count(False)} not fluent")


def stage_answers(args) -> None:
    from chirii.app.assistant import Assistant
    from chirii.app.memory.embeddings import HashEmbedder
    from chirii.app.memory.store import MemoryStore
    check = FluencyCache(args.url, args.model)
    pool = [r for r in rows("reader_attempts.jsonl") if r["kept"]]
    first_pool = [r for r in pool if r["i"] < FIRST_READER_ATTEMPTS]
    samples = {r["i"]: regenerate(r) for r in pool}
    kept_attempts = [a for a in rows("answer_attempts.jsonl") if a["kept"]]
    root = Path(tempfile.mkdtemp(prefix="s7-rework-"))

    def one(a: Dict[str, Any]) -> Dict[str, Any]:
        i = a["i"]
        rec: Dict[str, Any] = {"i": i, "old_question": a["question"], "answer": a["answer"]}
        plan = replay(i, first_pool if i < FIRST_ANSWER_ATTEMPTS else pool)
        # the replay must give the same day and the same asked field (the target's sentence can be shown with moved
        # values left out, so it is not compared as text)
        from chirii.app.formatting import say_date
        if plan is None or (a.get("field") and a["field"] != plan["field"])                 or f"Today is {say_date(plan['today'].isoformat())}." not in a["messages"][0]["content"]:
            return {**rec, "problems": ["replay does not match"]}
        s = samples[plan["target"]["i"]]
        q = question(i, plan["field"], s.earlier if plan["target"].get("earlier") else s, plan["asked"])
        rec.update(question=q, field=plan["field"], asked_kind=plan["asked"]["kind"], target=f"r{plan['target']['i']}",
                   given=[f"r{r['i']}" for r in pool if r["said"] in {e[0] for e in plan["entries"]}])
        targets = {e[0]: e[2] for e in plan["entries"]}
        store = MemoryStore(root, f"rw{i}", SECRET, HashEmbedder(), extractor=lambda text, said_on: to_item(targets[text], text, said_on))
        try:
            for text, said_on, _ in plan["entries"]:
                store.confirm(store.add(text, said_on)["item"]["id"])
            capture = Capture()
            Assistant(store, capture).ask(q, plan["today"])
        finally:
            store.delete_all()
        if capture.answer_messages is None:
            return {**rec, "problems": ["answered by code, not by the model"]}
        found = answer_problems(a["answer"], a["question"], q, plan, capture.answer_messages[1]["content"])
        if not found and not check(a["answer"]):
            found = ["answer not fluent"]
        return {**rec, "problems": found, "kept": not found,
                "messages": capture.answer_messages + [{"role": "assistant", "content": a["answer"]}]}

    try:
        with ThreadPoolExecutor(args.workers) as ex:
            out = list(ex.map(one, kept_attempts))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    (OUT / "rework_answers.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    log(f"rework answers: {sum(1 for x in out if x.get('kept'))} kept of {len(out)}")


def stage_hinglish() -> None:
    """Every Hinglish reader sentence the 7B wrote, rewritten from code templates on the same item (owner, 5 Dec)."""
    from chirii.s7 import hinglish
    out = []
    for r in rows("reader_attempts.jsonl"):
        if r["kept"] and r["lang"] == "hi":
            made = hinglish.make(regenerate(r), r["i"])
            out.append({"id": f"r{r['i']}", "i": r["i"], "type": r["type"], "was": r["said"], **made})
    (OUT / "rework_hinglish.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    log(f"hinglish: {sum(r['kept'] for r in out)} of {len(out)} 7B Hinglish sentences rewritten from templates")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reverify", "fluency", "answers", "hinglish"])
    parser.add_argument("--url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--model", default="qwen2.5-7b-instruct-q4_k_m")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    {"reverify": lambda a: stage_reverify(), "fluency": stage_fluency, "answers": stage_answers,
     "hinglish": lambda a: stage_hinglish()}[args.stage](args)


if __name__ == "__main__":
    main()
