"""
Builds S7's training data on the laptop (chirii/PLAN.md, S7 "Data"). Fictional data only. Resumable: every stage
appends to its own file and skips the attempts it already made, so the run can be stopped and started again.

Stages (run in this order; the 7B writer serves stages 1-3, plain Qwen 1.5B serves stage 4):
    reader    code fixes an item, the 7B phrases it, code verifies it (changes also need the earlier sentence and a
              working link); the training example is the S7 reader prompt and the item as JSON
    answers   Hinglish questions about saved items: the 7B writes the question; the app builds the exact answer prompt
              (its router and memory lines); the 7B answers; the marker keeps it only if the asked value is right and
              nothing is invented
    replayq   general and maths questions written by the 7B
    replaya   plain Qwen 1.5B's own answers to them (replay, to keep general ability)
    finish    contamination check against every evaluation set, train/val split, manifest, check samples

    python -m chirii.s7.build_data reader  --url http://127.0.0.1:8081/v1 --model qwen2.5-7b-instruct-q4_k_m --target 3000
    python -m chirii.s7.build_data answers --url http://127.0.0.1:8081/v1 --model qwen2.5-7b-instruct-q4_k_m --target 1000
    python -m chirii.s7.build_data replayq --url http://127.0.0.1:8081/v1 --model qwen2.5-7b-instruct-q4_k_m --target 1000
    python -m chirii.s7.build_data replaya --url http://127.0.0.1:8080/v1 --model qwen2.5-1.5b-instruct-q8_0
    python -m chirii.s7.build_data finish
"""

import argparse
import collections
import os
import hashlib
import json
import random
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chirii.app.config import REPO_ROOT
from chirii.app.llm.client import LLMReply
from chirii.app.memory.embeddings import HashEmbedder
from chirii.app.memory.extract import Item
from chirii.app.memory.store import MemoryStore
from chirii.s7 import reader
from chirii.s7.sampler import Sample, sample
from chirii.s7 import balance
from chirii.s7.verify import problems
from chirii.s7.writer import Writer

OUT = Path(os.environ.get("CHIRII_S7_OUT", REPO_ROOT / "chirii" / "data" / "s7"))   # a pilot can write elsewhere
SECRET = "s7-data-build-secret-not-used-for-real-data-0000000"
SEED = 20261204
LOCK = threading.Lock()


def log(message: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with LOCK, (OUT / "build.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def append(name: str, row: Dict[str, Any]) -> None:
    with LOCK, (OUT / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def rows(name: str) -> List[Dict[str, Any]]:
    path = OUT / name
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


# ---------------------------------------------------------------- stage 1: reader examples

def to_item(target: Dict[str, Any], text: str, said_on: date) -> Item:
    """The store's item for a code-fixed target (a perfect reader), for the link check."""
    action = {"changed": "moved", "part_paid": "paid"}.get(target.get("action"), target.get("action"))
    return Item(kind=target["kind"], text=text, said_on=said_on.isoformat(), date=target.get("date"),
                end_date=target.get("end_date"), time=target.get("time"), amount=target.get("amount"),
                day_of_month=target.get("day_of_month"), weekdays=list(target.get("weekdays", [])),
                other_times=list(target.get("extra_times", [])), action=action)


def links(earlier: Sample, earlier_text: str, change: Sample, change_text: str, root: Path, key: str) -> bool:
    """Code checks that the change sentence finds the earlier one, as the app links them."""
    targets = {earlier_text: (earlier.item, earlier.said_on), change_text: (change.item, change.said_on)}
    store = MemoryStore(root, key, SECRET, HashEmbedder(), extractor=lambda text, said_on: to_item(targets[text][0], text, said_on))
    try:
        first = store.add(earlier_text, earlier.said_on)
        result = store.add(change_text, change.said_on)
        linked = result.get("linked_to")
        return (linked if isinstance(linked, int) else (linked or {}).get("id")) == first["item"]["id"]
    finally:
        store.delete_all()


def example(text: str, said_on: date, target: Dict[str, Any]) -> List[Dict[str, str]]:
    return reader.messages(text, said_on) + [{"role": "assistant", "content": reader.target(target)}]


def read_back_problems(writer: Writer, s: Sample, text: str) -> List[str]:
    """The 7B's own reading of the sentence (temperature 0) must equal the item code fixed, field by field."""
    # Only where meaning can flip while every value is still right: who pays whom, and Hinglish sentences that are not
    # changes. (Pilot 2, 4 Dec: the 7B misreads most changes itself, so reading them back would drop exactly the hard
    # examples; and checking every sentence cut throughput from ~680 to ~170 attempts an hour.)
    if not hasattr(writer, "read_back"):
        return []                                            # the offline tests' stand-in writer
    direction = s.item["kind"] in ("bill", "receivable", "income")   # pilot 3: a supplier's bill phrased "X owes me"
    if not direction and not (s.lang == "hi" and s.item["kind"] != "update"):
        return []
    got = writer.read_back(text, s.said_on)
    if got is None:
        return ["read-back: not JSON"]
    want, read = json.loads(reader.target(s.item)), json.loads(reader.target(got))
    fields = ("kind", "date", "time", "amount")
    if direction:                                        # what matters is who pays whom: bill/task vs receivable/income
        side = lambda kind: "in" if kind in ("receivable", "income") else "out"
        return [] if side(read["kind"]) == side(want["kind"]) and read["amount"] == want["amount"] else \
            [f"read-back: {read['kind']} {read['amount']} != {want['kind']} {want['amount']}"]
    return [f"read-back {k}: {read[k]!r} != {want[k]!r}" for k in fields if read[k] != want[k]]


def reader_attempt(i: int, writer: Writer, root: Path, only: Optional[List[str]] = None) -> Dict[str, Any]:
    rng = random.Random(SEED * 1000 + i)
    s = sample(rng, only)
    record: Dict[str, Any] = {"i": i, "type": s.type_name, "lang": s.lang, "said_on": s.said_on.isoformat(), "item": s.item}
    try:
        text = writer.sentence(s)
        record["said"] = text
        found = problems(s, text) or read_back_problems(writer, s, text)
        if s.earlier is not None and not found:
            earlier_text = writer.sentence(s.earlier)
            record["earlier"] = {"said": earlier_text, "said_on": s.earlier.said_on.isoformat(), "item": s.earlier.item}
            found = [f"earlier: {p}" for p in problems(s.earlier, earlier_text) or read_back_problems(writer, s.earlier, earlier_text)]
            if not found and not links(s.earlier, earlier_text, s, text, root, f"link{i}"):
                found = ["the change does not link to the earlier sentence"]
    except Exception as e:                                   # noqa: BLE001 - a failed call is recorded, not fatal
        found = [f"error: {type(e).__name__}: {e}"[:200]]
    record["problems"] = found
    record["kept"] = not found
    return record


def stage_reader(args) -> None:
    done = {r["i"] for r in rows("reader_attempts.jsonl")}
    only = args.types.split(",") if args.types else None      # a top-up: count and draw only these types
    kept = sum(1 for r in rows("reader_attempts.jsonl") if r["kept"] and (only is None or r["type"] in only))
    writer = Writer(args.url, args.model)
    root = Path(tempfile.mkdtemp(prefix="s7-link-"))
    log(f"reader: resuming with {kept} kept of {len(done)} attempts; target {args.target}" + (f" for {only}" if only else ""))
    i, started, before = 0, time.time(), len(done)
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            while kept < args.target:
                batch = []
                while len(batch) < args.workers * 2:
                    if i not in done:
                        batch.append(i)
                    i += 1
                for record in pool.map(lambda k: reader_attempt(k, writer, root, only), batch):
                    append("reader_attempts.jsonl", record)
                    kept += bool(record["kept"] and (only is None or record["type"] in only))
                    done.add(record["i"])
                rate = (len(done) - before) / max(1, time.time() - started) * 3600   # this run only (fixed 5 Dec)
                log(f"reader: {kept}/{args.target} kept, {len(done)} attempts ({rate:.0f} attempts/hour this run)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def reader_examples() -> List[Dict[str, Any]]:
    out = []
    for r in rows("template_attempts.jsonl"):           # code-written monthly bills and income (owner, 5 Dec)
        if r["kept"]:
            out.append({"id": f"t{r['type'][:3]}{r['i']}", "stage": "reader", "source": "template", "type": r["type"],
                        "kind": r["item"]["kind"], "lang": r["lang"], "text": r["said"], "said_on": r["said_on"],
                        "item": r["item"], "messages": example(r["said"], date.fromisoformat(r["said_on"]), r["item"])})
    # every 7B Hinglish sentence is replaced by a code-template sentence on the same item (owner, 5 Dec)
    rewrites = {r["i"]: r for r in rows("rework_hinglish.jsonl")} if (OUT / "rework_hinglish.jsonl").exists() else None
    for r in rows("reader_attempts.jsonl"):
        if not r["kept"]:
            continue
        said, extra = r["said"], {}
        if rewrites is not None and r["lang"] == "hi":
            rw = rewrites.get(r["i"])
            if not rw or not rw["kept"]:
                continue
            said, extra = rw["said"], {"source": "template", "hinglish": True, "template": rw["template"]}
        out.append({"id": f"r{r['i']}", "stage": "reader", "type": r["type"], "kind": r["item"]["kind"], "lang": r["lang"],
                    "text": said, "said_on": r["said_on"], "item": r["item"], **extra,
                    "messages": example(said, date.fromisoformat(r["said_on"]), r["item"])})
        if r.get("earlier"):
            e = r["earlier"]
            out.append({"id": f"r{r['i']}e", "stage": "reader", "type": "plain_" + e["item"]["kind"], "kind": e["item"]["kind"],
                        "parent": f"r{r['i']}", "lang": r["lang"], "text": e["said"], "said_on": e["said_on"],
                        "item": e["item"], "messages": example(e["said"], date.fromisoformat(e["said_on"]), e["item"])})
    return out


# ---------------------------------------------------------------- stage 2: Hinglish answers

class Capture:
    """Stands in for Qwen inside the app: records the answer prompt the app builds, and returns nothing useful for the
    router and lead calls (so the app's own rules decide, as with no model)."""

    def __init__(self):
        self.answer_messages: Optional[List[Dict[str, str]]] = None

    def chat(self, messages, max_tokens=256, json_schema=None, purpose="chat"):
        if purpose == "answer" and self.answer_messages is None:
            self.answer_messages = messages
        return LLMReply(text="ok", tokens_in=1, tokens_out=1, duration_ms=1)


ASK = {"date": "on which day / date (kab, kis din, kab tak)", "time": "at what time (kitne baje)", "amount": "how much money (kitna, kitne paise)"}


def task_item(target: Dict[str, Any]) -> Dict[str, Any]:
    """The marker's item format for a code-fixed target."""
    out = {"type": target["kind"]}
    for key in ("date", "end_date", "time", "day_of_month"):
        if target.get(key) is not None:
            out[key] = target[key]
    if target.get("weekdays"):
        out["weekdays"] = target["weekdays"]
    if target.get("amount") is not None:
        out["paid_amount" if target.get("action") == "part_paid" else "amount"] = target["amount"]
    return out


def said_days(r: Dict[str, Any]) -> List[date]:
    return [date.fromisoformat(r["said_on"])] + ([date.fromisoformat(r["earlier"]["said_on"])] if r.get("earlier") else [])


def answer_attempt(i: int, writer: Writer, pool_rows: List[Dict[str, Any]], root: Path,
                   only_fields: Optional[List[str]] = None) -> Dict[str, Any]:
    from chirii.app.assistant import Assistant
    from chirii.eval.scoring import score_task
    rng = random.Random(SEED * 7000 + i)
    record: Dict[str, Any] = {"i": i, "kept": False}
    try:
        # the item asked about, and 3-7 other saved sentences
        # an item whose current value is clear: a plain item, or one moved or with a changed amount (not a part payment,
        # a full payment, a cancellation or a done task, where "how much" or "when" would be ambiguous)
        target = rng.choice([r for r in pool_rows if any(r["item"].get(k) is not None for k in ("date", "time", "amount"))
                             and r["item"].get("action") in (None, "moved", "changed")])
        # today is just after the target was said, and the other sentences were said in the 120 days before it (fixed
        # 5 Dec: today was after the latest of random sentences from 2026-2029, so 1,653 of 3,560 attempts asked about
        # a date long past and the kept answers were 67% "what time")
        today = max(said_days(target)) + timedelta(days=rng.randrange(0, 3))
        near = [r for r in pool_rows if r is not target and all(today - timedelta(days=120) <= d <= today for d in said_days(r))]
        if len(near) < 3:
            return {**record, "problems": ["too few other sentences near that day"]}
        others = rng.sample(near, min(len(near), rng.randrange(3, 8)))
        entries = []
        for r in others + [target]:
            if r.get("earlier"):
                entries.append((r["earlier"]["said"], date.fromisoformat(r["earlier"]["said_on"]), r["earlier"]["item"]))
            entries.append((r["said"], date.fromisoformat(r["said_on"]), r["item"]))
        entries.sort(key=lambda e: e[1])
        asked_item = target["item"] if target["item"]["kind"] != "update" else {**target["earlier"]["item"], **{k: v for k, v in target["item"].items() if v is not None and k not in ("kind", "action")}}
        fields = [k for k in ("date", "time", "amount") if asked_item.get(k) is not None and (not only_fields or k in only_fields)]
        if not fields:
            return {**record, "problems": ["no field of the asked kind"]}
        field = rng.choice(fields)
        record["field"], record["asked_kind"] = field, asked_item["kind"]
        if asked_item.get("date") and date.fromisoformat(asked_item["date"]) < today:
            return {**record, "problems": ["the item is already past"]}
        about = target["earlier"]["said"] if target.get("earlier") else target["said"]
        question = writer.chat([
            {"role": "system", "content": "You write one short question that a person in India types into their personal memory "
                                          "assistant, in Hinglish (Hindi words in Latin letters mixed with English). Reply with the question only."},
            {"role": "user", "content": f"Earlier they told the assistant: \"{about}\""
                                        + (f" and later: \"{target['said']}\"" if target.get("earlier") else "")
                                        + f". Now they ask {ASK[field]} about it. Do not include the answer in the question."}],
            max_tokens=60).strip().strip('"').splitlines()[0]
        record["question"] = question
        targets = {e[0]: e[2] for e in entries}
        store = MemoryStore(root, f"ans{i}", SECRET, HashEmbedder(), extractor=lambda text, said_on: to_item(targets[text], text, said_on))
        try:
            for text, said_on, _ in entries:
                store.confirm(store.add(text, said_on)["item"]["id"])
            capture = Capture()
            Assistant(store, capture).ask(question, today)
        finally:
            store.delete_all()
        if capture.answer_messages is None:
            return {**record, "problems": ["answered by code, not by the model"]}
        answer = writer.chat(capture.answer_messages, max_tokens=160, temperature=0.3)
        record["answer"] = answer
        fact = {field: asked_item[field]}
        task = {"id": f"a{i}", "today": today.isoformat(), "question": question, "allow": [],
                "memory": [{"said": t, "item": task_item(it)} for t, _, it in entries],
                "rules": {"must_include": [fact]}}
        verdict = score_task(task, answer)
        record.update(problems=verdict["failures"], kept=verdict["passed"],
                      messages=capture.answer_messages + [{"role": "assistant", "content": answer}])
    except Exception as e:                                   # noqa: BLE001
        record["problems"] = [f"error: {type(e).__name__}: {e}"[:200]]
    return record


def stage_answers(args) -> None:
    pool_rows = [r for r in rows("reader_attempts.jsonl") if r["kept"]]
    if len(pool_rows) < 200:
        sys.exit("answers: run the reader stage first (need at least 200 kept sentences)")
    done = {r["i"] for r in rows("answer_attempts.jsonl")}
    only = args.fields.split(",") if args.fields else None    # a top-up: ask only these fields, and count only them
    kept = sum(1 for r in rows("answer_attempts.jsonl") if r["kept"] and (only is None or r.get("field") in only))
    writer = Writer(args.url, args.model)
    root = Path(tempfile.mkdtemp(prefix="s7-ans-"))
    log(f"answers: resuming with {kept} kept of {len(done)} attempts; target {args.target}" + (f" for {only}" if only else ""))
    i = 0
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            while kept < args.target:
                batch = []
                while len(batch) < args.workers * 2:
                    if i not in done:
                        batch.append(i)
                    i += 1
                for record in pool.map(lambda k: answer_attempt(k, writer, pool_rows, root, only), batch):
                    append("answer_attempts.jsonl", record)
                    kept += bool(record["kept"] and (only is None or record.get("field") in only))
                    done.add(record["i"])
                log(f"answers: {kept}/{args.target} kept, {len(done)} attempts")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- stages 3-4: replay

TOPICS = ["cooking an Indian dish", "a common health habit", "school science", "Indian history", "geography of India",
          "a phone or laptop problem", "saving money", "train or bus travel in India", "a festival", "grammar or a word's "
          "meaning", "a simple maths word problem with rupees", "a percentage or discount calculation", "unit conversion",
          "a time and distance problem", "writing a short polite message", "gardening", "first aid basics", "a sport",
          "the weather and seasons", "a simple physics fact"]


def stage_replayq(args) -> None:
    done = {r["i"] for r in rows("replay_questions.jsonl")}
    writer = Writer(args.url, args.model, temperature=0.9)
    log(f"replayq: {len(done)} questions so far; target {args.target}")
    def one(i):
        rng = random.Random(SEED * 9000 + i)
        topic = rng.choice(TOPICS)
        try:
            q = writer.chat([{"role": "system", "content": "You write one question a person in India might ask a general "
                                                           "assistant. Reply with the question only."},
                             {"role": "user", "content": f"Topic: {topic}. Make it specific and different from common examples."}],
                            max_tokens=80).strip().strip('"').splitlines()[0]
        except Exception as e:                               # noqa: BLE001
            return {"i": i, "error": str(e)[:200]}
        return {"i": i, "topic": topic, "question": q}
    i = 0
    with ThreadPoolExecutor(args.workers) as pool:
        while len(done) < args.target:
            batch = []
            while len(batch) < args.workers * 2:
                if i not in done:
                    batch.append(i)
                i += 1
            for r in pool.map(one, batch):
                append("replay_questions.jsonl", r)
                done.add(r["i"])
            log(f"replayq: {len(done)}/{args.target}")


def stage_replaya(args) -> None:
    """Plain Qwen 1.5B answers at temperature 0, as it does in the app: half in the app's general-knowledge prompt, half
    as a plain chat."""
    from chirii.app.chat import general_answer
    questions = [r for r in rows("replay_questions.jsonl") if r.get("question")]
    done = {r["i"] for r in rows("replay_answers.jsonl")}
    writer = Writer(args.url, args.model, temperature=0.0)
    log(f"replaya: {len(done)} answered of {len(questions)}")
    def one(r):
        capture = Capture()
        try:
            if r["i"] % 2 == 0:
                capture.chat = lambda messages, **kw: (setattr(capture, "answer_messages", messages),
                                                       LLMReply(text="ok", tokens_in=1, tokens_out=1, duration_ms=1))[1]
                general_answer(capture, r["question"], False)
                messages = capture.answer_messages
            else:
                messages = [{"role": "user", "content": r["question"]}]
            answer = writer.chat(messages, max_tokens=400)
            return {"i": r["i"], "messages": messages + [{"role": "assistant", "content": answer}]}
        except Exception as e:                               # noqa: BLE001
            return {"i": r["i"], "error": str(e)[:200]}
    with ThreadPoolExecutor(args.workers) as pool:
        todo = [r for r in questions if r["i"] not in done]
        for n, out in enumerate(pool.map(one, todo), 1):
            append("replay_answers.jsonl", out)
            if n % 25 == 0:
                log(f"replaya: {len(done) + n}/{len(questions)}")


# ---------------------------------------------------------------- stage 5: contamination, split, samples

def eval_texts() -> List[Dict[str, str]]:
    """Every sentence and question of every evaluation set (read by code only)."""
    import importlib
    texts: List[Dict[str, str]] = []
    modules = []
    for name in ("slice_fresh_sentences", "slice_fresh_sentences_b", "slice_fresh_sentences_c", "s2_fresh_sentences"):
        try:
            modules.append(importlib.import_module(f"chirii.eval.{name}"))
        except Exception:                                    # noqa: BLE001 - a missing module is reported by its count
            log(f"finish: could not read chirii/eval/{name}.py")
    eval_dir = REPO_ROOT / "chirii" / "eval"
    for path in sorted(eval_dir.glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            t = json.loads(line)
            for key in ("question", "said"):
                if isinstance(t.get(key), str):
                    texts.append({"id": f"{path.stem}:{n}:{key}", "prompt": t[key]})
            for k, m in enumerate(t.get("memory", []) + t.get("context", [])):
                if isinstance(m, dict) and isinstance(m.get("said"), str):
                    texts.append({"id": f"{path.stem}:{n}:m{k}", "prompt": m["said"]})
    for module in modules:            # every list of sentences the module holds, whatever its name
        for attr in dir(module):
            value = getattr(module, attr)
            if attr.startswith("_") or not isinstance(value, (list, tuple)):
                continue
            for n, entry in enumerate(value):
                text = entry if isinstance(entry, str) else (entry.get("said") or entry.get("text")) if isinstance(entry, dict)                     else entry[0] if isinstance(entry, tuple) and entry and isinstance(entry[0], str) else None
                if isinstance(text, str) and len(text.split()) >= 3:
                    texts.append({"id": f"{module.__name__}.{attr}:{n}", "prompt": text})
    scale = eval_dir / "scale_set.json"
    if scale.exists():
        data = json.loads(scale.read_text(encoding="utf-8"))
        for n, q in enumerate(data.get("questions", [])):
            texts.append({"id": f"scale:{n}", "prompt": q["question"]})
    return texts


# ---------------------------------------------------------------- rebalancing (owner, 5 Dec)

FIRST_READER_ATTEMPTS = 4184      # the reader stage's attempts before the answers stage first ran (5 Dec build)


def first_run_choice(i: int, pool_rows: List[Dict[str, Any]]) -> Tuple[str, str]:
    """The asked field and item kind of an answer attempt from the first answers run, which did not record them:
    replays that run's seeded choices (its pool was every kept reader row before the top-up)."""
    rng = random.Random(SEED * 7000 + i)
    target = rng.choice([r for r in pool_rows if any(r["item"].get(k) is not None for k in ("date", "time", "amount"))
                         and r["item"].get("action") in (None, "moved", "changed")])
    rng.sample([r for r in pool_rows if r is not target], rng.randrange(3, 8))
    kind, fields = balance.askable(target["item"], target["earlier"]["item"] if target.get("earlier") else None)
    return rng.choice(fields), kind


def rebalance(examples: List[Dict[str, Any]]):
    """Downsample groups above 1.5x their target share; return (kept, cut, tables markdown, gaps)."""
    t = balance.targets()
    rng = random.Random(SEED + 3)
    before = list(examples)
    primary = lambda e: e["type"] if e["stage"] == "reader" and not e.get("parent") else None
    kept, cut1 = balance.downsample(examples, primary, t["type"], balance.READER_SIZE, rng, drop_with=lambda e: e.get("parent"))
    field = lambda e: e.get("field") if e["stage"] == "answers" else None
    kept, cut2 = balance.downsample(kept, field, t["field"], balance.ANSWER_SIZE, rng)
    asked = lambda e: e.get("asked_kind") if e["stage"] == "answers" else None
    kept, cut3 = balance.downsample(kept, asked, t["asked_kind"], balance.ANSWER_SIZE, rng)
    kept, cut_t = balance.cap_templates(kept, rng)
    cut1 += cut_t
    reader_lang = lambda e: e["lang"] if primary(e) else None
    kept, cut4 = balance.downsample(kept, reader_lang, t["lang"], balance.READER_SIZE, rng, drop_with=lambda e: e.get("parent"))
    parts, gaps = [], []
    kind = lambda e: e["kind"] if primary(e) else None
    repeat = lambda e: e["type"] if primary(e) in balance.REPEATS else None
    action = lambda e: e["type"][len("update_"):] if (primary(e) or "").startswith("update_") else None
    rep_share = {k: v for k, v in t["type"].items() if k in balance.REPEATS}
    act_share = {k[len("update_"):]: v for k, v in t["type"].items() if k.startswith("update_")}
    for title, key, share, size, names in (
            ("Reader examples by type", primary, t["type"], balance.READER_SIZE, None),
            ("Reader examples by item kind", kind, t["kind"], balance.READER_SIZE, None),
            ("Reader examples by repeat kind", repeat, rep_share, balance.READER_SIZE, balance.REPEATS),
            ("Reader examples by change action", action, act_share, balance.READER_SIZE, None),
            ("Reader examples by language (hi = Hinglish)", reader_lang, t["lang"], balance.READER_SIZE, None),
            ("Hinglish answers by question type", field, t["field"], balance.ANSWER_SIZE, balance.FIELDS),
            ("Hinglish answers by item kind asked about", asked, t["asked_kind"], balance.ANSWER_SIZE, None)):
        text, g = balance.table(title, before, kept, key, share, size, names)
        parts.append(text)
        gaps += g
    earlier = sum(1 for e in kept if e.get("parent"))
    head = (f"# S7 training data: groups against targets\n\nTargets: shares from 100,000 draws of the committed sampler "
            f"(no model), times the plan's sizes ({balance.READER_SIZE} reader examples, {balance.ANSWER_SIZE} Hinglish "
            f"answers); answers one third each for when / what time / how much. Rebalancing only cut groups above "
            f"{balance.CAP}x their target; a group below {balance.GAP}x is a known gap and nothing more was generated "
            f"for it. Reader tables count the main sentence of each example; the earlier sentences that changes refer to "
            f"({earlier} kept) are extra examples, not in these counts. Replay examples (plain Qwen answers) are not "
            f"rebalanced. Code-template sentences (monthly bills and income, written without the 7B) are in these "
            f"counts, are cut first when a group is over its cap, and are kept to at most {balance.TEMPLATE_SHARE:.0%} "
            f"of the reader's main sentences: {sum(1 for e in kept if e.get('source') == 'template' and not e.get('hinglish'))} kept. "
            f"Every Hinglish reader sentence is also a code template now (the 7B's Hinglish was replaced on the same items, "
            f"chirii/s7/hinglish.py): {sum(1 for e in kept if e.get('hinglish'))} kept; these are not under the "
            f"{balance.TEMPLATE_SHARE:.0%} cap.\n\n")
    gap_text = "**Known gaps**\n\n" + ("\n".join(f"- {g}" for g in gaps) if gaps else "- none") + "\n"
    return kept, cut1 + cut2 + cut3 + cut4, head + "\n".join(parts) + "\n" + gap_text, gaps


def stage_finish(args) -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from phase9.check_contamination import ContaminationChecker
    examples = reader_examples()
    rework: Dict[str, Any] = {}
    if (OUT / "rework_reverify.jsonl").exists():
        # the owner's check of 20 (5 Dec): drop sentences the stricter verifier rejects, and the 7B's Hinglish sentences
        # its own fluency check rejects; a change and its earlier sentence go together
        failing = {r["id"] for r in rows("rework_reverify.jsonl") if r["problems"]}
        rewritten = {e["id"] for e in examples if e.get("hinglish")}
        failing -= rewritten          # the 7B sentence that failed is gone; its template sentence passed the verifier
        fluency = {r["text"]: r["fluent"] for r in rows("rework_fluency.jsonl")} if (OUT / "rework_fluency.jsonl").exists() else {}
        not_fluent = {e["id"] for e in examples if e["lang"] == "hi" and e.get("source") != "template"
                      and not e.get("parent") and fluency.get(e["text"]) is False}
        bad = failing | not_fluent
        bad |= {e["parent"] for e in examples if e.get("parent") and e["id"] in bad}
        rework = {"verifier_dropped": len(failing), "fluency_checked": sum(1 for e in examples if e["lang"] == "hi"
                  and e.get("source") != "template" and not e.get("parent")), "fluency_dropped": len(not_fluent - failing)}
        examples = [e for e in examples if e["id"] not in bad and e.get("parent") not in bad]
        if (OUT / "rework_hinglish.jsonl").exists():
            hw = rows("rework_hinglish.jsonl")
            rework["hinglish_7b_sentences"] = len(hw)
            rework["hinglish_rewritten_from_templates"] = sum(r["kept"] for r in hw)
            rework["hinglish_template_failed_dropped"] = sum(not r["kept"] for r in hw)
    if args.no_answers:
        rework["answers"] = "left out this round"
    elif (OUT / "rework_answers.jsonl").exists():
        done = rows("rework_answers.jsonl")
        bad = bad if rework else set()
        dropped_answers = 0
        for r in done:
            if r.get("kept") and r.get("target") in bad:      # its item's sentence was dropped above
                dropped_answers += 1
            elif r.get("kept"):
                examples.append({"id": f"a{r['i']}", "stage": "answers", "type": "hinglish_answer", "lang": "hi",
                                 "field": r["field"], "asked_kind": r["asked_kind"], "text": r["question"],
                                 "messages": r["messages"]})
        rework["answers_rechecked"] = len(done)
        rework["answers_kept_by_checks"] = sum(1 for r in done if r.get("kept"))
        rework["answers_dropped_with_their_sentence"] = dropped_answers
    else:
        first_pool = [r for r in rows("reader_attempts.jsonl") if r["kept"] and r["i"] < FIRST_READER_ATTEMPTS]
        for r in rows("answer_attempts.jsonl"):
            if r["kept"]:
                field, kind = (r["field"], r["asked_kind"]) if "field" in r else first_run_choice(r["i"], first_pool)
                examples.append({"id": f"a{r['i']}", "stage": "answers", "type": "hinglish_answer", "lang": "hi",
                                 "field": field, "asked_kind": kind, "text": r["question"], "messages": r["messages"]})
    for r in rows("replay_answers.jsonl"):
        if r.get("messages"):
            examples.append({"id": f"p{r['i']}", "stage": "replay", "type": "replay", "lang": "en",
                             "text": r["messages"][-2]["content"], "messages": r["messages"]})
    goal = eval_texts()
    checker = ContaminationChecker(goal)
    clean, flagged = [], []
    for e in examples:
        hits = checker.check_text(e["text"])
        (flagged if hits else clean).append({**e, "contamination": hits} if hits else e)
    clean, cut, tables, gaps = rebalance(clean)
    (OUT / "balanced_dropped.jsonl").write_text("".join(json.dumps({"id": e["id"], "type": e["type"]}) + "\n" for e in cut), encoding="utf-8")
    rng = random.Random(SEED)
    rng.shuffle(clean)
    n_val = max(1, len(clean) // 20)
    val, train = clean[:n_val], clean[n_val:]
    for name, part in (("train.jsonl", train), ("val.jsonl", val), ("contaminated_dropped.jsonl", flagged)):
        (OUT / name).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in part), encoding="utf-8")
    # stratified checks (owner, 5 Dec): the builder's 100 has at least 2 from every group, the owner's 20 has 2 from
    # every family; the two samples share no example
    earlier_samples = {json.loads(line)["id"] for name in ("check_builder_100_round1.jsonl", "check_owner_20_round1.jsonl",
                                                            "check_builder_100_round2.jsonl", "check_owner_20_round2.jsonl",
                                                            "check_builder_final_50_draw1.jsonl", "check_builder_final_50_draw2.jsonl")
                       if (OUT / name).exists() for line in (OUT / name).read_text(encoding="utf-8").splitlines() if line}
    pool = [e for e in clean if e["stage"] in ("reader", "answers") and e["id"] not in earlier_samples]
    if args.final_check:
        # the builder's final check before training (owner, 5 Dec): stratified by family, at least 6 from each, none
        # from an earlier sample; the owner's 20 is not drawn again
        final = balance.stratified(pool, balance.family, args.final_check, random.Random(SEED + 5), floor=6)
        parts = ((f"check_builder_final_{args.final_check}.jsonl", final),)
    elif args.keep_builder_check:
        # the builder's 100 was already checked on this data (with answers); the reader part of the data is the same,
        # so it stands, and only the owner's 20 is drawn again, from what will be trained
        builder = rows("check_builder_100.jsonl")
        taken = {e["id"] for e in builder}
        owner = balance.stratified([e for e in pool if e["id"] not in taken], balance.family, 20, random.Random(SEED + 2), floor=2)
        parts = (("check_owner_20.jsonl", owner),)
    else:
        builder = balance.stratified(pool, balance.stratum, 100, random.Random(SEED + 1), floor=2)
        taken = {e["id"] for e in builder}
        owner = balance.stratified([e for e in pool if e["id"] not in taken], balance.family, 20, random.Random(SEED + 2), floor=2)
        parts = (("check_builder_100.jsonl", builder), ("check_owner_20.jsonl", owner))
    for name, part in parts:
        (OUT / name).write_text("".join(json.dumps({**e, "group": balance.stratum(e), "family": balance.family(e)},
                                                   ensure_ascii=False) + "\n" for e in part), encoding="utf-8")
    (OUT / "DATA_TABLES.md").write_text(tables, encoding="utf-8")
    count = lambda part, key: dict(sorted(__import__("collections").Counter(e[key] for e in part).items()))
    manifest = {
        "built": datetime.now().isoformat(timespec="seconds"), "seed": SEED,
        "eval_texts_checked": len(goal), "contaminated_dropped": len(flagged),
        "train": len(train), "val": len(val), "by_stage": count(clean, "stage"), "by_type": count(clean, "type"),
        "by_lang": count(clean, "lang"), "by_source": count([{**e, "source": e.get("source", "model")} for e in clean], "source"),
        "template_by_type": count([e for e in clean if e.get("source") == "template"], "type"),
        "balanced_dropped": len(cut), "known_gaps": gaps, "rework": rework,
        "reader_attempts": len(rows("reader_attempts.jsonl")), "answer_attempts": len(rows("answer_attempts.jsonl")),
        "sha256": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in ("train.jsonl", "val.jsonl")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"finish: {json.dumps(manifest)}")


def stage_templates(args) -> None:
    """Monthly bills and income from code templates, no model (chirii/s7/templates.py). Rewrites its file each run."""
    from chirii.s7 import templates
    records = templates.make("monthly", args.monthly, SEED + 11) + templates.make("income", args.income, SEED + 12)
    (OUT / "template_attempts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    kept = collections.Counter(r["type"] for r in records if r["kept"])
    log(f"templates: kept {dict(kept)} of {len(records)} attempts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reader", "answers", "replayq", "replaya", "templates", "finish"])
    parser.add_argument("--monthly", type=int, default=200, help="templates stage: monthly bills to keep")
    parser.add_argument("--income", type=int, default=150, help="templates stage: income items to keep")
    parser.add_argument("--url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--model", default="qwen2.5-7b-instruct-q4_k_m")
    parser.add_argument("--target", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--types", default="", help="reader stage only: comma-separated type names to top up")
    parser.add_argument("--keep-builder-check", action="store_true", help="finish stage: keep the checked builder's 100")
    parser.add_argument("--no-answers", action="store_true", help="finish stage: leave the Hinglish answers out")
    parser.add_argument("--final-check", type=int, default=0, help="finish stage: draw only the builder's final check of N")
    parser.add_argument("--fields", default="", help="answers stage only: ask only these fields (date,time,amount)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"reader": stage_reader, "answers": stage_answers, "replayq": stage_replayq, "replaya": stage_replaya,
     "templates": stage_templates, "finish": stage_finish}[args.stage](args)


if __name__ == "__main__":
    main()
