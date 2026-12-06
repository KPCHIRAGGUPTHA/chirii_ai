"""
S7 runs (chirii/CRITERIA.md, "S7: bars and how X1 is scored"): X1, Q1 and the S1 no-harm check, each run ONCE per model.

    python -m chirii.eval.run_s7 x1 plain      # plain Qwen as the S7 reader (the baseline, same pipeline)
    python -m chirii.eval.run_s7 x1 s7_q8      # the fine-tune, Q8_0
    python -m chirii.eval.run_s7 x1 s7_f16     # the fine-tune, f16 (bar 6: Q8_0 within 1 task of it)
    python -m chirii.eval.run_s7 x1 rules      # today's rules-first system, for reference only
    python -m chirii.eval.run_s7 q1 <model>    # the 20 Hinglish questions through the whole app
    python -m chirii.eval.run_s7 s1 <model>    # the 50 S1 tasks on the S6c system (rules first), no-harm check
    python -m chirii.eval.run_s7 own <model>   # the builder's own made-up sentences (a development check, not a score)

The model is whatever llama-server on CHIRII_LLM_BASE_URL serves; the run stops unless that file is the one named
(file name and SHA-256 as recorded in chirii/data/SOURCES.md). Temperature 0. The run also stops if the system code
(chirii/app, chirii/s7, chirii/eval/run_s7.py, chirii/eval/scoring.py) has uncommitted changes, and records the commit.

Pipeline: for x1, q1 and own, sentences are read by the S7 reader (`qwen_first`: the model reads every sentence, code
checks every value, the rules' reading with a check card when a check fails); `rules` uses today's reader
(`rules_first`). s1 uses `rules_first` for both models, as the S6c system does.

X1 scoring (CRITERIA): R, K, M: every field of `gold` matches the stored item, and every field missing from `gold` is
empty. C: the change is linked to the earlier sentence `gold.changes`, its action is `gold.action`, every value in
`gold.result` is what the earlier item ends with, and every value not in `gold.result` is unchanged from before the
change (the group C exception). "Flagged": the card asked the person to check (the item needs review, or the change was
not linked to anything).

Writes chirii/results/s7/<set>_<model>/replies.jsonl and summary.json. Run once: stops if replies.jsonl exists.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from datetime import date
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional

from chirii.app.assistant import Assistant
from chirii.app.config import REPO_ROOT, Settings
from chirii.app.llm.client import LLMClient
from chirii.app.memory.embeddings import FastEmbedder
from chirii.app.memory.s7_reader import make_extractor
from chirii.app.memory.store import MemoryStore
from chirii.eval.given import given_memories
from chirii.eval.scoring import score_task

EVAL = REPO_ROOT / "chirii" / "eval"
OUT = REPO_ROOT / "chirii" / "results" / "s7"
SECRET = "s7-eval-run-secret-not-used-for-real-data-000000000"
MODELS = {   # chirii/data/SOURCES.md
    "plain": ("qwen2.5-1.5b-instruct-q8_0.gguf", "d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"),
    "rules": ("qwen2.5-1.5b-instruct-q8_0.gguf", "d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"),
    "s7_q8": ("chirii-s7-q8_0.gguf", "e55d4487fcda55e5f3225e8735e4184d1007ede5b0d095c482a7e98bfac8b305"),
    "s7_f16": ("chirii-s7-f16.gguf", "3ce6751f4d1ca68bec87c6542a8b918502ad7a6565aa04414c8bbed2a969776e"),
}
SETS = {"x1": "s7_x1.jsonl", "q1": "s7_q1.jsonl", "own": "s7_own_sentences.jsonl", "s1": None}
SYSTEM = ["chirii/app", "chirii/s7", "chirii/eval/run_s7.py", "chirii/eval/scoring.py"]
ITEM_FIELDS = ("type", "date", "end_date", "times", "amount", "day_of_month", "weekdays", "every_day")
# the fields a change result may give (S7_EVAL_SPEC.md); a range's end moving with its start is not scored
RESULT_FIELDS = ("date", "times", "amount", "day_of_month", "weekdays", "paid_amount", "status")


# ---------------------------------------------------------------- checks before a run

def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preflight(settings: Settings, label: str, which: str) -> Dict[str, Any]:
    dirty = git("status", "--porcelain", "--", *SYSTEM)
    if dirty and which != "own":          # the own-sentence check is a development check, run while building
        sys.exit(f"STOP: uncommitted system changes:\n{dirty}")
    name, want = MODELS[label]
    with urllib.request.urlopen(settings.llm_base_url.rsplit("/v1", 1)[0] + "/props", timeout=10) as r:
        path = Path(json.load(r)["model_path"])
    if path.name != name:
        sys.exit(f"STOP: llama-server serves {path.name}, not {name} ({label})")
    path = path if path.is_absolute() else REPO_ROOT / path
    if sha256(path) != want:
        sys.exit(f"STOP: {path.name} does not match the SHA-256 in chirii/data/SOURCES.md")
    return {"model": label, "model_file": name, "model_sha256": want, "head": git("rev-parse", "HEAD"), "temperature": 0}


# ---------------------------------------------------------------- X1 scoring on the stored items

def empty(value: Any) -> bool:
    return value in (None, [], False, "", 0)


def same(key: str, a: Any, b: Any) -> bool:
    if key in ("times", "weekdays"):
        return set(a or []) == set(b or [])
    if key == "every_day":
        return bool(a) == bool(b)
    if key == "paid_amount":
        return (a or 0) == (b or 0)
    return a == b


def as_gold(item: Dict[str, Any]) -> Dict[str, Any]:
    """A stored item in X1 gold's shape."""
    return {"type": item["kind"], "date": item["date"], "end_date": item["end_date"],
            "times": sorted(t for t in [item["time"], *(item.get("other_times") or [])] if t), "amount": item["amount"],
            "day_of_month": item["day_of_month"], "weekdays": item["weekdays"] or [], "every_day": bool(item.get("every_day")),
            "paid_amount": item.get("paid_amount") or 0, "status": item["status"]}


def action_of(update: Dict[str, Any], changes: List[Dict[str, Any]]) -> Optional[str]:
    """The change's action. The S7 reader gives it; the rules reader (reference run) says paid, moved, cancelled or
    done, so its part payments and new amounts are named by what they changed."""
    action = update.get("action")
    fields = {c["field"] for c in changes}
    if action == "paid" and "paid_amount" in fields:
        return "part_paid"
    if action == "moved" and fields == {"amount"}:
        return "changed"
    return action


def score_item(gold: Dict[str, Any], item: Dict[str, Any]) -> List[str]:
    got = as_gold(item)
    return [k for k in ITEM_FIELDS if not (same(k, gold.get(k), got[k]) if k in gold else empty(got[k]))]


def score_change(gold: Dict[str, Any], result: Dict[str, Any], context_ids: List[int], before: Dict[str, Any],
                 after: Optional[Dict[str, Any]]) -> List[str]:
    wrong = []
    if result["item"]["kind"] != "update":
        return ["not read as a change"]
    if result.get("linked_to") != context_ids[gold["changes"]]:
        wrong.append("linked to another item" if result.get("linked_to") else "not linked")
    if action_of(result["item"], result.get("changes") or []) != gold["action"]:
        wrong.append(f"action {result['item'].get('action')}")
    if after is not None and result.get("linked_to") == context_ids[gold["changes"]]:
        old, new, want = as_gold(before), as_gold(after), gold["result"]
        for key in RESULT_FIELDS:
            if key in want:
                if not same(key, want[key], new[key]):
                    wrong.append(key)
            elif not same(key, old[key], new[key]):
                wrong.append(f"{key} changed")
    return wrong


def run_x1(tasks: List[Dict[str, Any]], store_for, reader) -> List[Dict[str, Any]]:
    rows = []
    for t in tasks:
        store = store_for(t["id"])
        context_ids, reads = [], []
        for entry in t.get("context") or []:
            r = store.add(entry["said"], date.fromisoformat(entry["said_on"]))
            reads.append(getattr(reader, "last", None))
            store.confirm(r["item"]["id"])
            context_ids.append(r["item"]["id"])
        gold = t["gold"]
        before = store.get(context_ids[gold["changes"]]) if gold["type"] == "update" else None
        result = store.add(t["said"], date.fromisoformat(t["said_on"]))
        raw = getattr(reader, "last", None)
        if gold["type"] == "update":
            after = store.get(result["linked_to"]) if result.get("linked_to") else None
            wrong = score_change(gold, result, context_ids, before, after)
            flagged = bool(result["item"]["needs_review"]) or not result.get("linked_to")
        else:
            after = None
            wrong = score_item(gold, result["item"])
            flagged = bool(result["item"]["needs_review"])
        right = not wrong
        rows.append({"id": t["id"], "group": t.get("group"), "hinglish": t.get("hinglish"), "right": right, "wrong_fields": wrong,
                     "flagged": flagged, "wrong_not_flagged": (not right) and not flagged,
                     "stored": result["item"], "linked_to": result.get("linked_to"), "changes": result.get("changes"),
                     "earlier_after": after, "reader": raw, "context_reader": reads, "understood": result.get("understood")})
        print(t["id"], "right" if right else f"WRONG {wrong}", "flagged" if flagged else "", flush=True)
        store.delete_all()
    return rows


def x1_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups = {}
    for g in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == g]
        groups[g] = {"right": sum(r["right"] for r in mine), "of": len(mine),
                     "wrong_not_flagged": sum(r["wrong_not_flagged"] for r in mine),
                     "hinglish_right": sum(r["right"] for r in mine if r["hinglish"]), "hinglish_of": sum(bool(r["hinglish"]) for r in mine)}
    rck = [r for r in rows if r["group"] in ("R", "C", "K")]
    return {"by_group": groups, "right": sum(r["right"] for r in rows), "of": len(rows),
            "wrong_not_flagged_RCK": sum(r["wrong_not_flagged"] for r in rck),
            "wrong_not_flagged_M": sum(r["wrong_not_flagged"] for r in rows if r["group"] == "M"),
            "model_readings_rejected": sum(bool(r["reader"] and r["reader"].get("problems")) for r in rows)}


# ---------------------------------------------------------------- Q1 and S1 through the whole app

def run_q1(tasks: List[Dict[str, Any]], store_for, model) -> List[Dict[str, Any]]:
    rows = []
    for t in tasks:
        store = store_for(t["id"])
        understood = []
        for entry in t["memory"]:
            r = store.add(entry["said"], date.fromisoformat(entry["said_on"]))
            store.confirm(r["item"]["id"])
            understood.append({"said_on": entry["said_on"], "stored": r["item"], "linked_to": r.get("linked_to"),
                               "changes": r.get("changes")})
        a = Assistant(store, model).ask(t["question"], date.fromisoformat(t["today"]))
        v = score_task(t, a.text)
        rows.append({**given_memories(store, a), "id": t["id"], "type": t["type"], "question": t["question"], "reply": a.text,
                     "full_text": a.full_text, "route": a.route, "guard": a.guard, "passed": v["passed"],
                     "failures": v["failures"], "invented": v["invented"], "understood": understood})
        print(t["id"], "PASS" if v["passed"] else f"fail {v['failures']}", flush=True)
        store.delete_all()
    return rows


def run_s1(model, embedder, root) -> List[Dict[str, Any]]:
    from chirii.eval import run_s3
    run_s3.SECRET = SECRET
    tasks = run_s3.load_tasks()
    base = run_s3.base_texts([t for t in tasks if t["scored"]])
    rows = []
    for task in tasks:
        row = run_s3.with_memory("e1", model, embedder, task, base, root)    # e1 = the Assistant's defaults (S6c)
        v = score_task(task, row["reply"])
        rows.append({"id": task["id"], "type": task["type"], "scored": task["scored"], **row, "passed": v["passed"],
                     "failures": v["failures"], "invented": v["invented"]})
        print(task["id"], "PASS" if v["passed"] else "fail", flush=True)
    return rows


def mcnemar(a: List[bool], b: List[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired pass/fail (a: plain Qwen, b: the fine-tune)."""
    lost = sum(x and not y for x, y in zip(a, b))
    gained = sum(y and not x for x, y in zip(a, b))
    n = lost + gained
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(lost, gained) + 1)) / 2 ** n)
    return {"lost": lost, "gained": gained, "net_loss": lost - gained, "p": round(p, 4)}


# ---------------------------------------------------------------- main

def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in SETS or sys.argv[2] not in MODELS:
        sys.exit(__doc__)
    which, label = sys.argv[1], sys.argv[2]
    out = OUT / f"{which}_{label}"
    if (out / "replies.jsonl").exists() and which != "own":
        sys.exit(f"STOP: {out / 'replies.jsonl'} exists. Each S7 run is done once only.")
    settings = Settings(secret_key=SECRET)
    setup = preflight(settings, label, which)
    mode = "rules_first" if label == "rules" or which == "s1" else "qwen_first"
    setup.update({"set": which, "reader_mode": mode})
    print(json.dumps(setup, indent=2), flush=True)
    model = LLMClient(settings.llm_base_url, settings.llm_model, timeout=600)
    embedder = FastEmbedder(settings.embed_model, settings.embed_cache_dir)
    root = Path(tempfile.mkdtemp(prefix=f"chirii-s7-{which}-"))
    readers = {}

    def store_for(task_id: str) -> MemoryStore:
        reader = readers["current"] = make_extractor(mode, model)
        return MemoryStore(root, f"{task_id}@s7-{label}", SECRET, embedder, extractor=reader)

    try:
        if which == "s1":
            rows = run_s1(model, embedder, root)
            summary = {"passed": sum(r["passed"] for r in rows if r["scored"]), "of": sum(r["scored"] for r in rows),
                       "invented": sum(r["invented"] for r in rows if r["scored"])}
        else:
            tasks = [json.loads(line) for line in (EVAL / SETS[which]).read_text(encoding="utf-8").splitlines() if line.strip()]
            if which == "q1":
                rows = run_q1(tasks, store_for, model)
                summary = {"passed": sum(r["passed"] for r in rows), "of": len(rows),
                           "invented": sum(bool(r["invented"]) for r in rows),
                           "by_type": dict(Counter(r["type"] for r in rows if r["passed"]))}
            else:
                class Last:          # the reader of the current task, for its raw reading
                    @property
                    def last(self):
                        return getattr(readers.get("current"), "last", None)
                rows = run_x1(tasks, store_for, Last())
                summary = x1_summary(rows)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"setup": setup, **summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
