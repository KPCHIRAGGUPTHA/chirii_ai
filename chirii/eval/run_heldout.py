"""
The held-out run (S6): the 30 tasks in chirii/eval/heldout_tasks.jsonl, run ONCE on the system frozen at the tag
`s6-final`, as chirii/CRITERIA.md says ("Held-out set: authorship, freeze and scoring" and "S7 reconsideration rule").

- The system code (chirii/app, chirii/web) must be identical to `s6-final`; the run stops otherwise.
- The same model file (Qwen2.5-1.5B-Instruct Q8_0, SHA-256 as recorded in chirii/data/SOURCES.md) through
  llama-server, temperature 0; the same embedding model (all-MiniLM-L6-v2).
- Each task: a fresh store; each sentence added on its own `said_on` day, in the order said, and confirmed (as if the
  person tapped Yes on each card, as in the development runs); then the one question, on its own, with no
  conversation history.
- What is scored is what the person sees first (`Answer.text`; for a list over 12 lines that is the summary), with
  `score_task` as used for runs (c)-(e5).
- Run once: if chirii/results/heldout/replies.jsonl exists, it stops and changes nothing.

    python -m chirii.eval.run_heldout          # held-out 1, on s6-final (already run)
    python -m chirii.eval.run_heldout f1       # the fresh set F1, on s6b-final (S6b)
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
from pathlib import Path

from chirii.app.assistant import Assistant
from chirii.app.config import REPO_ROOT, Settings
from chirii.app.llm.client import LLMClient
from chirii.app.memory.embeddings import FastEmbedder
from chirii.app.memory.hybrid import HybridExtractor
from chirii.app.memory.store import MemoryStore
from chirii.eval.given import given_memories
from chirii.eval.scoring import score_task

TASKS = REPO_ROOT / "chirii" / "eval" / "heldout_tasks.jsonl"
OUT = REPO_ROOT / "chirii" / "results" / "heldout"
SECRET = "heldout-eval-run-secret-not-used-for-real-data-000"
MODEL_FILE = REPO_ROOT / "models" / "qwen" / "qwen2.5-1.5b-instruct-q8_0.gguf"
MODEL_SHA256 = "d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"   # chirii/data/SOURCES.md
TAG = "s6-final"
# S6b: the fresh set F1 is run the same way, once, on the system tagged s6b-final (chirii/PLAN.md)
SETS = {"heldout": ("heldout_tasks.jsonl", "heldout", "s6-final"), "f1": ("f1_tasks.jsonl", "f1", "s6b-final")}


def choose(name: str) -> None:
    global TASKS, OUT, TAG
    tasks, out, TAG = SETS[name]
    TASKS, OUT = REPO_ROOT / "chirii" / "eval" / tasks, REPO_ROOT / "chirii" / "results" / out


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def preflight(settings: Settings) -> dict:
    """Stops the run unless the system is the frozen one and the model is the recorded file."""
    changed = git("diff", "--name-only", TAG, "--", "chirii/app", "chirii/web")
    if changed:
        sys.exit(f"STOP: the system differs from {TAG}:\n{changed}")
    sha = hashlib.sha256()
    with MODEL_FILE.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != MODEL_SHA256:
        sys.exit(f"STOP: {MODEL_FILE.name} does not match the SHA-256 recorded in chirii/data/SOURCES.md")
    with urllib.request.urlopen(settings.llm_base_url + "/models", timeout=10) as r:
        served = [m["id"] for m in json.load(r)["data"]]
    if settings.llm_model not in served:
        sys.exit(f"STOP: llama-server serves {served}, not {settings.llm_model}")
    return {"tag": TAG, "tag_commit": git("rev-list", "-n", "1", TAG), "head": git("rev-parse", "HEAD"),
            "system_diff_from_tag": "none", "model_file": MODEL_FILE.name, "model_sha256": MODEL_SHA256,
            "served_model": settings.llm_model, "temperature": 0, "embed_model": settings.embed_model}


def main() -> None:
    if len(sys.argv) > 1:
        choose(sys.argv[1])                                         # "f1"; no argument keeps the held-out set
    if (OUT / "replies.jsonl").exists():
        sys.exit(f"STOP: {OUT / 'replies.jsonl'} exists. This set is run once only.")
    settings = Settings(secret_key=SECRET)
    setup = preflight(settings)
    print(json.dumps(setup, indent=2), flush=True)
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    model = LLMClient(settings.llm_base_url, settings.llm_model, timeout=300)
    embedder = FastEmbedder(settings.embed_model, settings.embed_cache_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="chirii-heldout-"))
    rows = []
    try:
        for t in tasks:
            store = MemoryStore(root, f"{t['id']}@heldout", SECRET, embedder, extractor=HybridExtractor(model))
            understood = []
            for entry in t["memory"]:                               # already in the order said (format check)
                result = store.add(entry["said"], date.fromisoformat(entry["said_on"]))
                store.confirm(result["item"]["id"])
                understood.append({"said": entry["said"], "said_on": entry["said_on"], "stored": result["item"],
                                   "linked_to": result.get("linked_to"), "changes": result.get("changes"),
                                   "understood": result.get("understood")})
            a = Assistant(store, model).ask(t["question"], date.fromisoformat(t["today"]))
            v = score_task(t, a.text)                               # what the person sees first
            rows.append({**given_memories(store, a), "id": t["id"], "persona": t["persona"], "type": t["type"], "today": t["today"],
                         "question": t["question"], "reply": a.text, "full_text": a.full_text, "route": a.route,
                         "label": a.label, "guard": a.guard, "guard_problems": a.problems, "first_answer": a.first_answer,
                         "duration_ms": a.duration_ms, "passed": v["passed"], "failures": v["failures"],
                         "understood": understood})
            print(t["id"], t["type"], "PASS" if v["passed"] else "fail", a.route, a.guard, flush=True)
            store.delete_all()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    (OUT / "replies.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
                                      encoding="utf-8")
    guard = Counter(r["guard"] for r in rows)
    summary = {
        "setup": setup,
        "bar_A": {"passed": sum(r["passed"] for r in rows), "of": len(rows), "bar": 24},
        "bar_B": {"passed": sum(r["passed"] for r in rows if r["type"] == "unknown"),
                  "of": sum(r["type"] == "unknown" for r in rows), "bar": 4},
        "bar_C_prime": {"fallbacks": guard["fallback"], "of": len(rows), "bar_at_most": 3},
        "invented": sum(any(f.startswith("invented") for f in r["failures"]) for r in rows),
        "guard": dict(guard),
        "by_type": {k: {"passed": sum(r["passed"] for r in rows if r["type"] == k), "of": sum(r["type"] == k for r in rows)}
                    for k in dict.fromkeys(r["type"] for r in rows)},
        "median_ms": sorted(r["duration_ms"] for r in rows)[len(rows) // 2],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
