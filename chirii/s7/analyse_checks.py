"""
S7b (b), builder's measurement (chirii/PLAN.md, S7b): what the S7 reader's checks do to readings that are known.

1. Every reader example in the S7 training data (train.jsonl and val.jsonl, the builder's own data): how many gold
   readings a new S7b check rejects. A new check must reject none.
2. The six readings X1 found wrong and not flagged for the first fine-tune (chirii/results/s7/x1_s7_q8): which check
   now catches each. X1 has been run and is never scored again; this is the analysis the owner asked for, not a score.

    python -m chirii.s7.analyse_checks
"""

import collections
import json
from datetime import date

from chirii.app.config import REPO_ROOT
from chirii.app.memory.extract import extract
from chirii.app.memory.s7_reader import check

NEW = ("date: not the month", "kind: income, nobody", "kind: a repeat read as", "with no payment word",
       "with no word for")


def main() -> None:
    data = REPO_ROOT / "chirii" / "data" / "s7"
    rows = [json.loads(line) for name in ("train.jsonl", "val.jsonl")
            for line in (data / name).read_text(encoding="utf-8").splitlines() if line.strip()]
    readers = [r for r in rows if r["stage"] == "reader"]
    rejected = collections.Counter()
    for r in readers:
        reply, said_on = json.loads(r["messages"][-1]["content"]), date.fromisoformat(r["said_on"])
        for problem in check(reply, r["text"], said_on, extract(r["text"], said_on)):
            if any(n in problem for n in NEW):
                rejected[problem] += 1
    print(f"Training reader examples: {len(readers)}; gold readings rejected by an S7b check: {sum(rejected.values())}")
    for problem, n in rejected.most_common():
        print(f"  {n:4d}  {problem}")
    gold = {t["id"]: t for t in (json.loads(line) for line in
                                 (REPO_ROOT / "chirii" / "eval" / "s7_x1.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    replies = REPO_ROOT / "chirii" / "results" / "s7" / "x1_s7_q8" / "replies.jsonl"
    print("X1, the fine-tune's wrong and not flagged readings (R, C, K), now:")
    for r in (json.loads(line) for line in replies.read_text(encoding="utf-8").splitlines() if line.strip()):
        if r["wrong_not_flagged"] and r["group"] in ("R", "C", "K"):
            t = gold[r["id"]]
            said_on = date.fromisoformat(t["said_on"])
            found = check(r["reader"]["reply"], t["said"], said_on, extract(t["said"], said_on))
            print(f"  {r['id']}: {'; '.join(found) or 'NOT CAUGHT'}")


if __name__ == "__main__":
    main()
