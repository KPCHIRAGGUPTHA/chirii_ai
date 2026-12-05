"""
S7 data: target shares, rebalancing by downsampling, tables, and stratified check samples (owner, 5 Dec).

Targets come from the sampler's own design (chirii/s7/sampler.py, committed before any generation): 100,000 draws
from it, with no model, give the share of each type, item kind, change action and language that the plan's sizes
(about 3,000 reader examples and 1,000 Hinglish answers) were meant to have. Answers target one third each for
"when", "what time" and "how much" (the three question types Q1 covers).

Rebalancing only removes examples: a group above 1.5x its target share is cut down to 1.5x at random (seeded). A group
below half its target share is reported as a known gap; nothing more is generated for it.
"""

import collections
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from chirii.s7.sampler import sample

READER_SIZE, ANSWER_SIZE = 3000, 1000
CAP, GAP = 1.5, 0.5
TEMPLATE_SHARE = 0.10      # monthly-bill and income template sentences stay at most this share (owner, 5 Dec); the
                           # Hinglish rewrites (same items as the 7B wrote, chirii/s7/hinglish.py) are not counted here
FIELDS = {"date": "when", "time": "what time", "amount": "how much"}
REPEATS = {"repeat_daily": "daily", "repeat_weekdays": "weekdays", "repeat_weekday_range": "weekday range",
           "repeat_monthly": "monthly", "income": "monthly income", "range": "date range"}
FAMILIES = {   # coarse groups for the owner's 20
    "repeat": ("repeat_daily", "repeat_weekdays", "repeat_weekday_range", "repeat_monthly", "range"),
    "change": tuple(f"update_{a}" for a in ("moved_date", "moved_time", "instead", "changed_amount", "paid", "part_paid",
                                           "cancelled", "done")),
    "money": ("owe_by_me", "keep_ready", "receivable", "income", "plain_bill"),
    "event": ("appointment", "someone_comes", "deadline", "plain_appointment"),
    "dated or note": ("dated_exam", "dated_important_date", "dated_shift", "dated_travel", "note"),
}


def askable(item: Dict[str, Any], earlier: Optional[Dict[str, Any]]) -> Optional[Tuple[str, List[str]]]:
    """The item an answer question can be about (as in build_data.answer_attempt) and its fields; None if none."""
    if item.get("action") not in (None, "moved", "changed"):
        return None
    if not any(item.get(k) is not None for k in ("date", "time", "amount")):
        return None
    asked = item if item["kind"] != "update" else {**earlier, **{k: v for k, v in item.items() if v is not None and k not in ("kind", "action")}}
    return asked["kind"], [k for k in ("date", "time", "amount") if asked.get(k) is not None]


def targets(draws: int = 100_000) -> Dict[str, Dict[str, float]]:
    types, kinds, langs, asked = (collections.Counter() for _ in range(4))
    for k in range(draws):
        s = sample(random.Random(k))
        types[s.type_name] += 1
        kinds[s.item["kind"]] += 1
        langs[s.lang] += 1
        a = askable(s.item, s.earlier.item if s.earlier else None)
        if a:
            asked[a[0]] += 1
    share = lambda c: {k: v / sum(c.values()) for k, v in c.items()}
    return {"type": share(types), "kind": share(kinds), "lang": share(langs), "asked_kind": share(asked),
            "field": {f: 1 / 3 for f in FIELDS}}


def downsample(examples: List[Dict[str, Any]], key: Callable[[Dict[str, Any]], Optional[str]], share: Dict[str, float],
               size: int, rng: random.Random, drop_with: Callable[[Dict[str, Any]], Optional[str]] = lambda e: None
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Cut every group above CAP x its target count (share x size) down to that cap. Returns (kept, dropped); an example
    whose drop_with(e) names a dropped example's id goes with it (the earlier sentence of a dropped change)."""
    groups = collections.defaultdict(list)
    for e in examples:
        g = key(e)
        if g is not None:
            groups[g].append(e)
    dropped_ids = set()
    for g, members in sorted(groups.items()):
        cap = round(CAP * share.get(g, 0) * size)
        if len(members) > cap:
            # template sentences go first, so the data stays mostly 7B-written
            ordered = sorted(members, key=lambda e: e["id"])
            rng.shuffle(ordered)
            ordered.sort(key=lambda e: e.get("source") != "template" or bool(e.get("hinglish")))
            for e in ordered[:len(members) - cap]:
                dropped_ids.add(e["id"])
    kept = [e for e in examples if e["id"] not in dropped_ids and drop_with(e) not in dropped_ids]
    dropped = [e for e in examples if e["id"] in dropped_ids or drop_with(e) in dropped_ids]
    return kept, dropped


def table(title: str, before: List[Dict[str, Any]], after: List[Dict[str, Any]], key: Callable, share: Dict[str, float],
          size: int, names: Optional[Dict[str, str]] = None) -> Tuple[str, List[str]]:
    """A markdown table: target share and count, kept before and after rebalancing, after / target; and the gaps."""
    b = collections.Counter(g for g in map(key, before) if g is not None)
    a = collections.Counter(g for g in map(key, after) if g is not None)
    total = sum(a.values())
    lines = [f"**{title}**", "", "| Group | Target share | Target | Kept | After rebalancing | Share after | After / target | Note |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    gaps = []
    for g in sorted(set(share) | set(b), key=lambda g: -share.get(g, 0)):
        want = share.get(g, 0) * size
        ratio = a[g] / want if want else float("nan")
        note = []
        if b[g] > a[g]:
            note.append(f"cut by {b[g] - a[g]}")
        if want and ratio < GAP:
            note.append("**gap** (below half)")
            gaps.append(f"{title}: {(names or {}).get(g, g)} {a[g]} of {want:.0f}")
        lines.append(f"| {(names or {}).get(g, g)} | {share.get(g, 0):.1%} | {want:.0f} | {b[g]} | {a[g]} | "
                     f"{a[g] / total if total else 0:.1%} | {ratio:.2f} | {', '.join(note)} |")
    return "\n".join(lines) + "\n", gaps


def stratified(pool: List[Dict[str, Any]], key: Callable, n: int, rng: random.Random, floor: int) -> List[Dict[str, Any]]:
    """n examples with at least `floor` from every group (fewer if a group is smaller), the rest in proportion."""
    groups = collections.defaultdict(list)
    for e in sorted(pool, key=lambda e: e["id"]):
        groups[key(e)].append(e)
    for members in groups.values():
        rng.shuffle(members)
    take = {g: min(floor, len(m)) for g, m in groups.items()}
    left = n - sum(take.values())
    total = sum(len(m) for m in groups.values())
    while left > 0:
        # the group furthest below its proportional share gets the next pick
        g = max((g for g in groups if take[g] < len(groups[g])),
                key=lambda g: len(groups[g]) / total * n - take[g], default=None)
        if g is None:
            break
        take[g] += 1
        left -= 1
    out = [e for g, m in sorted(groups.items()) for e in m[:take[g]]]
    rng.shuffle(out)
    return out[:n]


def cap_templates(examples: List[Dict[str, Any]], rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Cut template sentences at random until they are at most TEMPLATE_SHARE of the reader's main sentences."""
    main = [e for e in examples if e["stage"] == "reader" and not e.get("parent")]
    templ = sorted((e for e in main if e.get("source") == "template" and not e.get("hinglish")), key=lambda e: e["id"])
    model = sum(1 for e in main if e.get("source") != "template")
    allowed = int(TEMPLATE_SHARE * model / (1 - TEMPLATE_SHARE))
    if len(templ) <= allowed:
        return examples, []
    cut = {e["id"] for e in rng.sample(templ, len(templ) - allowed)}
    return [e for e in examples if e["id"] not in cut], [e for e in examples if e["id"] in cut]


def family(e: Dict[str, Any]) -> str:
    if e.get("hinglish"):
        return "hinglish template"
    if e.get("source") == "template":
        return "template"
    if e["stage"] == "answers":
        return "answer: " + FIELDS.get(e.get("field"), "?")
    if e.get("parent"):
        return "change"                                  # the earlier sentence a change refers to
    return next((f for f, types in FAMILIES.items() if e["type"] in types), "other")


def stratum(e: Dict[str, Any]) -> str:
    if e.get("hinglish"):
        return "hinglish template"
    if e.get("source") == "template":
        return "template: " + e["type"]
    if e["stage"] == "answers":
        return "answer: " + FIELDS.get(e.get("field"), "?")
    if e.get("parent"):
        return "earlier sentence of a change"
    return e["type"]
