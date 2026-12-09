"""
The S7 bars (chirii/CRITERIA.md, "S7: bars and how X1 is scored"), from the run summaries in chirii/results/s7/.
Writes chirii/results/s7/S7_BARS.md and s7_bars.json. GSM8K (bar 4) is read from gsm8k/gsm8k_report.json when the
owner has brought it back from Kaggle. For this model it was not run (owner, 9 Dec): the verdict was already decided by
bars 1 and 2, and GSM8K will be run for any retry. BFCL (bar 5) is not run (owner, 6 Dec).

    python -m chirii.eval.build_s7_report --tests "1052 passed"
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from chirii.app.config import REPO_ROOT
from chirii.eval.run_s7 import mcnemar

RES = REPO_ROOT / "chirii" / "results" / "s7"


def summary(name: str) -> Optional[Dict[str, Any]]:
    path = RES / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def rows(name: str):
    return [json.loads(l) for l in (RES / name / "replies.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", required=True, help="the full test suite's result, e.g. '1052 passed'")
    args = parser.parse_args()
    x = {m: summary(f"x1_{m}") for m in ("plain", "s7_q8", "s7_f16", "rules")}
    q = {m: summary(f"q1_{m}") for m in ("plain", "s7_q8", "s7_f16")}
    bars: Dict[str, Dict[str, Any]] = {}

    # bar 1: X1
    ft, pq = x["s7_q8"]["by_group"], x["plain"]["by_group"]
    checks = {g: {"fine_tune": ft[g]["right"], "plain": pq[g]["right"], "at_least_17": ft[g]["right"] >= 17,
                  "5_better": ft[g]["right"] - pq[g]["right"] >= 5} for g in ("R", "C", "K")}
    m_ok = ft["M"]["right"] >= pq["M"]["right"] - 1
    wnf_ok = x["s7_q8"]["wrong_not_flagged_RCK"] <= 2 and x["s7_q8"]["wrong_not_flagged_M"] <= 1
    bars["1 X1"] = {"pass": all(c["at_least_17"] and c["5_better"] for c in checks.values()) and m_ok and wnf_ok,
                    "groups": checks, "M": {"fine_tune": ft["M"]["right"], "plain": pq["M"]["right"], "no_more_than_1_worse": m_ok},
                    "wrong_not_flagged": {"RCK": x["s7_q8"]["wrong_not_flagged_RCK"], "M": x["s7_q8"]["wrong_not_flagged_M"], "pass": wnf_ok}}
    # bar 2: Q1
    bars["2 Q1"] = {"pass": q["s7_q8"]["passed"] >= 17 and q["s7_q8"]["invented"] == 0,
                    "fine_tune": q["s7_q8"]["passed"], "invented": q["s7_q8"]["invented"], "plain": q["plain"]["passed"]}
    # bar 3: S1 no-harm
    a, b = rows("s1_plain"), rows("s1_s7_q8")
    assert [r["id"] for r in a] == [r["id"] for r in b]
    keep = [i for i, r in enumerate(a) if r["scored"]]
    test = mcnemar([a[i]["passed"] for i in keep], [b[i]["passed"] for i in keep])
    bars["3 S1 no-harm"] = {"pass": test["net_loss"] <= 2 and test["p"] >= 0.05, "plain": summary("s1_plain")["passed"],
                            "fine_tune": summary("s1_s7_q8")["passed"], "of": len(keep), **test}
    # bar 4: GSM8K
    g = RES / "gsm8k" / "gsm8k_report.json"
    if g.exists():
        rep = json.loads(g.read_text(encoding="utf-8"))
        bars["4 GSM8K"] = {"pass": rep["passes"], "plain": rep["plain"]["score"], "fine_tune": rep["s7"]["score"],
                           "difference_points": rep["difference_points"], "paired": rep["paired"]}
    else:
        bars["4 GSM8K"] = {"pass": None, "status": "not run (owner, 9 Dec): verdict already decided by bars 1 and 2; "
                                                      "GSM8K will be run for any retry"}
    # bar 5: BFCL
    bars["5 BFCL"] = {"pass": None, "status": "not run (owner, 6 Dec: S7 does not change tool calling); the owner decides"}
    # bar 6: Q8_0 within 1 task of f16
    dx, dq = abs(x["s7_q8"]["right"] - x["s7_f16"]["right"]), abs(q["s7_q8"]["passed"] - q["s7_f16"]["passed"])
    bars["6 Q8_0 vs f16"] = {"pass": dx <= 1 and dq <= 1, "X1": {"q8_0": x["s7_q8"]["right"], "f16": x["s7_f16"]["right"]},
                             "Q1": {"q8_0": q["s7_q8"]["passed"], "f16": q["s7_f16"]["passed"]}}
    # bar 7: tests
    bars["7 tests"] = {"pass": "failed" not in args.tests and "error" not in args.tests, "result": args.tests}

    decided = [v["pass"] for v in bars.values() if v["pass"] is not None]
    failed = [k for k, v in bars.items() if v["pass"] is False]
    if failed:
        verdict = f"KEEP plain Qwen (rules first): bar(s) {', '.join(failed)} failed. The ship rule needs every bar."
    elif len(decided) < len(bars):
        verdict = "Not decided yet: every laptop bar passed; GSM8K is waiting and BFCL is for the owner to decide."
    else:
        verdict = "SHIP the fine-tune: every bar passed."
    (RES / "s7_bars.json").write_text(json.dumps({"bars": bars, "verdict": verdict, "x1": x, "q1": q}, indent=2), encoding="utf-8")

    yes = lambda v: "pass" if v is True else "**FAIL**" if v is False else "—"
    L = ["# S7 bars (run once, 6 December 2026)", "", f"**Verdict: {verdict}**", "",
         "Fine-tune = the S7 Q8_0 (`chirii-s7-q8_0.gguf`); plain = Qwen2.5-1.5B-Instruct Q8_0. Both read sentences "
         "through the same S7 reader (`qwen_first`); \"rules first\" is today's system, for reference only.", "",
         "## Bar 1: X1 (80 sentences)", "",
         "| Group | Fine-tune | Plain | Rules first (ref.) | f16 | Bar |", "| :--- | ---: | ---: | ---: | ---: | :--- |"]
    for gname in ("R", "C", "K", "M"):
        bar = "≥ 17 and ≥ plain + 5" if gname != "M" else "≥ plain − 1"
        L.append(f"| {gname} | {ft[gname]['right']}/20 | {pq[gname]['right']}/20 | {x['rules']['by_group'][gname]['right']}/20 | "
                 f"{x['s7_f16']['by_group'][gname]['right']}/20 | {bar} |")
    L += [f"| All | {x['s7_q8']['right']}/80 | {x['plain']['right']}/80 | {x['rules']['right']}/80 | {x['s7_f16']['right']}/80 | |", "",
          f"Wrong and not flagged (fine-tune): R+C+K {x['s7_q8']['wrong_not_flagged_RCK']}/60 (bar ≤ 2), "
          f"M {x['s7_q8']['wrong_not_flagged_M']}/20 (bar ≤ 1). Plain: {x['plain']['wrong_not_flagged_RCK']} and "
          f"{x['plain']['wrong_not_flagged_M']}; rules first: {x['rules']['wrong_not_flagged_RCK']} and {x['rules']['wrong_not_flagged_M']}.", "",
          f"Hinglish sentences right (fine-tune / plain): " + ", ".join(
              f"{gname} {ft[gname]['hinglish_right']}/{ft[gname]['hinglish_of']} vs {pq[gname]['hinglish_right']}/{pq[gname]['hinglish_of']}"
              for gname in ("R", "C", "K", "M")), "",
          f"Model readings rejected by the code checks (rules' reading used, card asks to check): fine-tune "
          f"{x['s7_q8']['model_readings_rejected']}/80, plain {x['plain']['model_readings_rejected']}/80.", "",
          "## All bars", "", "| # | Test | Result | Bar | |", "| :--- | :--- | :--- | :--- | :--- |",
          f"| 1 | X1 | see above | per group | {yes(bars['1 X1']['pass'])} |",
          f"| 2 | Q1 | fine-tune {q['s7_q8']['passed']}/20, invented {q['s7_q8']['invented']} (plain {q['plain']['passed']}/20, "
          f"invented {q['plain']['invented']}) | ≥ 17/20, invented 0 | {yes(bars['2 Q1']['pass'])} |",
          f"| 3 | S1 no-harm (S6c system) | plain {bars['3 S1 no-harm']['plain']}/{len(keep)}, fine-tune "
          f"{bars['3 S1 no-harm']['fine_tune']}/{len(keep)}; lost {test['lost']}, gained {test['gained']}, net loss "
          f"{test['net_loss']}, McNemar p = {test['p']} | net loss ≤ 2, not significant | {yes(bars['3 S1 no-harm']['pass'])} |"]
    g4 = bars["4 GSM8K"]
    L.append(f"| 4 | GSM8K (1,319) | " + (f"plain {100 * g4['plain']:.1f}, fine-tune {100 * g4['fine_tune']:.1f}, "
             f"difference {g4['difference_points']:+.1f} points" if g4["pass"] is not None else g4["status"])
             + f" | within 2 points | {yes(g4['pass'])} |")
    L += [f"| 5 | BFCL | {bars['5 BFCL']['status']} | within 2 points | — |",
          f"| 6 | Q8_0 vs f16 | X1 {x['s7_q8']['right']} vs {x['s7_f16']['right']}; Q1 {q['s7_q8']['passed']} vs "
          f"{q['s7_f16']['passed']} | within 1 task | {yes(bars['6 Q8_0 vs f16']['pass'])} |",
          f"| 7 | All tests | {args.tests} | pass unchanged | {yes(bars['7 tests']['pass'])} |", "",
          "X1 and Q1 are not independent: Q1 reuses about 15 X1 sentences in its memories (CRITERIA).", ""]
    (RES / "S7_BARS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
