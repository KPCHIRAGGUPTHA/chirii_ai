# Held-out run: the main result

**The 30 held-out tasks, run once on the system frozen at `s6-final`** (3 December 2026). This is the main result
(`chirii/CRITERIA.md`). The development runs (c)–(e5) were shaped by their own tasks' failures; this set was written by
a fresh session from the spec alone, reviewed by the owner (8 marking rules tightened before any run, `6c39d67`) and
run once.

**Setup, checked by the runner before it started** (`chirii/eval/run_heldout.py`, committed before the run in
`c623b88`):

- System code (`chirii/app`, `chirii/web`) identical to `s6-final` (`790f631`).
- Qwen2.5-1.5B-Instruct Q8_0, SHA-256 `d7efb072…63c8`, as recorded in `chirii/data/SOURCES.md`, served by llama-server
  b12359 on the laptop CPU, temperature 0.
- Embedding model all-MiniLM-L6-v2.
- Each task: a fresh store; each sentence added on its own `said_on` day and confirmed; one question, with no history.
- Scored: the text shown first, with `score_task` (marker as for runs (c)–(e5)).

## Scores

| Bar | Threshold | Marker (official) | Hand check |
| :--- | :--- | ---: | ---: |
| **A** overall | at least 24/30 | **19/30** | 19/30 |
| **B** "not in memory" | at least 4/5 | **4/5** | 3/5 |
| **C'** code-built fallbacks | at most 3/30 | **0/30** | – |

- Invented values flagged by the marker: 2 (H-10 and H-21; both are the end date of the period the question names,
  which the marker should treat as worked out).
- Guard: 23 clean, 4 lead dropped, 3 answered by code, 0 fallbacks.
- Median time per answer: 6.3 s (laptop CPU).

| Type | Marker | Hand |
| :--- | ---: | ---: |
| lookup | 5/5 | 5/5 |
| date_window | 4/5 | 4/5 |
| plan | 1/5 | 3/5 |
| unknown | 4/5 | 3/5 |
| semantic | 3/5 | 2/5 |
| update | 2/5 | 2/5 |

The hand check moves 3 tasks each way. It passes H-10, H-11 and H-13: the answers are right, and the marker caught a
period end or a correct "coming up tomorrow" line. It fails H-07, H-18 and H-25:

- H-07 shows a wrong date for Deepavali.
- H-18 only says "I'm not sure", without saying nothing is saved.
- H-25 adds general topics that the saved note rules out.

## S7 rule, applied as written

**Bar A is 19/30, below 21. Under the S7 reconsideration rule, S7 is triggered directly.** The hand check gives the
same 19/30, and on the hand check bar B (3/5) would trigger it directly too. Under the rule, "If S7 is triggered by
this rule, it goes ahead, with its own plan approved first."

## Failures by cause

Labels in `labels.json`, committed before any change.

| Cause | Marker failures (11) | All hand failures (11) |
| :--- | ---: | ---: |
| Scorer (answer right, marker wrong) | 3: H-10, H-11, H-13 | – |
| Code: router, specific-item check, update linking, rules extraction, list display | 5: H-12, H-17, H-21, H-23, H-29 | 8: adds H-07, H-18, H-25 |
| Model behaviour (Qwen's answer, or Qwen's extraction of the sentence) | 3: H-14, H-28, H-30 | 3 |

What the failures have in common:

- **Plans (1/5):** two plans miss things because a sentence was stored wrongly:
  - daily medicines were stored with no repeat (Qwen extraction, H-14);
  - "parents must come" was stored as a deadline (rules, H-12).
- **Updates (2/5):** two changes were not connected to the item they changed:
  - "Physio" was not linked to "Physiotherapy" (rules, H-29);
  - "pay him on 21 October instead" was stored as a new bill (Qwen, H-28).

  One Hinglish answer gave the time without the date (H-30).
- **Semantic (3/5):**
  - "from next month" was routed to a date list (H-21);
  - "college" was treated as a missing word (H-23);
  - and by hand, a viva question was routed to writing help (H-25).
- **Not in memory (4/5):** Divya's PTA meeting was given as Karthik's (H-17).

## Noise

19/30 is 63%; the 95% interval is about 46–78%. A system that is truly right 80% of the time scores 19 or less only
2.6% of the times it is run (20 or less: 6.1%). So this result is not a near miss explained by noise: on new tasks the
system is clearly below the 80% bar. The 5-task bar B is coarse: 4/5 (or 3/5 by hand) is consistent with a wide range
of true rates.

**Against the development runs:** run (d) scored 49/50 on the 50 tasks the S4 work was built against. The last fresh
development set, (e5), scored 14/20 on its memory tasks at its first run, before anything was fixed for it. The
held-out 19/30 (63%) is close to that 70%, not to 49/50. On new wording the system is about where the fresh
development sets said it was. Most of the progress on the 50 tasks was specific to them, which is what the held-out
set was for.
