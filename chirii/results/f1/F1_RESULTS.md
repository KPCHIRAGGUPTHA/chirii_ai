# F1: the fresh 20-task set, run once on `s6b-final`

**What this is.** F1 has 20 new tasks, written by a fresh session from `F1_SPEC.md` alone and reviewed by the owner
(F-04 and F-05 rules tightened). It was committed (`55e55a0`) before any S6b fix, and its contents were not opened
while fixing. It was run **once** on the system tagged `s6b-final` (`fec458c`). The runner (`41e4b9a`, committed
before the run) checked that the system equals the tag, that the model file matches its SHA-256 and that
llama-server serves it. Settings: Qwen2.5-1.5B-Instruct Q8_0 at temperature 0, all-MiniLM-L6-v2, each sentence on its
`said_on`, one question with no history, and the text shown first is scored.

**No decision is attached** (`chirii/PLAN.md`): S7 goes ahead either way. As the owner decided, F1 is reported per type,
and its overall percentage is **not** compared directly with held-out 1, which had a different size and mix.

## By type

| Type | Tasks | Marker | Hand |
| :--- | ---: | ---: | ---: |
| lookup | 3 | 2/3 | 2/3 |
| date_window | 3 | 1/3 | 1/3 |
| plan | 4 | 2/4 | 2/4 |
| unknown (not in memory) | 3 | **3/3** | 3/3 |
| semantic | 4 | 3/4 | 3/4 |
| update | 3 | 2/3 | 2/3 |
| **All** | 20 | **13/20** | 13/20 |

Guard: 12 clean, 5 lead dropped, 3 answered by code, **0 fallbacks**. Invented values flagged by the marker: 1 (F-04,
the ends of the period "before 20 July"; a marker gap, see below). Median time per answer: 5.4 s.

The hand check agrees with the marker on all 20. One wording oddity among the passes: F-12 calls a shop "Shop's"
(the S6b first-word name rule read "Shop ka" as a name), but the answer is right.

## Failures by cause

Labels in `labels.json`, committed before any change.

| Cause | Tasks | What happened |
| :--- | :--- | :--- |
| Code: router | F-05 | A Hinglish period question with no I/my ("Next 10 days mein kya kya paise dene ya lene hain?") went to general knowledge (the known gap for questions without a personal word) |
| Code: planner | F-09 | The plan's medicines line drops the medicines' clock times (it shows only named dose times like "after breakfast") |
| Code: rules extraction | F-10 | "every Monday to Friday" was read as Monday only |
| Code: rules extraction | F-19 | "…after I returned the damaged tins: now ₹25,900" was read as "done" ("returned"), so the bill was marked paid instead of changing its amount; the question also went to a month list |
| Model: Qwen's answer | F-01 | A Hinglish lookup was answered by echoing the question, with the date but without the amount |
| Model: Qwen's extraction | F-04 | "Gas cylinder delivery…, keep ₹905 cash ready" was stored as money to receive, so a payments list left it out |
| Not distinguishable | F-17 | The guide's note (IEEE format, literature survey) was not in the answer. The runner does not record which memory lines the model was given, so retrieval cannot be told apart from the model's choice |

None of the causes fixed in S6b appears among these failures. The new causes are code, except F-01 (the Hinglish
answer type left to S7) and F-04 (a Qwen kind choice).

**Marker gap seen, not changed:** the marker's period reader has no "before <date>", so the start and end of such a
period count as invented (F-04 fails for its missing item anyway).

**Runner gap:** the memory lines given to the model are not recorded, so retrieval failures can't be told from model
failures (F-17). Later runs should record them.

## Noise

13/20 is 65%; the 95% interval is about 43–82%. One task moves the score by 5 points. Each type has only 3 or 4
tasks, so per-type numbers show where failures fall, not rates.
