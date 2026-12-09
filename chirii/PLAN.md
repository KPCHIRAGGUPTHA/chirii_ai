# Chirii AI proof of concept: plan

Approved 21 November 2026. Target: a working demo by late February 2027 for VIT Vellore's Product Development Fund.

Stages are called S0, S1, … so they don't clash with the research repo's Phases 0–31. Each stage ends with a run,
the results shown, an entry in `docs/PROGRESS.md` and a commit on the `chirii-poc` branch.

## Key decisions

| Decision | Why |
| :--- | :--- |
| Start with **plain Qwen2.5-1.5B-Instruct** plus memory and retrieval, no fine-tuning | It is Apache-2.0 (commercial use allowed), and earlier fine-tunes cost reasoning ability (GSM8K 64.6% → 43.2%, Phase 23B) |
| Fine-tune **only if** plain Qwen with memory misses the S1 bar | Avoids paying the fine-tuning cost unless it buys something |
| **Q8_0 GGUF** by default; 4-bit only if it passes the S1 eval within noise | Q4_K_M lost 7 points on the earlier fine-tune (Phase 23B); Q8_0 never did |
| One model interface for llama.cpp locally and any GPU server later | Swapping to Qwen2.5-7B-Instruct or a rented GPU is a settings change, not a code change |
| **Qwen2.5-3B is excluded** | Its licence (Qwen Research License) is non-commercial |
| alpaca-cleaned, SciQ and PKU-SafeRLHF are **never used in commercial training** | Non-commercial licences (`DATA_NOTICES.md`) |
| Memory facts come from SQLite; the model only words the answer | Dates, amounts and appointments must never be invented |

## Where things run

- **Laptop (Windows, CPU):** the whole app — memory, API, UI and the Q8_0 model through llama.cpp.
- **College GPU PC (RTX A2000 12 GB, Linux), December only:** benchmarks of plain Qwen2.5-1.5B and MiniGPT on ARC-Easy,
  HellaSwag, an MMLU subset and GSM8K. Lab access may end on 31 December.
- **Rented GPU (IndiaAI Compute Portal):** only for an S7 fine-tune, if one is triggered.

**How a GPU job works:** each job is a self-contained script in `chirii/gpu/` with a `RUN_ON_GPU.md` giving the setup
commands, the exact run command, the expected runtime and the output files to commit. The owner runs it on the GPU PC
and pushes the results; the laptop pulls them.

## Stages and dates

> The S6–S9 rows of this original table are superseded by "Schedule from 3 December" below. Kept as the record of the
> plan approved on 21 November.

| Stage | What | Target dates |
| :--- | :--- | :--- |
| S0 | Setup: folders, pinned Python 3.12 environment, settings, privacy-safe logging, licence register, plan | 21–23 Nov |
| S1 | **50-task** everyday-assistant eval (the development set), written before any system exists, plus pass bars (approved 21 Nov); GPU benchmark job ready by 1 Dec | 24 Nov – 4 Dec |
| S2 | Memory store: SQLite per user, sentence → structured item extraction (rules), FAISS search over notes, delete-all-data (done 21 Nov) | 5 – 15 Dec |
| Slice | **Early end-to-end demo** (done 21 Nov; confirmation card and answer fact-check guard added): add memory → ask → answer in a minimal web page. Hybrid extraction: rules first, Qwen → JSON → code validation only when the rules fall back to a plain note; measured on 20 new varied sentences, rules-only against hybrid, first try | 16 Dec – 2 Jan |
| S3 | Ask with context. **Done 22 Nov:** first official run (a), (b) and plain Qwen; S7 triggered (bar A 28/50) and deferred by the owner (`CRITERIA.md`). **Still to do:** safety layer; **scale check** with about 500 generated memory items per user (search and date-window speed and accuracy); fresh extraction set of 20 (target: wrong and not flagged ≤ 2/20) | 3 – 16 Jan |
| S4 | **Structured reasoning moves into code** (owner, 22 Nov): question router (rules, then Qwen constrained); code-built date windows and payments with totals; planner (order, clashes, tomorrow, reminders); specific-item check; the S3 code bugs; marker fixes with S3 re-marked next to the originals; **run (c)** on the 50 development tasks (a development number). GPU diagnostic with Qwen2.5-7B (no decision attached) | 17 – 23 Jan (started 22 Nov) |
| S5 | FastAPI service and login hardening, per-user isolation tests, **encryption at rest decided** (options such as SQLCipher or app-level encryption with the key from `.env`) and a tester consent note, `docs/PRIVACY.md` final. **No real users before this is done** | 24 Jan – 3 Feb |
| S6 | Friendly mobile-ready chat UI with memory sidebar and "Plan my day"; write the **30-task held-out set** and commit it with its marking rules before any run, then run it once on the final system | 4 – 14 Feb |
| S7 | **Triggered on 22 Nov by the S3 run (bar A 28/50 in run (b))**; its plan comes to the owner for approval first. Decision gate under the approved rule in `chirii/CRITERIA.md`: bar A below 35/50 → fine-tune; 35–39 → failure analysis, fix retrieval and prompts, rerun once; benchmarks table | decided by 16 Jan |
| S8 | Low-cost deployment: Docker Compose, Q8_0 default, CPU server notes, GPU endpoint option | 15 – 19 Feb |
| S9 | Funding documents: README, Mermaid diagram, roadmap, `docs/DEMO_SCRIPT.md` | 20 – 24 Feb |

## Schedule from 3 December 2026

> **Approved by the owner on 3 December, as written** (O1–S9 first; then the order, the dates and the S6b and S7
> plans, after the held-out result). Each stage's development tests and pass bars are written and committed
> **before** that stage is built, and the results are reported against them once.

**Owner's decisions on approval (3 Dec):**
- **F1 mix:** weighted towards plan, semantic and update, as proposed (lookup 3, date window 3, plan 4, not in memory
  3, semantic 4, update 3). Report F1 per type, and **do not compare F1's overall percentage directly with held-out
  1** (a different size and mix).
- **S6b adds no rules for the three model-caused types;** they are left to S7.
- **The "Coming up tomorrow" note** is added to the spec now, before F1 is written (`HELDOUT_SPEC.md`, `F1_SPEC.md`).
- **GSM8K:** 256 new tokens on both sides, as `CRITERIA.md` says.
- **S7 data check:** the builder checks the 100-example sample, and the owner also checks 20 of them before training
  starts.

**Order (owner, 3 Dec):** the held-out result (19/30 at `s6-final`) triggered S7 under the rule, so the order is S6b code
fixes, then S7, then O1/O2. The held-out run at `s6-final` stays the result for that tag and is never rerun.

| Stage | What | Dates |
| :--- | :--- | :--- |
| S6b | Fix the 8 code-caused held-out failures **by cause**; measured on a new fresh 20-task set | done 4 Dec (`s6b-final`, F1 13/20) |
| S6c | The 4 code-caused F1 gaps and the name side effect; runners record the memories given (no score) | done 4 Dec (`s6c-final`) |
| S7 | Qwen (LoRA) reads every sentence into a memory, rules validate; Hinglish questions (revised 4 Dec, for approval) | **starts now**: 4 – 24 Dec |
| S7b | One retry after S7 failed bars 1 and 2 (owner, 9 Dec): more K and C data, stronger code checks, Hinglish answers; scored only on new sets X2, Q2 (and F2, no decision) | 9 – 24 Dec; not done by 24 Dec → S7 stops, plain Qwen stays |
| O1 | Reminders and a daily brief, in the app; an optional Windows notification | from 26 Dec |
| O2 | Documents: upload PDF or text, answer only from them | from 26 Dec |
| O3 | Calendar export (`.ics`) and encrypted data export and import | Jan |
| S8 | Tester access: Cloudflare Tunnel with Cloudflare Access (option (b), approved) | Jan |
| Pilot | Pilot with testers, with an opt-in "report a mistake" log | late Jan – Feb |
| Held-out 2 | A second held-out set, written the same way as the first | Feb |
| S9 | Funding documents: README, diagram, roadmap, demo script | Feb |

**Rule from the held-out lesson (`docs/PROGRESS.md`, 3 Dec):** every score from now on comes from a fresh set written
before the work it measures. A set that anything was fixed against is never used again as a score.

### S6b: code fixes by cause (PROPOSED, 4–11 Dec)

**Measurement first.** Before any fix, a fresh session writes a **new set of 20 tasks (F1)** from `HELDOUT_SPEC.md`,
by the same process as the held-out set: it sees only the spec. The builder checks the format only, and the owner
reviews and commits it before any fix.

- **Mix and ids:** a one-line note to the fresh session sets the count to 20 and ids `F-01`–`F-20`, 4 tasks per
  person. Suggested mix: lookup 3, date window 3, plan 4, not in memory 3, semantic 4, update 3. Plans, semantic and
  updates get one more each because they were the weak types; the mix is the owner's choice.
- **Format check:** `check_heldout_format.py` gets a count and id-prefix option. This is eval code, not system code.
- **Spec note:** one sentence is added to the spec for this and later sets: plans may end with a line "Coming up
  tomorrow (…)", so `must_not` rules should target an item wrongly placed on the asked day, not tomorrow's line. This
  describes what the person sees, like the existing note on long-list summaries; owner's approval needed.
- **The run:** F1 is run **once**, after all fixes, on the S6b system frozen and tagged `s6b-final`, by the held-out
  runner with the same settings. Results are reported with the same bars (A, B, C') and the noise caveat. A 20-task
  set is coarse: one standard error at 80% is about 9 points. **No decision is attached:** S7 goes ahead either way.

**Never tuned to the held-out tasks.** Each fix is a general rule for its cause, tested on the builder's own new
examples, never on the held-out sentences or questions. The held-out replies are not used as tests, and held-out 1 is
not rerun.

| # | Cause (held-out tasks where it was seen) | Fix, as a general rule | Own tests (written first) |
| :--- | :--- | :--- | :--- |
| 1 | Router: a question about a saved note or person goes to a date list or to general/writing help ("what's changing from next month", a named person's udhaar, "what should I study for…") (H-21, H-18, H-25) | Before the general or writing routes, and before a date list, check whether the question's names and topic words match a saved note or person; a date list only when the question asks for dated things ("due", "pay", "what's on", "plan") | 30 own questions in both directions (note questions with a time phrase; window questions with a topic word; general questions that happen to share a word) |
| 2 | Specific-item check: wrong person accepted (another child's PTA meeting given as Karthik's) (H-17) | When the question names a person, the item must be about that person; otherwise "I don't have anything about Karthik's …" | 15 own cases: siblings, spouses, two people with similar names, possessive and Hinglish forms |
| 3 | Specific-item check: a general word missing from the note blocks a right item ("nothing about college") (H-23) | Only names, and words that name the thing asked about, are required; context words (college, office, school, doctor) are not | 15 own cases, including the S4 cases it was built for, which must still pass |
| 4 | Update linking: a short form not linked ("Physio" vs "Physiotherapy") (H-29) | Link on word stems, prefixes and a small list of common short forms (physio, appt, exam/mid-sem, EB/electricity), within the same kind and weekdays; when unsure, ask in the card as now | 20 own changes (moved, new time, same days, short forms), plus cases that must **not** link |
| 5 | Rules extraction: an event with a time stored as a deadline ("…at 11 am, parents must come"; "comes at noon to collect") (H-12, H-13) | A dated sentence with "at <time>" and no "by/due/before/deadline" is an event, not a task | 20 own sentences, both ways ("submit by 5 pm" stays a deadline) |
| 6 | List display: an event shown on another item's date in a before-an-event list (Deepavali on 22 Oct) (H-07) | Find and fix the display bug (diagnose first, report the cause) | 10 own before-event lists, with items on the event's day and on other days |
| 7 | Wording seen while reading the replies: a weekly title cut to its first weekday ("Gym every Tuesday" on a Saturday); a lead sentence split around the list; "by 12:00 pm" on a timed event | Titles drop the repeat words (the line shows the day); the lead goes before the list or is dropped | Own fixtures |
| 8 | Marker (3 held-out marker errors: the end of "in September" or "next month" counted as invented) | Period ends for whole months and "next month" count as worked out (the S4b marker change, completed). By the rule at the top of `CRITERIA.md`: committed before F1, and the held-out replies are re-marked and shown **next to** the original 19/30, which is never replaced | Marker tests on own replies |

**Left to S7, not fixed in S6b:** the three model-caused types (repeat and daily items, "instead" changes, Hinglish
"when" questions). Rules for them would also help, but adding them in S6b would hide what S7 changes. Recommended:
leave them to S7 for a clean measurement, and add rules afterwards if S7 doesn't fix them. This is the owner's call.

**Done when:** all existing tests and the new ones pass, `docs/KNOWN_GAPS.md` is updated, the tag `s6b-final` is set,
F1 is run once and reported, and everything is committed and pushed.

### S7: Qwen reads sentences into memories (REVISED 4 Dec, PROPOSED for the owner's approval; from 4 Dec to 24 Dec)

> Revised on the owner's instruction (4 Dec) to broaden the target. The bars, the no-harm checks, the compute plan and
> the rollback are kept as approved on 3 Dec. The few changes that the broader target forces are marked **(changed)**.
> Nothing is trained before the owner has checked 20 training examples.

**Goal (changed).** Before, Qwen read a sentence only when the rules gave up. After S7, **Qwen (fine-tuned) reads every
sentence into a memory item, and the code rules only validate.** Every date, time, amount, weekday and day of the
month must be grounded in the sentence, as now. Weekdays and "every day" are allowed only with words that say the thing
repeats. The kind must not contradict a strong rule signal (a payment word means the person pays; "owes me" means
money to receive). When validation fails, the rules' reading is used and the card asks the person to check. The same
LoRA also covers **Hinglish questions**. Ship the fine-tune only if every bar passes; otherwise plain Qwen stays, with
the rules first, as today.

**Target types (changed: broadened).** Training covers these as **types**. Sentences are generated new for each type
and never copied from any evaluation set.

| Type | Examples of the type (not training sentences) | What the reader must give |
| :--- | :--- | :--- |
| Repeats | every day / every night / daily / roz; every Tue and Fri; Monday to Friday; on the 10th of every month; twice a day at 8 am and 8 pm | daily flag, weekdays, day of month, all times |
| Ranges | exams from 5 to 9 March; on leave 12–16 June; night shift week | date and end date |
| Corrections and "instead" / "now" changes | "pay him on 21 Oct instead"; "now at 4 pm, same days"; "postponed to…"; "correction: it's on the 14th" | update, its action, the new value |
| Paid vs changed amounts | "paid ₹2,000 of the ₹5,000"; "paid in full"; "bill corrected, now ₹8,900" | update: paid (with part amount) or changed amount |
| Money owed vs money to keep ready | "I owe Ravi ₹800"; "keep ₹905 ready for the gas delivery"; "Joshi owes me ₹1,200" | bill or task (the person pays) vs receivable (the person receives) |
| Receivables | "Rahul will return ₹1,500 on Friday"; "salary credited on the 1st"; "refund of ₹640 due" | receivable or income, amount and date |
| Appointments vs deadlines | "electrician comes at 3 pm" vs "submit the form by 5 pm"; "parents must attend at 11 am" | appointment vs task, time vs deadline |
| Hinglish sentences | "Kal subah 10 baje dentist", "har mahine 5 tareekh ko rent ₹15,000" | the same fields as English |
| Hinglish questions | "kab hai", "kitne baje", "kitna dena hai", "kis din" | an answer with the date, time or amount asked, from the given memory lines only |
| Robustness | typos, Indian English, ₹1,500 / 1500 rs / 1.5k, relative dates with `said_on` | the same fields |

**Reader output (changed: the JSON has the fields the types need).** The fields are kind, date, end_date, time,
extra_times, amount, day_of_month, weekdays, every_day and action (for updates: paid, changed, moved, cancelled or done;
plus paid_amount for a part payment). The app's validation and the item store are extended to read them. This is S7
code, built and tested on own examples before any evaluation set is run.

**Data.**

- **How each example is made (changed: the code's values are the answer).** For each type, code first samples a
  fictional item and fixes its values (kind, dates, times, amounts, people, `said_on`). **Qwen2.5-7B-Instruct**
  (Apache-2.0, in `chirii/data/SOURCES.md`) then writes one natural sentence (English, Indian English or Hinglish) that
  says exactly that item. The training target is the code's item, so the label is right by construction whenever the
  sentence passes verification.
- **Verification by code:** a sentence is kept only if every date, time and amount in the target is in the sentence or
  derived from it and its `said_on`, and the sentence has no other date, time or amount. Repeat words must be present
  when the target repeats and absent when it doesn't. Words for owing, receiving and paying must match the kind. For
  updates, the earlier sentence it changes is generated too, and code checks the link.
- **Hinglish answers:** memory lines and a Hinglish question, with a target answer written by the 7B and kept only if
  it has the asked date, time or amount and no value that isn't in the lines.
- **Hand check:** the builder checks a random 100 of the kept examples and reports the error rate; above 5%,
  generation is fixed first. **The owner also checks 20 before training starts** (owner, 3 Dec).
- **Size:** about 3,000 reader examples (spread over the types), 1,000 Hinglish answer examples, and about 1,000
  **replay** examples (plain Qwen 1.5B's own answers to general and maths prompts written by the 7B), to protect
  general ability.
- **Recorded:** licences and generation settings in `SOURCES.md` and `DATA_NOTICES.md`. Nothing from non-commercial
  datasets and no real personal data.
- **Contamination:** `phase9/check_contamination.py` (exact, near at Jaccard ≥ 0.8, and contained) against held-out 1,
  F1, every development set, the extraction sets, X1 and Q1. Flagged examples are dropped; the check must report 0
  before training.

**Evaluation sets, written by a fresh session from `chirii/eval/S7_EVAL_SPEC.md`** (like the held-out set: the fresh
session sees only the spec, the builder checks format only, and the owner reviews and commits before any training):

- **X1, sentences read into memories (changed: 80 sentences, so the broadened types get the same bar).**
  - R, repeats and ranges: 20;
  - C, changes (corrections, instead/now, paid vs changed amounts, cancelled, done): 20;
  - K, kinds and money (owed vs keep-ready vs receivable, appointments vs deadlines): 20;
  - M, mixed everyday: 20.

  About a quarter of each group is Hinglish.
- **Q1, Hinglish questions (changed: when, what time, how much, which day).** 20 questions with their memories.

**Bars, written and committed before any training** (as approved; the per-group bar is applied to the new group K):

| # | Test | Bar |
| :--- | :--- | :--- |
| 1 | **X1** (80 sentences; each counted right only if every field of its item is right, and for a change, if the changed item ends with the right values) | Fine-tune at least 17/20 on **each targeted group (R, C, K)** **and** at least 5 better than plain Qwen on it; on the mixed 20 (M), no more than 1 worse than plain Qwen; wrong and not flagged ≤ 2/60 on R, C and K together, and ≤ 1/20 on M. Plain Qwen is run as the reader in the same new pipeline. Today's rules-first system is reported beside them for reference |
| 2 | **Q1** (20 Hinglish questions) | At least 17/20 pass (the date, time or amount asked, right); invented values 0 |
| 3 | **S1 eval** (no-harm check, not a score) on the S6c system | Plain Qwen against the fine-tune: net loss of at most 2 tasks, McNemar not significant |
| 4 | **GSM8K**, all 1,319, under the 2-point rule | Within 2 points of plain Qwen, both sides at **256 new tokens** (owner, 3 Dec), same machine and day |
| 5 | **BFCL** under the 2-point rule | Within 2 points of plain Qwen, same harness and day; if the harness can't be set up, reported as not run and the owner decides |
| 6 | **Q8_0 GGUF faithful** | X1 and Q1 scores of the Q8_0 file within 1 task of the merged fp16 model |
| 7 | All tests, including safety | Pass unchanged |

If every bar passes, the fine-tune ships; if any bar fails, plain Qwen stays. One training run plus at most one retry,
with changes decided before seeing the test sets (data mix or learning rate only). Then a fresh 20-task set (F2),
written before training, is run once with each model, task by task, and reported (no decision attached; it feeds
held-out 2).

**Compute (as approved).**

- **Kaggle free GPU** (T4 or P100): fictional data only. The training data is built and checked **on the laptop**, then
  uploaded to Kaggle as a dataset; the notebook trains the LoRA (r = 16, small learning rate, 1–2 epochs, fp16 on the
  T4), merges it and saves the merged model.
- **Data generation on the laptop:** Qwen2.5-7B-Instruct as a GGUF in llama-server on the CPU (15 GB RAM, 16 threads).
  This needs the owner's OK to download the 7B file, about 4.7 GB for Q4_K_M (the writer only phrases sentences; the
  values come from code). If it is too slow, the same generation script can run on Kaggle.
- **Fallback:** lab PC 30 before 30 December.

**Output and rollback (as approved).**

- **Model files:** the merged model becomes a Q8_0 GGUF; its SHA-256 and the training commit go into `SOURCES.md`, and
  the file is not committed to git.
- **Swappable in config:** a setting chooses plain or fine-tuned (and the reader mode: rules-first or Qwen-first).
- **Rollback:** the plain Q8_0 file stays untouched. Rolling back is one setting and a server restart, and a test
  checks that both start. The pendrive backup gets the new GGUF and its checksum.

### S7b: one retry, scored only on new sets (owner, 9 December 2026)

**Why.** The first fine-tune failed bars 1 (X1) and 2 (Q1) on 6 December, so plain Qwen stays
(`chirii/results/s7/S7_BARS.md`, `docs/PROGRESS.md`). It read 65/80 X1 sentences right against plain Qwen's 44, but
6 of 60 wrong readings in R, C and K were saved without a check (limit 2), group K was 11/20 and Q1 was 11/20. The plan
allows one retry. The owner decided it on 9 December, before X2, Q2, F2 or any S7b data existed.

**Changes (decided now, nothing else changes):**

- **(a) More training data for groups K and C, as types:** the direction of money (the person owes, is owed, or
  receives), money to keep ready or pay on the spot, receivables, "instead" changes and part payments. It is made the
  same way as S7's data: types sampled by code with code-fixed values, sentences worded by the 7B writer, the same
  verifier, never copied from any evaluation set.
- **(b) Stronger code checks, so that a wrong reading is flagged, not saved.** The 6 unflagged wrong readings in X1 are
  analysed by type. X1 has been run and is never scored again, so reading its results to find causes is allowed. Each
  fix is a general rule for its cause, tested on the builder's own new examples, never on X1's sentences. The checks
  apply to every reader (plain Qwen, the fine-tune and the rules), as now.
- **(c) Hinglish answers back in the training data:** questions made from code templates, each answer accepted only
  if it passes the stricter answer check.
- **Training settings:** as for S7 (LoRA r 16, alpha 32, dropout 0.05, lr 1e-4, 2 epochs, fp16, Kaggle), unless the
  owner changes them at the review before training. The training run is the one retry the plan allows.

**New evaluation sets, written before any S7b training, each by a fresh session from a spec:**

| Set | Spec | What | Use |
| :--- | :--- | :--- | :--- |
| X2 | `chirii/eval/S7B_EVAL_SPEC.md` (X1's spec, names changed) | 80 sentences, groups R, C, K, M | Bar 1 |
| Q2 | same file | 20 Hinglish questions | Bar 2 |
| F2 | `chirii/eval/F2_SPEC.md` (F1's spec, names changed) | 20 end-to-end tasks | Run once with plain Qwen and S7b; reported, no decision |

The fresh session sees only its spec, the builder checks the format only, and the owner reviews and commits each set
before the S7b data's contamination check and before training. The contamination check
(`phase9/check_contamination.py`) adds X2, Q2 and F2 to every set it already checks, and must report 0 before training.

**F2 for the first fine-tune is dropped.** It was meant to be written before training, and it was not.

**Bars:** the same seven as S7 (`chirii/CRITERIA.md`, "S7b"), on X2 and Q2, with plain Qwen as the reader in the
same pipeline. GSM8K is run on Kaggle for S7b. BFCL is not run, as for S7, and the owner decides.

**Order:**

1. Record S7's result (done 9 Dec).
2. The owner runs the three fresh sessions. The builder checks the format, and the owner reviews and commits X2, Q2
   and F2.
3. The builder works on (b), the code checks, with its own tests. This doesn't need the new sets and can start at once.
4. The builder makes the (a) and (c) data, runs the contamination check (0 needed), and does the builder's check of
   100. The owner checks 20.
5. **STOP: the owner reviews everything before S7b training.**
6. The owner trains on Kaggle. Q8_0 is made and its SHA-256 recorded. The code is frozen and tagged `s7b-final`.
7. Every bar runs once: X2, Q2, the S1 no-harm check, Q8_0 against f16, all tests, and GSM8K on Kaggle. F2 runs once
   with each model.

**Proposed for the owner (F2's two systems):** plain Qwen on the system that ships today (`rules_first`), and S7b on
the same frozen code with `qwen_first`. Each task runs once per system, and F2 is reported per type, as F1 was.

**Deadline:** S7b is done (every bar run and reported) by **24 December**. If not, S7 stops and plain Qwen stays.
O1 starts on 26 December either way. Its development tests and bars may be written alongside S7b.

### O1: reminders and daily brief (from 26 Dec)

- **What:** reminders come from saved items that have a date or time: one-off items, monthly bills (`day_of_month`),
  weekly routines and medicines at set times. A daily brief, shown when the app is opened (and optionally at a time
  the person chooses), lists today's timed things in order, what is due today and in the next 3 days, and any clashes.
  It is built by the same code as the planner and the date windows; the model writes nothing in it. An optional
  Windows notification is off by default and opt-in, and it shows **no content** ("Chirii: 3 reminders today"), so
  nothing personal appears on a lock screen.
- **Development tests (written first):** 40 reminder cases (one-off with and without a time, monthly including the
  29th–31st in short months, weekly, several medicine times a day, items moved, cancelled or paid by a later
  sentence, across midnight and month ends) and 10 daily-brief fixtures with fictional people.
- **Pass bars:** 40/40 reminders at the right day and time (this is code, so every case must pass); no reminder for a
  cancelled, paid or done item (0 allowed); in all 10 briefs, every item due today is present, the brief agrees with
  the planner, and no date, amount or time is invented (0 allowed); the notification text contains no item content
  (test). All earlier tests still pass.

### O2: documents (from 26 Dec)

- **What:** the person uploads a PDF (with a text layer) or a text file. It is stored encrypted in their vault, can be
  deleted on its own, and is removed by "delete all my data". Questions about documents are answered **only** from the
  documents, quoting where the answer came from; if they don't contain the answer, the reply is "The documents don't
  say." Dates found in a document (a due date, an expiry, an exam date) are **offered** as memories through the
  existing Got-it confirmation card; nothing is saved without the person's tap. Scanned PDFs with no text are refused
  with a clear message (no OCR now).
- **Development tests (written first):** 6 fictional documents (a rental agreement, an insurance policy, a school
  circular, a prescription, a utility bill, a warranty card) and 30 questions: 20 answerable from them and 10 not
  (including 4 where a similar fact is present). Plus tests that no date is saved without confirmation, for deletion,
  for per-user isolation and for a scanned PDF.
- **Pass bars:** at least 16/20 answerable questions right, with the source quoted; at least 9/10 unanswerable
  questions get "The documents don't say" with no guess; invented dates or amounts: 0; dates saved without a tap: 0
  (test); deletion and isolation tests 100%.

### O3: calendar export and data export/import (January)

- **What:** export saved dated items as an `.ics` file (one-off events; monthly and weekly repeats as repeat rules),
  for Google Calendar or Outlook. Export all of a person's data as one file encrypted with a passphrase they choose
  (Argon2id and AES-256-GCM, as the vault uses), and import it into a new or empty account. The export never contains
  `CHIRII_DATA_KEY` or `CHIRII_SECRET_KEY`.
- **Development tests (written first):** `.ics` from 25 fictional items, read back by a standard parser; export →
  import round trips for 3 fictional people; a wrong passphrase; a damaged file; importing into an account that
  already has data; checks that one person's export never contains another person's data.
- **Pass bars:** every `.ics` event has the right date, time and repeat (25/25), and one manual import into Google
  Calendar is checked by the owner; round trips give back exactly the same items (3/3); a wrong passphrase or damaged
  file fails cleanly and changes nothing; importing never merges into another person's account (test).

### S8: tester access (option (b), approved 22 Nov; January)

- **What:** Cloudflare Tunnel with Cloudflare Access in front of the laptop app, as in `docs/TESTER_ACCESS.md`: a
  tunnel mode that requires and verifies the Cloudflare Access token (JWT), and checks the Host and Origin headers;
  the consent note is shown before a tester's first save; uptime limits are stated to testers.
- **Development tests (written first):** requests without a token, with an expired or wrong-audience token, with the
  wrong Host or Origin; local mode unchanged; a security checklist run once by the owner.
- **Pass bars:** every request without a valid token is refused (100%); all earlier login, isolation and encryption
  tests still pass; the checklist is complete before the first tester is invited.

### Pilot (late January – February)

- **What:** a small group of testers uses the app with their own entries, after the consent note. A **"report a
  mistake"** button is opt-in **per report**: only when a tester taps it are that question, the reply and the
  tester's comment saved, encrypted, in a separate reports file. Nothing else about conversations is logged, as now.
- **Rules:** reports are read, labelled (wrong fact, missed item, safety, wording, other) and counted. Fixes are
  batched and logged in `docs/PROGRESS.md` with the reports they answer; no tuning on a single report in secret.
  Testers can delete their reports along with all their data.
- **Pass bars (written before the pilot):** number of testers and active days; reports per 100 questions by label;
  invented facts reported: target 0, each one investigated; safety reports: each read within a day.

### Second held-out set (February)

- A new spec, written before any task: new people and new wordings, including the O1 and O2 features. A fresh session
  writes the tasks from the spec alone, the builder checks the format only, the owner reviews and commits, the system
  is frozen and tagged first, and the set is run once, exactly as for the first held-out set (`CRITERIA.md`).

### S9: funding documents (February)

- README, a Mermaid architecture diagram, roadmap, `docs/DEMO_SCRIPT.md`, and the results of both held-out runs and
  the pilot, reported as they are.

## Privacy requirements (all stages)

- **No real user data until encryption at rest and the tester consent note are done (S5).** Until then the app
  runs with fictional data only.

- "Delete all my data" removes the user's SQLite rows and FAISS vectors.
- No message content in logs: code logs only through `chirii/app/logging_setup.log_event`, which refuses unknown fields
  and hashes user ids.
- Passwords are hashed with Argon2; secrets live only in `.env`, which git ignores.
- `docs/PRIVACY.md` says what is stored, where, and how to delete it, with a note on India's DPDP Act 2023.

## Out of scope now, kept possible

Voice input, Indian-language support, mobile app and WhatsApp access. The API is designed so these become new clients
of the same service.

## Code reused from the research repo

| Piece | Source |
| :--- | :--- |
| Calculator | `phase11/calculator.py` |
| Self-harm safety layer (Tele-MANAS 14416, 112) | `phase14/safety_layer.py` |
| Qwen document-answer prompts | `phase23/rag_runtime.py`, `phase24/runtime_v2.py` |
| Qwen LoRA trainer (S7 only) | `phase23/train_lora.py` |
| GGUF quality and CPU timing checks | `phase23/eval_gguf.py`, `phase23/cpu_timing.py` |
| Contamination checker | `phase9/check_contamination.py` |

The router and the notes/calendar tools from Phases 27–31 are not in this repository and will be rebuilt in a simpler
form unless that code turns up on the GPU PC.
