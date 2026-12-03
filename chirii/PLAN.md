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

## PROPOSED (3 December 2026): OS layer, tester access, pilot and second held-out set

> **For the owner's approval. Nothing here is built.** Once approved, this section replaces the S8–S9 rows above.
> Each stage's development tests and pass bars are written and committed **before** that stage is built, and the
> results are reported against them once, as in S1–S6. The lab GPU is paused, so everything below runs on the laptop.

**The freeze comes first.** No system change before the held-out run at `s6-final` is done: the held-out tasks are
written, reviewed and committed, the held-out runner is committed, the single run is made and its result goes through
the S7 reconsideration bars (`CRITERIA.md`). O1 starts after that. If the run is not done by 7 December, every date
below moves back by the same number of days.

| Stage | What | Dates |
| :--- | :--- | :--- |
| O1 | Reminders and a daily brief, in the app; an optional Windows notification | 7 – 20 Dec |
| O2 | Documents: upload PDF or text, answer only from them | 7 – 20 Dec |
| O3 | Calendar export (`.ics`) and encrypted data export and import | 21 – 31 Dec |
| S8 | Tester access: Cloudflare Tunnel with Cloudflare Access (option (b), approved) | 21 – 31 Dec |
| Pilot | January pilot with testers, with an opt-in "report a mistake" log | Jan |
| Held-out 2 | A second held-out set, written the same way as the first | Feb |
| S9 | Funding documents: README, diagram, roadmap, demo script | Feb |

### O1: reminders and daily brief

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

### O2: documents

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

### O3: calendar export and data export/import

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

### S8: tester access (option (b), approved 22 Nov)

- **What:** Cloudflare Tunnel with Cloudflare Access in front of the laptop app, as in `docs/TESTER_ACCESS.md`: a
  tunnel mode that requires and verifies the Cloudflare Access token (JWT), and checks the Host and Origin headers;
  the consent note is shown before a tester's first save; uptime limits are stated to testers.
- **Development tests (written first):** requests without a token, with an expired or wrong-audience token, with the
  wrong Host or Origin; local mode unchanged; a security checklist run once by the owner.
- **Pass bars:** every request without a valid token is refused (100%); all earlier login, isolation and encryption
  tests still pass; the checklist is complete before the first tester is invited.

### January pilot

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
