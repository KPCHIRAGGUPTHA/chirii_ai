# Known gaps (after run (e5), 22 November 2026)

The development-set loop stopped after run (e5), as the owner decided before the run. These gaps are logged here, **not
fixed now**. Each says where it was seen. Any fix later is development work and would need a fresh set to measure.

## S6b (4 December 2026): held-out causes fixed, and what is left

Fixed by cause, as general rules tested on the builder's own examples (`chirii/tests/test_s6b_fixes.py`):
- **Router:**
  - a question about what someone said or what is changing ("what did the principal say about next week?") is a
    note question, not a date list;
  - money owed by a named person ("Joshi ka udhaar…") is a memory question;
  - "what should I study / prepare / bring…" about a saved note reads the note.
- **Specific-item check:**
  - a capitalised first word that owns something ("Rohan's…", "Rohan ki…") is a name, and another person's item is
    not given;
  - a place word (school, college, office…) is not required when the item shares a distinctive word with the
    question.
- **Update linking:** short forms and stems ("physio" and "physiotherapy", appt, bday).
- **Rules extraction:** an event on a day at a time, with no by/due/before, is an appointment, not a deadline.
- **Qwen's extraction:** its weekdays are kept only when the sentence says it repeats (a one-off "on Friday, 29 October"
  was listed on every Friday).
- **Wording:** titles drop "every …"; a lead sentence is no longer split around a list.
- **Marker:** whole months and "next month" count as period ends.

**Left to S7 on purpose (owner, 3 Dec):**
- daily and repeating items that only Qwen reads ("every day at 8 am", "every night");
- indirect changes ("pay him on 21 October instead");
- Hinglish "when" answers without the date.

**Still open:** a name in lower case at the start of a question ("karthik's PTA") is not read as a name.

**Seen in F1 (run once at `s6b-final`, 4 Dec). Fixed in S6c (general rules, own examples), except the Qwen and marker items:**
- Router: a Hinglish period question with no I/my ("Next 10 days mein kya kya paise dene ya lene hain?") goes to
  general knowledge (F-05).
- Planner: the medicines line drops a medicine's clock time when it has no named dose time (F-09).
- Rules extraction: weekday ranges ("every Monday to Friday") are read as the first day only (F-10); "returned …
  now ₹25,900" is read as done/paid instead of a new amount (F-19).
- Qwen extraction: "keep ₹905 cash ready" for a delivery is stored as money to receive (F-04).
- The S6b first-word name rule reads "Shop ka …" as a name ("Shop's insurance renewal"; F-12, answer right).
- Marker: no "before <date>" period, so its ends count as invented (F-04).
- Runner: the memory lines given to the model are not recorded (F-17 can't be labelled). **Fixed in S6c:** every runner records them.
- **Still open after S6c:** Qwen's kind for "keep ₹905 cash ready" (S7 target); the marker's "before <date>" period.

## Wrong answers (most serious)

- **Made-up detail when one word of the question isn't saved.** "When does Mr. Desai's leave start?" (nothing about
  leave saved) → "4:00 pm on Fridays", taken from his weekly visit (D5-M12). The specific-item check only requires
  words from a fixed list of kinds of thing; "leave" is not on it. *Possible fix:* treat every content noun of a lookup
  as a key term, matched by meaning.

- **Fixed before s6-final (owner, 22 Nov):** "before / by / until <date or weekday>" (was read as that one day) and
  "in / during <month>" (was not read as a period). A third report, "Anything to pay before Priya's birthday?" going
  to general knowledge, was a mistake in my check (the router was called without the saved memories); in the app it
  already worked. See PROGRESS, S6 step 5a.
- **Questions with no "I/my" and no "anything/due"** ("Bills to pay before 10 Jan?") still go to general knowledge
  even though the period is now read (the router gap below, D5-M15).

## Extraction

- **Multi-day weekly repeats** written as abbreviated weekdays without commas or "and" ("Tuition for Riya every Tue
  Thu Sat 4pm") are read as the first day only (Tuesday), and not flagged for the user (extraction set C, the one
  "wrong and not flagged" of 20). Accepted with S5 (owner, 22 Nov); not fixed.

## Router

- **"plan" as a noun** ("the Jio plan", "my mobile plan") is read as a day plan (D5-M11).
- **"How does Saturday look for me?"** isn't a plan phrase (only "how does my X look"), so it gets a week list (D5-M07).
- **Questions without "my/I"** ("Is there any bill this week?") can go to general knowledge when the thing asked about
  ("bill") isn't on the list of specific things and "any" isn't one of the words that force memory (D5-M15).
- **"Selvi kaun hai?", "Who is Mr. Desai?"** go to lookup, not people (answers right; D5-P04, P05).

## Matching and lists

- **Hyphenated names never match** ("Where is the Wi-Fi router?" vs a saved "Wi-Fi router…"): memory text is split
  at the hyphen ("wi", "fi"), the question's term is not, so the specific-item check says "I don't have anything
  about Wi-Fi saved" (scale check SC-25, the one miss at both 40 and 500 items). A small fix (split both the same
  way); found in a scored run, so logged here rather than fixed silently. Accepted with S5 (owner, 22 Nov).
- **Long lists are complete but too long** (30 bills before an event; 9 badminton games on a Saturday): **addressed in
  S6 step 4** (a list over 12 lines is summarised, with "Show all").
- **Generic event words are required as key terms:** "my dentist appointment" vs a saved "Dentist Dr. Shetty…"
  (D4-P13).
- **Lists are not narrowed to the kind asked for:** "which subscriptions" also lists rent; "anything to renew this
  month" lists every item (D5-M03, D5-M19). Not wrong, but over-broad.
- **"Anything due…"** is read as payments only; a surgery was left out (D4-M05).
- **Meaning matching is conservative:** the threshold (0.66, calibrated on my own pairs) catches 16 of 30 true synonyms
  and 0 of 30 near-misses. Synonyms that the embedding model scores low (flat/apartment, grocery/provisions) are not
  matched unless they are stems or in the small Indian synonym map.

## Answers in Hinglish

- **Qwen echoes Hinglish questions** ("Kiraya ₹25,000 dena hai aur kitna?", "Kabir se kitne paise lene hain? 700.")
  and can drop part of the answer (D5-M02, D5-M20).

## Model facts (no code fix; the 7B diagnostic decides)

- **General knowledge:** wrong facts from Qwen 1.5B (Missile Man, national animal, 212°F; D4-K07, K08, K10).

## Marker

- **The consistency rule** flags "You haven't told me more than that" after a right answer (D4-P15, D5-P10). Any change
  must be recorded in CRITERIA.md before the run it affects, and old scores shown next to re-marked ones.
- **Amounts without ₹** ("700") are not seen by the amount rule (D5-M20).

## Post-pilot (owner, 22 Nov: deferred on purpose)

- **Per-user password-derived keys.** Today the server holds the data key, so the server could read any user's
  memories. Wrapping each user's key with a key derived from their password (Argon2id) would mean only the person can
  decrypt their data, but a forgotten password then loses it for good, and reminders can't run while they are logged
  out. Needs a recovery design first.
- **Storage redesign for multi-user cloud.** Whole-file encryption (one encrypted SQLite file per user, held in memory
  while open, rewritten on each change) suits a laptop pilot of a few users with up to a few thousand items each. A
  cloud service with many users needs a real database with encryption (encrypted volumes or column encryption, key
  management service, backups, concurrent access from several app servers).

## Not yet done (planned, not gaps in what exists)

- S5 is done (22 Nov). Testers only with accounts made by the owner, after they accept the consent note.
- S6 is done: chat UI; held-out 1 run once at `s6-final` (19/30). S6b fixes: above. S7: planned (`chirii/PLAN.md`).
- GPU jobs (owner): the benchmark job and the 7B diagnostic.
