"""
One user's memory: a SQLite database in a folder that belongs to that user alone, stored encrypted (S5).

- SQLite is the source of truth: every item, its dates and amounts, a history of every change, and (S5) one search
  vector per item. While the app runs it lives in memory; on disk it exists only as one encrypted file,
  `memory.enc` (AES-256-GCM, a key per user; see vault.py). Every change is written back at once, atomically.
- FAISS is an in-memory search index built from the stored vectors when the store opens. It is never written to disk.
- A plaintext database from before S5 (`memory.db`, `index.faiss`) is encrypted on first opening, and the plaintext
  files are then deleted.
- The folder name is a keyed hash of the user id, so file names don't reveal who the user is, and one user's data can
  never be read through another user's store.
- delete_all() removes the whole folder: every row, every vector and the history.

Updates ("I paid the water bill", "the dentist moved to 11 December") are linked to the earlier item they change. If
no earlier item clearly matches, the update is kept as unlinked rather than guessed, so the app can ask the user.
"""

import hashlib
import hmac
import json
import re
import shutil
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import faiss
import numpy as np

from chirii.app.formatting import make_title, understood
from chirii.app.logging_setup import log_event
from chirii.app.memory.embeddings import Embedder
from chirii.app.memory.extract import WEEKDAYS, Item, extract
from chirii.app.memory.vault import Vault

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,
    text          TEXT NOT NULL,
    title         TEXT,
    said_on       TEXT NOT NULL,
    date          TEXT,
    end_date      TEXT,
    time          TEXT,
    end_time      TEXT,
    amount        INTEGER,
    paid_amount   INTEGER NOT NULL DEFAULT 0,
    day_of_month  INTEGER,
    weekdays      TEXT NOT NULL DEFAULT '[]',
    dose_times    TEXT NOT NULL DEFAULT '[]',
    other_dates   TEXT NOT NULL DEFAULT '[]',
    other_times   TEXT NOT NULL DEFAULT '[]',
    other_amounts TEXT NOT NULL DEFAULT '[]',
    status        TEXT NOT NULL DEFAULT 'active',
    every_day     INTEGER NOT NULL DEFAULT 0,
    action        TEXT,
    source        TEXT NOT NULL DEFAULT 'rules',
    needs_review  INTEGER NOT NULL DEFAULT 0,
    confirmed     INTEGER NOT NULL DEFAULT 0,
    applies_to    INTEGER REFERENCES items(id) ON DELETE SET NULL,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS changes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id     INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    update_id   INTEGER REFERENCES items(id) ON DELETE CASCADE,
    field       TEXT NOT NULL,
    old_value   TEXT,
    new_value   TEXT,
    changed_on  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors (
    item_id     INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL
);
"""
LIST_FIELDS = ("weekdays", "dose_times", "other_dates", "other_times", "other_amounts")
# Columns added after S2; databases made before them get the columns on opening
ADDED_COLUMNS = {"title": "TEXT", "confirmed": "INTEGER NOT NULL DEFAULT 0", "every_day": "INTEGER NOT NULL DEFAULT 0"}  # every_day: S7
EDITABLE = ("kind", "title", "date", "end_date", "time", "amount", "day_of_month", "weekdays")
KINDS = ("bill", "appointment", "task", "medicine", "routine", "important_date", "exam", "travel", "shift", "income",
         "receivable", "note")
ITEM_FIELDS = ("kind", "text", "said_on", "date", "end_date", "time", "end_time", "amount", "day_of_month", *LIST_FIELDS, "action",
               "every_day", "source", "needs_review")

# Words that say nothing about which item an update refers to
STOP_WORDS = set("""
a an the i me my we our you your he she her his it its they them their this that these those is am are was were be been
has have had do does did will would can could should must to of in on at by for from with and or not no now same time
today yesterday tomorrow still rest just also again correction moved postponed rescheduled extended preponed shifted
changed cancelled canceled called off paid pay already new instead to till until next this
january february march april may june july august september october november december jan feb mar apr jun jul aug sep
sept oct nov dec am pm rs inr rupees lakh
""".split())
SYNONYMS = {"dr": "doctor", "doctors": "doctor", "check": "checkup", "deliver": "delivery", "delivered": "delivery",
            "owes": "owe", "fees": "fee", "bills": "bill",
            # S6b: common short forms people use for something they saved in full
            "physio": "physiotherapy", "appt": "appointment", "bday": "birthday", "eb": "electricity", "bijli": "electricity",
            "sem": "semester", "prof": "professor", "maths": "math", "doc": "doctor"}


def same_word(a: str, b: str) -> bool:
    """S6b: two keywords name the same thing: equal, or one is the start of the other and at least 6 letters long
    ("physio" and "physiotherapy", "tuition" and "tuitions"), so "train" never matches "training"."""
    return a == b or (min(len(a), len(b)) >= 6 and (a.startswith(b) or b.startswith(a)))


def shared_words(a: set, b: set) -> set:
    """The words of a that some word of b names (same_word)."""
    return {w for w in a if any(same_word(w, v) for v in b)}
# Words shared by many items. Sharing only these is not enough when the update names something more specific
# ("I paid the gas bill" must not mark the water bill paid).
GENERIC_WORDS = {"bill", "fee", "appointment", "meeting", "payment", "due", "emi", "date", "deadline", "visit"}
LINK_MIN_SCORE = 0.30
LINK_MIN_MARGIN = 0.05


def keywords(text: str) -> set:
    text = text.lower().replace("check-up", "checkup").replace("’", "'")
    words = re.findall(r"[a-z]+", re.sub(r"'s\b", "", text))
    out = set()
    for word in words:
        if len(word) < 2 or word in STOP_WORDS:
            continue
        word = SYNONYMS.get(word, word)
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.add(word)
    return out


def over_payment(update: Item, target: Dict[str, Any]) -> bool:
    """S7b: a part payment ("part_paid", the S7 reader's action) of more than the item still owes. Paying exactly what
    is left is a full payment and is applied."""
    remaining = target.get("remaining")
    return (update.action == "part_paid" and update.amount is not None and remaining is not None
            and update.amount > remaining)


def validate_field(name: str, value: Any) -> Any:
    """Checks one user-edited value; returns it cleaned, or raises ValueError."""
    if value in ("", None):
        if name in ("kind", "title"):
            raise ValueError(name)
        return [] if name == "weekdays" else None
    try:
        if name == "kind":
            if value not in KINDS:
                raise ValueError
            return value
        if name == "title":
            value = str(value).strip()
            if not 0 < len(value) <= 100:
                raise ValueError
            return value
        if name in ("date", "end_date"):
            return date.fromisoformat(str(value)).isoformat()
        if name == "time":
            hour, minute = (int(x) for x in str(value).split(":"))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError
            return f"{hour:02d}:{minute:02d}"
        if name == "amount":
            amount = int(value)
            if amount < 0:
                raise ValueError
            return amount
        if name == "day_of_month":
            day = int(value)
            if not 1 <= day <= 31:
                raise ValueError
            return day
        if name == "weekdays":
            days = [str(d).capitalize() for d in value]
            if any(d not in WEEKDAYS for d in days):
                raise ValueError
            return [d for d in WEEKDAYS if d in days]
    except (TypeError, ValueError):
        raise ValueError(name) from None
    raise ValueError(name)


def user_folder_name(user_id: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), f"user:{user_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]


class _Open:
    """One user's open database and search index, shared by every MemoryStore object for that user in this process
    (so two objects never hold different copies), guarded by the user's lock."""

    def __init__(self, db: sqlite3.Connection, index: faiss.Index):
        self.db, self.index = db, index


_open: Dict[str, _Open] = {}
_open_guard = threading.Lock()


class MemoryStore:

    def __init__(self, root: Path, user_id: str, secret: str, embedder: Embedder,
                 extractor: Optional[Callable[[str, date], Item]] = None, data_key: Optional[str] = None):
        """data_key is CHIRII_DATA_KEY. Tests and eval runs may leave it out; their files are then encrypted with a
        key derived from `secret`, never stored in plaintext."""
        self.user_id = user_id
        self.embedder = embedder
        self.extractor = extractor or extract  # rules only, unless a hybrid extractor is given
        self.dir = Path(root) / "users" / user_folder_name(user_id, secret)
        self.db_path = self.dir / "memory.db"          # plaintext, before S5 only: migrated, then deleted
        self.index_path = self.dir / "index.faiss"     # plaintext, before S5 only: deleted
        self.vault = Vault(self.dir, data_key or secret)
        self._lock = self.vault.lock
        with self._lock:
            key = str(self.vault.path.absolute())
            with _open_guard:
                shared = _open.get(key)
            if shared is None or not self.dir.exists():
                shared = self._open_shared()
                with _open_guard:
                    _open[key] = shared
            self._shared = shared

    # ------------------------------------------------------------------ storage helpers

    def _open_shared(self) -> _Open:
        self.dir.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(":memory:", check_same_thread=False)
        data = self.vault.read()                       # raises DataError for a wrong key or a changed file
        migrated = False
        if data is not None:
            db.deserialize(data)
        elif self.db_path.exists():
            with closing(sqlite3.connect(self.db_path)) as old:
                old.backup(db)
            migrated = True
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            db.executescript(SCHEMA)
            present = {row[1] for row in db.execute("PRAGMA table_info(items)")}
            added = [name for name in ADDED_COLUMNS if name not in present]
            for name in added:
                db.execute(f"ALTER TABLE items ADD COLUMN {name} {ADDED_COLUMNS[name]}")
        shared = _Open(db, faiss.IndexIDMap2(faiss.IndexFlatIP(self.embedder.dim)))
        rows = db.execute("SELECT item_id, vector FROM vectors ORDER BY item_id").fetchall()
        missing = db.execute("SELECT id, text FROM items WHERE id NOT IN (SELECT item_id FROM vectors) ORDER BY id").fetchall()
        if rows:
            shared.index.add_with_ids(np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows]),
                                      np.array([r["item_id"] for r in rows], dtype=np.int64))
        if missing:                                    # a migrated database: vectors were in index.faiss
            vectors = self.embedder.embed([r["text"] for r in missing])
            with db:
                db.executemany("INSERT INTO vectors (item_id, vector) VALUES (?, ?)",
                               [(r["id"], v.astype(np.float32).tobytes()) for r, v in zip(missing, vectors)])
            shared.index.add_with_ids(vectors, np.array([r["id"] for r in missing], dtype=np.int64))
        if data is None or migrated or missing or added:   # only when opening changed something
            self.vault.write(db.serialize())
        if migrated:
            for old in (self.db_path, self.index_path, self.db_path.with_name("memory.db-journal")):
                if old.exists():
                    old.unlink()
            log_event("memory_encrypted", user=self.user_id, item_count=len(missing), stage="S5")
        elif self.index_path.exists():
            self.index_path.unlink()
        return shared

    @property
    def index(self) -> faiss.Index:
        return self._shared.index

    @index.setter
    def index(self, value: faiss.Index) -> None:
        self._shared.index = value

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One change: a transaction on the in-memory database, then the encrypted file is rewritten atomically."""
        with self._lock:
            db = self._shared.db
            with db:
                yield db
            try:
                self.vault.write(db.serialize())
            except BaseException:
                # the change never reached the disk: go back to the last good file, so memory and disk agree
                self._shared.db.close()
                with _open_guard:
                    _open.pop(str(self.vault.path.absolute()), None)
                self._shared = self._open_shared()
                with _open_guard:
                    _open[str(self.vault.path.absolute())] = self._shared
                raise

    def _query(self, sql: str, args: Tuple = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._shared.db.execute(sql, args).fetchall()

    def _index_add(self, item_id: int, text: str) -> None:
        vector = self.embedder.embed([text])
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO vectors (item_id, vector) VALUES (?, ?)", (item_id, vector[0].astype(np.float32).tobytes()))
            self.index.add_with_ids(vector, np.array([item_id], dtype=np.int64))

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        for name in LIST_FIELDS:
            item[name] = json.loads(item[name])
        item["needs_review"] = bool(item["needs_review"])
        item["every_day"] = bool(item.get("every_day"))
        if item["amount"] is not None:
            item["remaining"] = item["amount"] - item["paid_amount"]
        return item

    # ------------------------------------------------------------------ adding

    def add(self, text: str, said_on: date) -> Dict[str, Any]:
        """Stores one sentence. Returns the stored item, and for an update, which item it changed and how."""
        started = time.perf_counter()
        parsed = self.extractor(text, said_on)
        now = datetime.now().isoformat(timespec="seconds")
        values = {name: getattr(parsed, name) for name in ITEM_FIELDS}
        for name in LIST_FIELDS:
            values[name] = json.dumps(values[name])
        values["status"] = "active"
        values["title"] = make_title(text)
        with self._write() as db:
            cursor = db.execute(
                f"INSERT INTO items ({', '.join(values)}, created_at, updated_at) VALUES ({', '.join('?' * len(values))}, ?, ?)",
                (*values.values(), now, now))
            item_id = cursor.lastrowid
        self._index_add(item_id, text)

        result: Dict[str, Any] = {"item": self.get(item_id), "linked_to": None, "changes": []}
        if parsed.kind == "update":
            target, candidates = self.find_update_target(parsed, exclude=item_id)
            result["candidates"] = candidates
            if target is None:
                self._set_status(item_id, "unlinked")
            elif over_payment(parsed, target):
                # S7b: a part payment bigger than what is still owed is not applied (it would mark the item paid);
                # it is kept unlinked and the card asks the person to check
                self._set_status(item_id, "unlinked")
                with self._write() as db:
                    db.execute("UPDATE items SET needs_review = 1 WHERE id = ?", (item_id,))
            else:
                result["linked_to"] = target["id"]
                result["changes"] = self._apply_update(item_id, parsed, target)
                self._set_status(item_id, "applied", applies_to=target["id"])
            result["item"] = self.get(item_id)
        target = self.get(result["linked_to"]) if result["linked_to"] else None
        result["understood"] = understood(result["item"], result["changes"], target)
        log_event("memory_added", user=self.user_id, item_type=parsed.kind, stage="S2",
                  duration_ms=round((time.perf_counter() - started) * 1000))
        return result

    # ------------------------------------------------------------------ confirming and correcting

    def confirm(self, item_id: int) -> Optional[Dict[str, Any]]:
        """The user says Chirii read this item right."""
        with self._write() as db:
            if not db.execute("UPDATE items SET confirmed = 1, needs_review = 0, updated_at = ? WHERE id = ?",
                              (datetime.now().isoformat(timespec="seconds"), item_id)).rowcount:
                return None
        log_event("memory_confirmed", user=self.user_id, stage="slice")
        return self.get(item_id)

    def edit(self, item_id: int, fields: Dict[str, Any], today: date) -> Dict[str, Any]:
        """The user corrects how Chirii read an item. Every value is checked, every change is kept in the history,
        and the item counts as confirmed. Raises ValueError naming the first bad field."""
        item = self.get(item_id)
        if item is None:
            raise KeyError(item_id)
        clean = {name: validate_field(name, value) for name, value in fields.items() if name in EDITABLE}
        changed = {name: value for name, value in clean.items() if value != item.get(name)}
        stored = {name: json.dumps(value) if name == "weekdays" else value for name, value in changed.items()}
        with self._write() as db:
            sets = "".join(f"{name} = ?, " for name in stored)
            db.execute(f"UPDATE items SET {sets}confirmed = 1, needs_review = 0, updated_at = ? WHERE id = ?",
                       (*stored.values(), datetime.now().isoformat(timespec="seconds"), item_id))
            db.executemany("INSERT INTO changes (item_id, update_id, field, old_value, new_value, changed_on) VALUES (?, NULL, ?, ?, ?, ?)",
                           [(item_id, name, None if item.get(name) is None else str(item.get(name)), str(value), today.isoformat())
                            for name, value in changed.items()])
        log_event("memory_edited", user=self.user_id, item_count=len(changed), stage="slice")
        return self.get(item_id)

    def _set_status(self, item_id: int, status: str, applies_to: Optional[int] = None) -> None:
        with self._write() as db:
            db.execute("UPDATE items SET status = ?, applies_to = COALESCE(?, applies_to), updated_at = ? WHERE id = ?",
                       (status, applies_to, datetime.now().isoformat(timespec="seconds"), item_id))

    # ------------------------------------------------------------------ updates

    def find_update_target(self, update: Item, exclude: int) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """The earlier item an update refers to, or None if no item clearly matches. Scored by shared key words, with
        meaning-similarity as a smaller second signal."""
        candidates = [item for item in self.items() if item["id"] != exclude and item["kind"] != "update"]
        if update.action in ("paid", "part_paid"):
            candidates = [c for c in candidates if c["amount"] is not None]
        elif update.action in ("moved", "changed"):   # changed, part_paid: S7 reader actions
            candidates = [c for c in candidates if c["date"] or c["time"] or c["day_of_month"]
                          or (update.amount is not None and c["amount"] is not None)]
        if not candidates:
            return None, []
        update_words = keywords(update.text)
        specific = update_words - GENERIC_WORDS
        query = self.embedder.embed([update.text])[0]
        vectors = self.embedder.embed([c["text"] for c in candidates])
        scored = []
        for item, vector in zip(candidates, vectors):
            item_words = keywords(item["text"])
            overlap = len(shared_words(update_words, item_words)) / max(1, len(update_words))
            if specific and not shared_words(specific, item_words):
                overlap = 0.0  # it names something this item doesn't mention
            scored.append({"id": item["id"], "overlap": round(overlap, 3), "similarity": round(float(vector @ query), 3),
                           "score": round(overlap + 0.25 * float(vector @ query), 3)})
        scored.sort(key=lambda s: s["score"], reverse=True)
        best = scored[0]
        margin = best["score"] - (scored[1]["score"] if len(scored) > 1 else 0.0)
        if best["overlap"] == 0 or best["score"] < LINK_MIN_SCORE or margin < LINK_MIN_MARGIN:
            return None, scored[:3]
        return self.get(best["id"]), scored[:3]

    def _apply_update(self, update_id: int, update: Item, target: Dict[str, Any]) -> List[Dict[str, Any]]:
        changes: List[Tuple[str, Any, Any]] = []
        new_values: Dict[str, Any] = {}
        if update.action in ("paid", "part_paid"):
            remaining = target.get("remaining")
            if update.amount is not None and remaining is not None and update.amount < remaining:
                new_values["paid_amount"] = target["paid_amount"] + update.amount
            else:
                new_values["status"] = "paid"
        elif update.action == "cancelled":
            new_values["status"] = "cancelled"
        elif update.action == "done":  # S4d: "cleared their dues today" pays a debt; "returned the book today" finishes a task
            new_values["status"] = "paid" if target.get("amount") is not None else "done"
        else:
            if update.date and update.date != target["date"]:
                new_values["date"] = update.date
                if update.end_date:  # S4d: a new range replaces the old one ("moved to 4 to 5 April")
                    new_values["end_date"] = update.end_date
                elif target["end_date"] and target["date"]:
                    shift = date.fromisoformat(update.date) - date.fromisoformat(target["date"])
                    new_values["end_date"] = (date.fromisoformat(target["end_date"]) + shift).isoformat()
            if update.time and not update.keep_time and update.time != target["time"]:
                new_values["time"] = update.time
            if update.day_of_month and update.day_of_month != target["day_of_month"]:
                new_values["day_of_month"] = update.day_of_month
            # S6c: a new amount ("now ₹25,900") replaces the old one
            if update.amount is not None and target.get("amount") is not None and update.amount != target["amount"]:
                new_values["amount"] = update.amount
        for name, value in new_values.items():
            changes.append((name, target.get(name), value))
        if not changes:
            return []
        with self._write() as db:
            sets = ", ".join(f"{name} = ?" for name in new_values)
            db.execute(f"UPDATE items SET {sets}, updated_at = ? WHERE id = ?",
                       (*new_values.values(), datetime.now().isoformat(timespec="seconds"), target["id"]))
            db.executemany("INSERT INTO changes (item_id, update_id, field, old_value, new_value, changed_on) VALUES (?, ?, ?, ?, ?, ?)",
                           [(target["id"], update_id, name, None if old is None else str(old), str(new), update.said_on)
                            for name, old, new in changes])
        return [{"field": name, "old": old, "new": new} for name, old, new in changes]

    # ------------------------------------------------------------------ reading

    def get(self, item_id: int) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM items WHERE id = ?", (item_id,))
        return self._row_to_dict(rows[0]) if rows else None

    def items(self, include_updates: bool = True) -> List[Dict[str, Any]]:
        rows = self._query("SELECT * FROM items ORDER BY id")
        items = [self._row_to_dict(r) for r in rows]
        return items if include_updates else [i for i in items if i["kind"] != "update"]

    def history(self, item_id: int) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._query("SELECT field, old_value, new_value, changed_on, update_id FROM changes WHERE item_id = ? ORDER BY id", (item_id,))]

    def occurrences(self, item: Dict[str, Any], start: date, end: date) -> Iterator[date]:
        """Every day in [start, end] the item falls on: its date or date range, extra dates, monthly day, weekly days,
        or every day for medicines without a date."""
        days = [start + timedelta(days=k) for k in range((end - start).days + 1)]
        if item["date"]:
            first = date.fromisoformat(item["date"])
            last = date.fromisoformat(item["end_date"]) if item["end_date"] else first
            yield from (d for d in days if first <= d <= last)
        for other in item["other_dates"]:
            d = date.fromisoformat(other)
            if start <= d <= end:
                yield d
        if item["day_of_month"]:
            yield from (d for d in days if d.day == item["day_of_month"])
        if item["weekdays"]:
            wanted = {WEEKDAYS.index(w) for w in item["weekdays"]}
            yield from (d for d in days if d.weekday() in wanted)
        if (item["kind"] == "medicine" or item.get("every_day")) and not item["date"]:   # every_day: S7
            yield from days

    def agenda(self, start: date, end: date, statuses: Tuple[str, ...] = ("active",)) -> List[Dict[str, Any]]:
        """Everything that falls between start and end (inclusive), one entry per day, sorted by day and time."""
        entries = []
        for item in self.items(include_updates=False):
            if item["status"] not in statuses:
                continue
            for day in sorted(set(self.occurrences(item, start, end))):
                entries.append({"day": day.isoformat(), "time": item["time"], "item": item})
        entries.sort(key=lambda e: (e["day"], e["time"] or "99:99"))
        return entries

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Items closest in meaning to the query, with shared words as a small extra signal. Updates that were
        applied are left out (their item already shows the change); unlinked updates are included."""
        started = time.perf_counter()
        if self.index.ntotal == 0:
            return []
        vector = self.embedder.embed([query])
        scores, ids = self.index.search(vector, self.index.ntotal)
        query_words = keywords(query)
        results = []
        for score, item_id in zip(scores[0], ids[0]):
            item = self.get(int(item_id)) if item_id >= 0 else None
            if item is None or (item["kind"] == "update" and item["status"] == "applied"):
                continue
            overlap = len(query_words & keywords(item["text"])) / max(1, len(query_words))
            results.append({"item": item, "similarity": round(float(score), 3), "score": round(float(score) + 0.3 * overlap, 3)})
        results.sort(key=lambda r: r["score"], reverse=True)
        log_event("memory_search", user=self.user_id, result_count=min(k, len(results)), stage="S2",
                  duration_ms=round((time.perf_counter() - started) * 1000))
        return results[:k]

    # ------------------------------------------------------------------ deleting

    def delete_item(self, item_id: int) -> bool:
        with self._write() as db:                      # its vector row goes with it (ON DELETE CASCADE)
            deleted = db.execute("DELETE FROM items WHERE id = ?", (item_id,)).rowcount
            if deleted:
                self.index.remove_ids(np.array([item_id], dtype=np.int64))
        return bool(deleted)

    def delete_all(self) -> Dict[str, int]:
        """'Delete all my data': removes every row, every vector and the history, by removing the user's folder
        (the encrypted file and anything else in it) and closing the copy held in memory."""
        with self._lock:
            counts = {"items": len(self.items()), "vectors": int(self.index.ntotal)}
            self.index.reset()
            self._shared.db.close()
            with _open_guard:
                _open.pop(str(self.vault.path.absolute()), None)
            shutil.rmtree(self.dir)
        log_event("memory_deleted_all", user=self.user_id, item_count=counts["items"], stage="S2")
        return counts

    # ------------------------------------------------------------------ index upkeep

    def index_ids(self) -> set:
        if self.index.ntotal == 0:
            return set()
        return set(int(i) for i in faiss.vector_to_array(self.index.id_map))

    def is_consistent(self) -> bool:
        """Every item has exactly one vector and every vector has an item."""
        return self.index_ids() == {item["id"] for item in self.items()} and self.index.ntotal == len(self.items())

    def rebuild_index(self) -> int:
        """Rebuilds the search index from SQLite, e.g. after changing the embedding model."""
        items = self.items()
        vectors = self.embedder.embed([i["text"] for i in items]) if items else np.zeros((0, self.embedder.dim), dtype=np.float32)
        with self._write() as db:
            db.execute("DELETE FROM vectors")
            db.executemany("INSERT INTO vectors (item_id, vector) VALUES (?, ?)",
                           [(i["id"], v.astype(np.float32).tobytes()) for i, v in zip(items, vectors)])
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.embedder.dim))
            if items:
                self.index.add_with_ids(vectors, np.array([i["id"] for i in items], dtype=np.int64))
        return int(self.index.ntotal)
