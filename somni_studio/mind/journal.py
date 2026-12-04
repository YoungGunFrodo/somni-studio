"""The journal: the mind's own record of what it noticed and what it thought (docs/mind-design.md, 7).

Episodes are the record of conversations, and sleep forms memories from them. The journal is a
separate record, so the mind's musings never become episodes (adversarial review A2): sleep learns
from them only through rules built later, never by accident.

SQLite at <home>/mind/journal.db:
  events    what happened: a chat turn, a failed tool, a connection change, a sleep result
  thoughts  what the mind thought about it: the focus, the note it wrote (or why it dropped it),
            and the user's rating (the phase 1 exit test)

Every row carries provenance: user (said by the user), tool (a result Somni caused and code
checked), world (written by someone else: web pages, news, device names), self (the mind's own
output), system (Studio's own status: connections, sleep, GPU).
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

PROVENANCE = ("user", "tool", "world", "self", "system")
RATINGS = ("useful", "interesting", "meh", "wrong")
STATUSES = ("kept", "dropped", "repeat", "invalid", "stopped")
DETAIL_DAYS = 90                   # events older than this are deleted; thoughts are kept
MAX_TEXT = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    provenance TEXT NOT NULL,
    failure INTEGER NOT NULL DEFAULT 0,
    attention REAL NOT NULL DEFAULT 0,
    thought_id INTEGER
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind, subject);
CREATE TABLE IF NOT EXISTS thoughts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    focus TEXT NOT NULL,
    strategy TEXT NOT NULL,
    cites TEXT NOT NULL DEFAULT '[]',
    text TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    seconds REAL NOT NULL DEFAULT 0,
    rating TEXT,
    rated_ts REAL,
    intent TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS thoughts_ts ON thoughts(ts);
"""


@dataclass
class Event:
    kind: str
    subject: str = ""
    text: str = ""
    provenance: str = "system"
    failure: bool = False
    ts: float = 0.0                    # 0: now, by the journal's clock
    id: int | None = None
    attention: float = 0.0
    thought_id: int | None = None

    def to_wire(self) -> dict:
        return {"id": self.id, "ts": self.ts, "kind": self.kind, "subject": self.subject, "text": self.text,
                "provenance": self.provenance, "failure": self.failure, "attention": round(self.attention, 3),
                "thought_id": self.thought_id}


@dataclass
class Thought:
    focus: str                         # "event:<id>" or "look-back"
    strategy: str
    text: str
    status: str
    cites: list = field(default_factory=list)
    reason: str = ""
    seconds: float = 0.0
    ts: float = 0.0                    # 0: now, by the journal's clock
    id: int | None = None
    rating: str | None = None
    intent: str = ""                   # what it decided: note, goal, tell, investigate, act, ...

    def to_wire(self) -> dict:
        return {"id": self.id, "ts": self.ts, "focus": self.focus, "strategy": self.strategy, "text": self.text,
                "status": self.status, "cites": self.cites, "reason": self.reason, "intent": self.intent,
                "seconds": round(self.seconds, 1), "rating": self.rating}


def _clip(text: str) -> str:
    text = str(text or "").strip()
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1] + "…"


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 2}


class Journal:
    def __init__(self, path: Path, clock=time.time) -> None:
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        # Called with each event after it is written (the workspace's events center, docs/sentient-design.md).
        # They must be quick and must not raise; a failing one is logged and the event is still kept.
        self.listeners: list = []

    @property
    def db(self) -> sqlite3.Connection:
        """Opened on first use, not at construction: a <home>/mind folder made before the studio sets
        up a new home would make the home look in use, and first-run setup would skip it."""
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
            db.row_factory = sqlite3.Row
            db.executescript(SCHEMA)
            cols = {r[1] for r in db.execute("PRAGMA table_info(thoughts)")}
            if "intent" not in cols:                 # a phase 1 journal
                db.execute("ALTER TABLE thoughts ADD COLUMN intent TEXT NOT NULL DEFAULT ''")
            db.commit()
            self._db = db
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # ------------------------------------------------------------ events
    def add_event(self, event: Event) -> Event:
        if event.provenance not in PROVENANCE:
            raise ValueError(f"unknown provenance {event.provenance}")
        event.ts = event.ts or self.clock()
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO events (ts, kind, subject, text, provenance, failure, attention) VALUES (?,?,?,?,?,?,?)",
                (event.ts, event.kind, _clip(event.subject)[:200], _clip(event.text), event.provenance,
                 int(event.failure), event.attention))
            self.db.commit()
        event.id = cur.lastrowid
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:
                logging.getLogger(__name__).exception("a journal listener failed")
        return event

    def similar_recent(self, kind: str, subject: str, text: str, within_s: float) -> bool:
        """The same event was noted a moment ago (a sensor repeating itself): collapse it (review A7)."""
        with self._lock:
            row = self.db.execute("SELECT 1 FROM events WHERE kind=? AND subject=? AND text=? AND ts>=? LIMIT 1",
                                  (kind, subject[:200], _clip(text), self.clock() - within_s)).fetchone()
        return row is not None

    def last_text(self, kind: str, subject: str) -> str | None:
        with self._lock:
            row = self.db.execute("SELECT text FROM events WHERE kind=? AND subject=? ORDER BY ts DESC LIMIT 1",
                                  (kind, subject[:200])).fetchone()
        return row["text"] if row else None

    def count_like(self, kind: str, subject: str, since: float) -> int:
        with self._lock:
            return int(self.db.execute("SELECT COUNT(*) FROM events WHERE kind=? AND subject=? AND ts>=?",
                                       (kind, subject[:200], since)).fetchone()[0])

    def unthought(self, min_attention: float, limit: int = 20) -> list[Event]:
        """Events worth a thought that have not had one yet, most deserving first."""
        with self._lock:
            rows = self.db.execute("SELECT * FROM events WHERE thought_id IS NULL AND attention >= ? "
                                   "ORDER BY attention DESC, ts DESC LIMIT ?", (min_attention, limit)).fetchall()
        return [_event(r) for r in rows]

    def recent_events(self, limit: int = 30, since: float | None = None) -> list[Event]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM events WHERE ts >= ? ORDER BY ts DESC LIMIT ?",
                                   (since or 0, limit)).fetchall()
        return [_event(r) for r in rows]

    def event(self, event_id: int) -> Event | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        return _event(row) if row else None

    def mark_thought(self, event_ids: list[int], thought_id: int) -> None:
        with self._lock:
            self.db.executemany("UPDATE events SET thought_id=? WHERE id=? AND thought_id IS NULL",
                                [(thought_id, i) for i in event_ids])
            self.db.commit()

    # ------------------------------------------------------------ thoughts
    def add_thought(self, thought: Thought) -> Thought:
        if thought.status not in STATUSES:
            raise ValueError(f"unknown thought status {thought.status}")
        thought.ts = thought.ts or self.clock()
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO thoughts (ts, focus, strategy, cites, text, status, reason, seconds, intent) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (thought.ts, thought.focus, thought.strategy, json.dumps(thought.cites), _clip(thought.text),
                 thought.status, thought.reason[:300], thought.seconds, thought.intent))
            self.db.commit()
        thought.id = cur.lastrowid
        return thought

    def thought(self, thought_id: int) -> Thought | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM thoughts WHERE id=?", (thought_id,)).fetchone()
        return _thought(row) if row else None

    def set_text(self, event_id: int, text: str) -> None:
        """A happening's words, corrected (the user said the camera misread something)."""
        with self._lock:
            self.db.execute("UPDATE events SET text=? WHERE id=?", (_clip(text), event_id))
            self.db.commit()

    def update_thought(self, thought_id: int, reason: str) -> None:
        with self._lock:
            self.db.execute("UPDATE thoughts SET reason=? WHERE id=?", (reason[:300], thought_id))
            self.db.commit()

    def thoughts(self, limit: int = 50, status: str | None = None, before_id: int | None = None) -> list[Thought]:
        sql, args = "SELECT * FROM thoughts WHERE 1=1", []
        if status:
            sql, args = sql + " AND status=?", [*args, status]
        if before_id:
            sql, args = sql + " AND id<?", [*args, before_id]
        with self._lock:
            rows = self.db.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [_thought(r) for r in rows]

    def kept_since(self, since: float) -> list[Thought]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM thoughts WHERE status='kept' AND ts>=? ORDER BY ts DESC",
                                   (since,)).fetchall()
        return [_thought(r) for r in rows]

    def thoughts_since(self, since: float) -> int:
        with self._lock:
            return int(self.db.execute("SELECT COUNT(*) FROM thoughts WHERE ts>=? AND status!='stopped'",
                                       (since,)).fetchone()[0])

    def rate(self, thought_id: int, rating: str | None) -> bool:
        if rating is not None and rating not in RATINGS:
            raise ValueError(f"rating must be one of {', '.join(RATINGS)}")
        with self._lock:
            cur = self.db.execute("UPDATE thoughts SET rating=?, rated_ts=? WHERE id=?",
                                  (rating, self.clock() if rating else None, thought_id))
            self.db.commit()
        return cur.rowcount > 0

    def delete_thought(self, thought_id: int) -> bool:
        with self._lock:
            self.db.execute("UPDATE events SET thought_id=NULL WHERE thought_id=?", (thought_id,))
            cur = self.db.execute("DELETE FROM thoughts WHERE id=?", (thought_id,))
            self.db.commit()
        return cur.rowcount > 0

    def ratings(self) -> dict:
        with self._lock:
            rows = self.db.execute("SELECT rating, COUNT(*) n FROM thoughts WHERE rating IS NOT NULL "
                                   "GROUP BY rating").fetchall()
            kept = self.db.execute("SELECT COUNT(*) FROM thoughts WHERE status='kept'").fetchone()[0]
        out = {r["rating"]: r["n"] for r in rows}
        rated = sum(out.values())
        good = out.get("useful", 0) + out.get("interesting", 0)
        return {"kept": int(kept), "rated": rated, "by_rating": out,
                "useful_share": round(good / rated, 3) if rated else None}

    def prune(self) -> int:
        """Detail fades: events older than DETAIL_DAYS go; thoughts stay (they cite event ids only)."""
        with self._lock:
            cur = self.db.execute("DELETE FROM events WHERE ts < ?", (self.clock() - DETAIL_DAYS * 86400,))
            self.db.commit()
        return cur.rowcount


def _event(r: sqlite3.Row) -> Event:
    return Event(kind=r["kind"], subject=r["subject"], text=r["text"], provenance=r["provenance"],
                 failure=bool(r["failure"]), ts=r["ts"], id=r["id"], attention=r["attention"],
                 thought_id=r["thought_id"])


def _thought(r: sqlite3.Row) -> Thought:
    return Thought(focus=r["focus"], strategy=r["strategy"], text=r["text"], status=r["status"],
                   cites=json.loads(r["cites"] or "[]"), reason=r["reason"], seconds=r["seconds"], ts=r["ts"],
                   id=r["id"], rating=r["rating"], intent=r["intent"] if "intent" in r.keys() else "")  # noqa: SIM118
