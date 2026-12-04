"""The value ledger: how useful the mind has been, from signals the mind cannot write (design 11).

It lives in Studio's data folder (data/mind/ledger.db), not in the home's mind folder, and only
Studio's code and the user's actions add to it: a rating, a reply to a remark, an approved or
declined proposal, a fix checked by code, a prediction that came true. The weight of each signal is
fixed here, in code (design review R9): the mind can read the ledger, never change how it scores.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

# signal -> value. Fixed: changing these is a change to the charter, by the user.
SIGNALS: dict[str, float] = {
    "rated_useful": 1.0, "rated_interesting": 0.7, "rated_meh": -0.2, "rated_wrong": -1.0,
    "remark_liked": 1.0, "remark_disliked": -1.0, "remark_ignored": -0.1,
    "proposal_accepted": 1.0, "proposal_declined": -0.5,
    "action_done": 0.3, "action_failed": -0.5, "action_reverted": -1.0,
    "fix_verified": 0.6,            # only when the same check failed before (a check that cannot fail does not count)
    "prediction_hit": 0.5, "prediction_miss": -0.1,
    "conclusion_confirmed": 0.8, "conclusion_rejected": -1.0,
    "weekly_rating": 1.0,           # value is the user's 0..1 score times this
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    signal TEXT NOT NULL,
    value REAL NOT NULL,
    thought_id INTEGER,
    goal_id TEXT,
    drive TEXT,
    strategy TEXT,
    kind TEXT,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS signals_ts ON signals(ts);
"""


class Ledger:
    def __init__(self, path: Path, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        # Told of each signal after it is written (the workspace's reactions reader, docs/sentient-design.md 4).
        # They read; they cannot change a signal or its value.
        self.listeners: list = []

    @property
    def db(self) -> sqlite3.Connection:
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
            db.row_factory = sqlite3.Row
            db.executescript(SCHEMA)
            self._db = db
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def add(self, signal: str, *, scale: float = 1.0, thought_id: int | None = None, goal_id: str | None = None,
            drive: str | None = None, strategy: str | None = None, kind: str | None = None, note: str = "") -> float:
        if signal not in SIGNALS:
            raise ValueError(f"unknown signal {signal}")
        value = SIGNALS[signal] * max(0.0, min(1.0, scale))
        with self._lock:
            self.db.execute("INSERT INTO signals (ts, signal, value, thought_id, goal_id, drive, strategy, kind, note) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (self.clock(), signal, value, thought_id, goal_id, drive, strategy, kind, note[:300]))
            self.db.commit()
        for fn in list(self.listeners):
            try:
                fn(signal, {"thought_id": thought_id, "goal_id": goal_id, "drive": drive, "strategy": strategy,
                            "kind": kind, "note": note, "value": value})
            except Exception:
                logging.getLogger(__name__).exception("a ledger listener failed")
        return value

    def mean_by(self, column: str, since_days: float = 60) -> dict[str, tuple[float, int]]:
        """{drive|strategy|kind|goal_id: (mean value, count)} over recent signals."""
        if column not in ("drive", "strategy", "kind", "goal_id"):
            raise ValueError(column)
        with self._lock:
            rows = self.db.execute(f"SELECT {column} k, AVG(value) v, COUNT(*) n FROM signals "  # noqa: S608 - fixed set
                                   f"WHERE {column} IS NOT NULL AND ts >= ? GROUP BY {column}",
                                   (self.clock() - since_days * 86400,)).fetchall()
        return {r["k"]: (float(r["v"]), int(r["n"])) for r in rows}

    def summary(self, days: float = 7) -> dict:
        with self._lock:
            rows = self.db.execute("SELECT signal, COUNT(*) n, SUM(value) v FROM signals WHERE ts >= ? GROUP BY signal",
                                   (self.clock() - days * 86400,)).fetchall()
        by = {r["signal"]: {"count": int(r["n"]), "value": round(float(r["v"]), 2)} for r in rows}
        return {"days": days, "total": round(sum(x["value"] for x in by.values()), 2), "by_signal": by}

    def has(self, signal: str, **match) -> bool:
        cols = [k for k in match if k in ("thought_id", "goal_id", "kind", "note")]
        sql = "SELECT 1 FROM signals WHERE signal=?" + "".join(f" AND {c}=?" for c in cols)
        with self._lock:
            return self.db.execute(sql + " LIMIT 1", (signal, *[match[c] for c in cols])).fetchone() is not None
