"""The mind's first run: start the journal from what Somni already knows happened.

A new journal is empty, so the mind would have nothing to think about, look back on or predict from
for days. Somni already keeps two records of the past: the episode log (every conversation) and the
tool lessons (every tool turn, with its outcome checked and any correction). On the first run, the
last BACKFILL_DAYS of both become journal events with their original times:
  request    what the user asked                                 (user)
  tool       a tool turn that worked (checked or not)             (tool)
  tool-failed a tool turn that failed                             (tool, a failure)
  corrected  the user had to correct Somni                        (user, a failure)
Old events have faded urgency (attention.py), so they inform look-backs, drives and predictions
without each demanding a thought. Runs once (a marker file); nothing is written anywhere else.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path

from .journal import Event, Journal

log = logging.getLogger(__name__)

BACKFILL_DAYS = 30
MARKER = "backfilled"


def _ts(text: str) -> float | None:
    try:
        return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M"))
    except (TypeError, ValueError):
        return None


def backfill(journal: Journal, memory_db: Path, lessons: Path) -> int:
    marker = journal.path.parent / MARKER
    if marker.exists():
        return 0
    since = journal.clock() - BACKFILL_DAYS * 86400
    events: list[Event] = []
    seen_requests: set[tuple[str, int]] = set()
    if lessons.exists():
        for line in lessons.read_text(encoding="utf-8").splitlines():
            try:
                lesson = json.loads(line)
            except ValueError:
                continue
            ts = _ts(lesson.get("time", ""))
            if ts is None or ts < since:
                continue
            request = str(lesson.get("request", "")).strip()
            if request:
                events.append(Event("request", "", request, "user", ts=ts))
                seen_requests.add((request.lower(), int(ts // 600)))
            tools = [s.get("name", "") for s in lesson.get("steps", []) if s.get("role") == "tool"]
            outcome = str(lesson.get("outcome", ""))
            if tools:
                failed = outcome == "failed"
                # Only what the tools did and how it ended. Somni's own reply is not a tool finding (its
                # wrong "the WiZ lights are not connected" read as fact to the mind, 2026-11-22).
                events.append(Event("tool-failed" if failed else "tool", ",".join(dict.fromkeys(tools))[:80],
                                    f"'{request}': {', '.join(tools)} -> {outcome}", "tool", failure=failed, ts=ts + 1))
            for c in lesson.get("corrected", [])[:2]:
                what = c.get("kind", "corrected") if isinstance(c, dict) else "corrected"
                wrong = str(c.get("wrong", ""))[:200] if isinstance(c, dict) else str(c)[:200]
                events.append(Event("corrected", "", f"'{request}': Somni was corrected ({what}); Somni had "
                                    f"wrongly said: {wrong}", "self", failure=True, ts=ts + 2))
    if memory_db.exists():
        db = sqlite3.connect(Path(memory_db).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT created_at, transcript FROM episodes "
                              "WHERE kind='conversation' AND created_at >= ?",
                              (since,)).fetchall()
        except sqlite3.Error:
            rows = []
        finally:
            db.close()
        for created, transcript in rows:
            try:
                turns = json.loads(transcript)
            except ValueError:
                continue
            asked = [t for t in turns if t.get("role") == "user"]
            for i, t in enumerate(asked):
                text = str(t.get("content", "")).strip()
                ts = float(created) + 30 * i
                if text and not any((text.lower(), b) in seen_requests for b in (int(ts // 600) - 1, int(ts // 600),
                                                                                    int(ts // 600) + 1)):
                    events.append(Event("request", "", text, "user", ts=ts))
    events.sort(key=lambda e: e.ts)
    for e in events:
        journal.add_event(e)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"{len(events)} events from the last {BACKFILL_DAYS} days\n", encoding="utf-8")
    log.info("the mind's journal starts with %d past events", len(events))
    return len(events)
