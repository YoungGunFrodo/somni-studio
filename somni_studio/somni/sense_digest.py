"""What the senses saw today, as a digest memory formation can read. """
from __future__ import annotations

import json
import re
from pathlib import Path

from .night import mark


SENSE_LOG_LINES = 600                # a day's log is capped (a busy camera reports every few minutes)


DIGEST_MIN_ATTENTION = 0.3


DIGEST_WORDS = ("is at the camera", "a face not seen before", "at night", "safety matter", " times in the last ",
                "Episode ")              # mind/now.py: a stretch of what the user was doing


# The user at their own PC is not news, and what anyone wore is not a lasting fact: sleep 3 (2026-11-23) formed
# "The clothing color of the user is grey top" and "The arrival time of the user is 21:38" from the diary.
OTHER_PEOPLE = ("unnamed person", "a face not seen before", "safety matter", "at night")


LOOKS = re.compile(r",? with [a-z ]+ hair|,? in an? [a-z ]+ top|,? looking [a-z]+|,? with an? [a-z ]+(?= \(|$)")


def _diary_line(text: str) -> str:
    """A percept as a diary line, or "" when it is only the user being at their own PC or a passing look."""
    if text.startswith("Episode "):
        return text                               # mind/now.py: what the user was doing, a stretch at a time
    low = text.lower()
    mine = low.startswith("the user ") or (" with the user" in low and not any(w in low for w in OTHER_PEOPLE))
    if mine and not any(w in low for w in ("safety matter", "at night")):
        return ""
    return LOOKS.sub("", text).strip()


def sense_digest(store, home: Path, day: int = 0, clock=None) -> int | None:
    """What Somni's senses noticed since the last sleep, as one diary episode per day for memory formation, so
    events can become memories ("Sam was at the camera on Monday evening"). Only notable percepts: other people at
    the camera, safety and security rules, a device that kept changing; never Somni's own doing, never routine
    light changes, never the user simply being at their own PC, and never what anyone wore (_diary_line).
    A sense's report is not the user's word: memories from it are only "inferred"."""
    import sqlite3
    import time as _time
    db_path = home / "mind" / "journal.db"
    marker = home / "senses_digest.json"
    if not db_path.exists():
        return None
    try:
        since = json.loads(marker.read_text(encoding="utf-8")).get("until", 0.0) if marker.exists() else 0.0
    except (OSError, ValueError):
        since = 0.0
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT ts, text, attention FROM events WHERE kind='sense' AND ts > ? ORDER BY ts",
                           (since,)).fetchall()
    finally:
        con.close()
    try:
        sense_log(store, [(ts, text) for ts, text, _att in rows if "Somni's own command" not in text])
    except Exception as exc:                     # the log must never stop the diary or the sleep
        mark(phase="formation", state="senses-log-failed", reason=f"{type(exc).__name__}: {exc}")
    notable = [(ts, text) for ts, text, att in rows
               if "Somni's own command" not in text
               and (any(w in text for w in DIGEST_WORDS) or (att or 0) >= DIGEST_MIN_ATTENTION and "camera" in text)]
    if rows:
        marker.write_text(json.dumps({"until": rows[-1][0]}), encoding="utf-8")
    notable = [(ts, line) for ts, text in notable if (line := _diary_line(text))]
    if not notable:
        return 0
    by_day: dict[str, list] = {}
    for ts, text in notable:
        by_day.setdefault(_time.strftime("%A %d %B %Y", _time.localtime(ts)), []).append(
            f"- {_time.strftime('%H:%M', _time.localtime(ts))} {text}")
    for date, lines in by_day.items():
        store.log_episode("tool_call", [{"role": "tool", "content": f"What Somni's senses noticed on {date}:\n"
                                         + "\n".join(lines[:40])}], outcome="unknown", day=day)
    return len(by_day)


def sense_log(store, rows) -> int:
    """Everything the senses recorded, one memory file a day (the user, 2026-11-24: "senses should still keep a
    log of what it sees so it can be referenced if needed, but somni just makes memories about things deemed
    important"). A memory file is searched next to the memories at wake (cold storage), so "when was I last at
    my desk?" can be answered from it; it is marked formed at once, so it never becomes memories itself. The
    notable part becomes the diary above, which memory formation reads."""
    import time as _time
    by_day: dict[str, list] = {}
    for ts, text in rows:
        by_day.setdefault(_time.strftime("%A %d %B %Y", _time.localtime(ts)), []).append(
            f"- {_time.strftime('%H:%M', _time.localtime(ts))} {text}")
    for date, lines in by_day.items():
        eid = store.log_episode("tool_call", [{"role": "tool", "content": f"[document: senses log {date}]\n"
                                               f"Everything Somni's senses recorded on {date}:\n"
                                               + "\n".join(lines[:SENSE_LOG_LINES])}], outcome="unknown")
        store.mark_formed(eid, [])
    return len(by_day)
