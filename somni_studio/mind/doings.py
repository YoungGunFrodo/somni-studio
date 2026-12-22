"""What Somni did, as memories of its own (2026-12-08).

A night of its own work (a Phaser game, a Narrat test of Maple Hollow, a finished animation) lived only in the
thought journal, which chat never searches: the next morning it told the user "I haven't built anything for Maple
Hollow yet". Its own doings now become memories, like a person remembers what they did yesterday:

  * each goal it set itself: when, and how it stands (done, with what it said when it finished; parked; given up)
  * each file in its own folder that changed: what it is and which goal it was for

One memory per goal and per file (keys somni/did/goal/<id>, somni/did/file/<path>), replaced when it changes, so
recall finds the latest. These are facts (the journal and the folder show them), recorded as "verified".
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

STATE = "doings.json"            # in the mind folder: when the last digest ran
SKIP_DIRS = {".runs", "__pycache__", "node_modules", ".git"}
MAX_FILES = 40


def _day(ts: float) -> str:
    return time.strftime("%a %b %d", time.localtime(ts)).replace(" 0", " ")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "x"


def goal_doings(goals: list, since: float, done_texts: dict) -> list[tuple[str, str]]:
    """(key, sentence) for each goal created or changed since `since`. done_texts: goal id -> what it said at the end."""
    out = []
    for g in goals:
        if max(g.created, g.updated) <= since or g.status == "vetoed":
            continue
        start = f"On {_day(g.created)} I set myself the goal \"{g.text}\""
        if g.status == "done":
            said = done_texts.get(g.id, "")
            text = f"{start}; I finished it on {_day(g.updated)}" + (f": {said}" if said else ".")
        elif g.status == "active":
            text = f"{start}; I am still working on it ({len(g.progress)} steps so far)."
        elif g.status == "parked":
            text = f"{start}; I paused it on {_day(g.updated)}."
        else:
            text = f"{start}; I stopped working on it on {_day(g.updated)}."
        out.append((f"somni/did/goal/{g.id}", text[:600]))
    return out


def file_doings(folder: Path, since: float, goal_of: dict) -> list[tuple[str, str]]:
    """(key, sentence) for each file in its folder changed since `since`. goal_of: path -> the goal it was for."""
    out = []
    if not folder.is_dir():
        return out
    for f in sorted(folder.rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if len(out) >= MAX_FILES:
            break
        rel = f.relative_to(folder)
        if not f.is_file() or set(rel.parts[:-1]) & SKIP_DIRS or f.stat().st_mtime <= since:
            continue
        path = rel.as_posix()
        goal = goal_of.get(path)
        text = (f"I made the file {path} in my own folder (workspace); last changed {_day(f.stat().st_mtime)}, "
                f"{f.stat().st_size} bytes" + (f", for my goal \"{goal}\"." if goal else ", in my free time."))
        out.append((f"somni/did/file/{_slug(path)}", text))
    return out


def files_by_goal(thoughts: list, goals: dict) -> dict:
    """path -> goal text, from its own file_write steps (newest first wins)."""
    out = {}
    for t in thoughts:
        m = re.match(r"file_write\s+(\{.*)", str(t.text or ""), flags=re.S)
        if not m or not str(t.focus or "").startswith("goal:") or str(t.reason or "").startswith("failed"):
            continue
        try:
            path = str(json.loads(m.group(1)).get("path") or "")
        except ValueError:
            path = (re.search(r'"path"\s*:\s*"([^"]+)"', m.group(1)) or [None, ""])[1]
        g = goals.get(str(t.focus)[5:])
        if path and g is not None:
            out.setdefault(path.replace("\\", "/"), g.text)
    return out


def digest(journal, goal_book, folder: Path, state_path: Path, save, now: float | None = None) -> int:
    """Save what it did since the last digest. save(key, sentence, sources) -> bool. Returns how many were saved."""
    now = now or time.time()
    try:
        since = float(json.loads(state_path.read_text(encoding="utf-8")).get("since", 0.0))
    except (OSError, ValueError):
        since = now - 7 * 86400                       # the first digest looks back a week
    goals = goal_book.all()
    by_id = {g.id: g for g in goals}
    thoughts = journal.kept_since(since)               # newest first
    done = {}
    for t in thoughts:
        if t.intent == "done" and str(t.focus or "").startswith("goal:"):
            done.setdefault(str(t.focus)[5:], str(t.text)[:400])
    saved = 0
    for key, text in (goal_doings(goals, since, done)
                      + file_doings(folder, since, files_by_goal(thoughts, by_id))):
        saved += bool(save(key, text, ["mind:doings"]))
    state_path.write_text(json.dumps({"since": now}), encoding="utf-8")
    return saved
