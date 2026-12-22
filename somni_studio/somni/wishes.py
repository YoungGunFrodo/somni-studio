"""Things Somni wants to practise, chosen by itself (2026-12-04).

The user: its curiosity and wants should drive what it does in its free time, "if it ... gets curious if it can do
something or how to do something then in its free time it can research and practice like a person", in a sandbox,
never the real house. Somni already practises the day's real requests at night in a copy of the house
(scripts/nightly_practice.py: the copy, goals written by the teacher, several tries, the wins trained in the sleep).
A wish is one more request on that list, one it chose: "can I set the lights to a sunrise?", "what happens if I ask
for a device that is not there?". Nothing about what to practise comes from here; it only keeps the list.

<home>/practice/wishes.jsonl, one JSON object a line: {id, ts, request, why, status: wished|tried, result}.
How it went comes back as an experience in its journal (kind "practice"), like anything else that happens to it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

FILE = "wishes.jsonl"
MAX_PENDING = 10          # wishes waiting for a night at most
MAX_PER_DAY = 3           # new wishes a day at most (a night practises about 30 requests in all)
MAX_CHARS = 300


def path_of(home: Path) -> Path:
    return Path(home) / "practice" / FILE


def all_wishes(home: Path) -> list[dict]:
    p = path_of(home)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("request"):
            out.append(row)
    return out


def _write(home: Path, rows: list[dict]) -> None:
    p = path_of(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(p)


def pending(home: Path) -> list[dict]:
    return [w for w in all_wishes(home) if w.get("status") == "wished"]


def add(home: Path, request: str, why: str = "", clock=time.time) -> dict:
    """Keep one wish. Raises ValueError with the reason when it cannot be kept."""
    request = " ".join(str(request or "").split())[:MAX_CHARS]
    if len(request) < 4:
        raise ValueError("say what you want to try, as you would ask for it")
    rows = all_wishes(home)
    waiting = [w for w in rows if w.get("status") == "wished"]
    if any(w["request"].lower() == request.lower() for w in waiting):
        raise ValueError("that is already on the list for tonight's practice")
    if len(waiting) >= MAX_PENDING:
        raise ValueError(f"{MAX_PENDING} things are already waiting to be practised")
    now = clock()
    today = [w for w in rows if now - float(w.get("ts", 0)) < 86400]
    if len(today) >= MAX_PER_DAY:
        raise ValueError(f"{MAX_PER_DAY} things were already added today")
    wish = {"id": f"w{int(now)}-{len(rows)}", "ts": now, "request": request, "why": str(why or "")[:MAX_CHARS],
            "status": "wished"}
    _write(home, rows + [wish])
    return wish


def record(home: Path, results: dict[str, dict], journal=None, clock=time.time) -> None:
    """How each wish went ({id: {passed, tries, said}}): kept on the wish, and told to Somni as an experience."""
    if not results:
        return
    rows = all_wishes(home)
    for w in rows:
        r = results.get(w.get("id"))
        if r is None:
            continue
        w.update(status="tried", tried_at=clock(), result=r)
        if journal is not None:
            from ..mind.journal import Event
            got = f"reached the goal in {r.get('passed', 0)} of {r.get('tries', 0)} tries"
            if r.get("passed") is None:
                got = r.get("note") or "it could not be tried"
            said = f" Your last answer there: {r['said'][:200]}" if r.get("said") else ""
            journal.add_event(Event("practice", "practice", f"You practised \"{w['request']}\" in a copy of the "
                                    f"house last night: {got}.{said}", "self", attention=0.6))
    _write(home, rows)
