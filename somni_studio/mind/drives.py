"""Drives, the self-model and looking ahead: computed by code from what happened (design 3, 8, 14).

Drives are the few fixed needs that make goals (design principle 1: fix the form, learn the
content). Each has a level from 0 to 1, measured here from the journal, never from the model's
opinion, and a weight learned from the value ledger: a drive whose goals turn out useful to this
user pulls harder. A drive whose weighted level passes its setpoint asks the mind to form a goal.

The self-model is what Somni knows about itself: how often each tool and connection worked, which
kinds of thought turned out useful, how its skills are doing. Written by code only.

Looking ahead: requests the user makes on several days at about the same hour become predictions,
checked later (a hit or a miss goes to the ledger).
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

from .books import Prediction, Predictions, new_id
from .journal import Journal, words

DRIVES = ("care", "competence", "curiosity", "upkeep", "rapport")
SETPOINT = 0.5
WEEK = 7 * 86400
MIN_SIGNALS = 5                      # ledger signals before a drive's weight moves
SIMILAR = 0.4                        # word overlap: the same request


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def drive_weights(ledger) -> dict[str, float]:
    means = ledger.mean_by("drive") if ledger is not None else {}
    out = {}
    for d in DRIVES:
        mean, n = means.get(d, (0.0, 0))
        out[d] = round(min(2.0, max(0.3, 1.0 + mean)) if n >= MIN_SIGNALS else 1.0, 3)
    return out


def repeated_requests(journal: Journal, days: int = 14, min_days: int = 3) -> list[list]:
    """Groups of similar requests made on at least `min_days` different days: [events]."""
    now = journal.clock()
    reqs = [e for e in journal.recent_events(limit=400, since=now - days * 86400) if e.kind == "request"]
    groups: list[list] = []
    for e in reversed(reqs):
        w = words(e.text)
        for g in groups:
            if _jaccard(w, words(g[0].text)) >= SIMILAR:
                g.append(e)
                break
        else:
            groups.append([e])
    out = []
    for g in groups:
        day_set = {time.strftime("%Y-%m-%d", time.localtime(e.ts)) for e in g}
        if len(day_set) >= min_days:
            out.append(g)
    return out


FADE_HALF_LIFE_S = 2 * 86400         # a need from something two days old pulls half as hard


def fade(event, now: float) -> float:
    return math.pow(0.5, max(0.0, now - event.ts) / FADE_HALF_LIFE_S)


def _tools(e) -> set[str]:
    return {t for t in str(e.subject).split(",") if t}


def unresolved(failures: list, events: list) -> list:
    """Failures with no later success of the same tool or connection (measured 2026-11-22: "make the
    office lights red" failed at 17:58 and worked at 18:27, after the Home Assistant fix, yet still
    counted as a need to work on)."""
    out = []
    for f in failures:
        later = [e for e in events if e.ts > f.ts and not e.failure and e.kind in ("tool", "mind-tool", "connection")]
        if f.kind == "connection":
            fixed = any(e.kind == "connection" and e.subject == f.subject for e in later)
        else:
            fixed = any(_tools(e) & _tools(f) for e in later)
        if not fixed:
            out.append(f)
    return out


def levels(journal: Journal, queue=None) -> dict[str, dict]:
    """{drive: {"level": 0..1, "evidence": [event ids], "why": text}}."""
    now = journal.clock()
    week = [e for e in journal.recent_events(limit=500, since=now - WEEK)]
    own_fail = unresolved([e for e in week if e.failure and e.kind in ("tool-failed", "answer-failed")], week)
    sys_fail = unresolved([e for e in week if e.failure and e.kind in ("connection", "sleep")], week)
    world = [e for e in week if e.provenance == "world"]
    # Its own curiosity, too (2026-12-04): what happened to itself and has not been thought about yet.
    world += [e for e in week if e.kind == "self" and e.thought_id is None]
    repeats = repeated_requests(journal)
    waiting = queue.waiting() if queue is not None else []
    out = {
        "competence": (own_fail, f"{len(own_fail)} of Somni's own tools or answers failed this week and have not "
                                 "worked since"),
        "upkeep": (sys_fail, f"{len(sys_fail)} connection or sleep problems this week not fixed since"),
        "care": ([g[-1] for g in repeats], f"{len(repeats)} requests the user makes again and again"),
        "curiosity": (world, f"{len(world)} things looked up outside, or that happened to you, this week"),
    }
    res = {d: {"level": round(1 - math.pow(0.6, sum(fade(e, now) for e in ev)), 3),
               "evidence": [e.id for e in ev[-6:]], "why": why} for d, (ev, why) in out.items()}
    # Rapport grows with time since the user last talked to Somni (and with things waiting to be said).
    talks = [e for e in journal.recent_events(limit=500, since=now - 30 * 86400) if e.kind == "request"]
    hours = (now - max(e.ts for e in talks)) / 3600 if talks else None
    since = 1.0 if hours is None else min(1.0, hours / 12)
    res["rapport"] = {"level": round(min(1.0, since + len(waiting) / 4), 3), "evidence": [],
                      "why": ("you have not talked yet" if hours is None else f"last talked {hours:.0f} h ago")
                      + f"; {len(waiting)} things waiting to be brought up"}
    return res


def self_model(journal: Journal, ledger, skills, path: Path | None = None) -> dict:
    """Measured, not claimed (design review R2). Written to self_model.json for the UI."""
    now = journal.clock()
    tools: dict[str, dict] = defaultdict(lambda: {"uses": 0, "failures": 0, "last_failure": ""})
    conns: dict[str, dict] = {}
    for e in journal.recent_events(limit=2000, since=now - 30 * 86400):
        if e.kind in ("tool", "tool-failed"):
            t = tools[e.subject]
            t["uses"] += 1
            if e.failure:
                t["failures"] += 1
                t["last_failure"] = t["last_failure"] or e.text[:200]
        elif e.kind == "connection":
            c = conns.setdefault(e.subject, {"errors": 0, "last": e.text[:160]})
            c["errors"] += int(e.failure)
    for t in tools.values():
        t["success_rate"] = round(1 - t["failures"] / t["uses"], 3) if t["uses"] else None
    kinds = {k: {"mean": round(v, 3), "n": n} for k, (v, n) in (ledger.mean_by("kind") if ledger else {}).items()}
    sk = skills.all() if skills is not None else []
    model = {"updated": now, "tools": dict(tools), "connections": conns, "thought_kinds": kinds,
             "skills": {"active": len([s for s in sk if s.status == "active"]),
                        "checked_ok": len([s for s in sk if s.last_ok and s.last_ok >= s.last_checked])}}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model, indent=1), encoding="utf-8")
    return model


def weak_tools(model: dict, min_uses: int = 3, below: float = 0.6) -> list[str]:
    """Tools Somni is measurably bad at: candidates for a handoff or for practice (design 15)."""
    return [n for n, t in model.get("tools", {}).items()
            if t["uses"] >= min_uses and t["success_rate"] is not None and t["success_rate"] < below]


# ---------------------------------------------------------------- looking ahead
WINDOW_S = 90 * 60


def _plain_percept(text: str) -> str:
    """A sense's change without its details: "Office light turned on (on, pink, 30%)" -> "Office light turned on"."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()


def repeated_percepts(journal: Journal, days: int = 14, min_days: int = 3) -> list[list]:
    """The same change reported by the same sense on at least `min_days` different days (Somni's own commands
    left out: those are the user's requests, counted there)."""
    now = journal.clock()
    groups: dict[tuple, list] = {}
    for e in journal.recent_events(limit=2000, since=now - days * 86400):
        if e.kind != "sense" or "Somni's own command" in e.text or "changed " in e.text and " times in " in e.text:
            continue
        groups.setdefault((e.subject, _plain_percept(e.text)), []).append(e)
    out = []
    for g in groups.values():
        g.sort(key=lambda e: e.ts)
        if len({time.strftime("%Y-%m-%d", time.localtime(e.ts)) for e in g}) >= min_days:
            out.append(g)
    return out


def predict(journal: Journal, book: Predictions) -> list[Prediction]:
    """New predictions for tomorrow: requests repeated on 3+ days around the same hour, and changes a sense
    reported on 3+ days around the same hour (the light that goes off around 23:00). Counting is code, like a
    person's background sense of routine; what a pattern means is the mind's to think about."""
    now = journal.clock()
    made = []
    open_words = [set(p.words) for p in book.all() if p.status == "open"]
    groups = [("request", g) for g in repeated_requests(journal)] + [("sense", g) for g in repeated_percepts(journal)]
    for kind, group in groups:
        hours = [time.localtime(e.ts).tm_hour + time.localtime(e.ts).tm_min / 60 for e in group]
        mean = sum(hours) / len(hours)
        if max(abs(h - mean) for h in hours) > 1.5:
            continue                                    # not at a regular time
        text = group[-1].text if kind == "request" else _plain_percept(group[-1].text)
        w = words(text)
        if any(_jaccard(w, o) >= SIMILAR for o in open_words):
            continue
        t = time.localtime(now)
        due = time.mktime((t.tm_year, t.tm_mon, t.tm_mday, int(mean), int((mean % 1) * 60), 0, 0, 0, -1))
        while due <= now:
            due += 86400
        p = book.add(Prediction(new_id("p"), text, sorted(w), int(mean), due - WINDOW_S, due + WINDOW_S,
                                evidence=[e.id for e in group[-5:]], kind=kind))
        made.append(p)
        open_words.append(w)
    return made


def check_predictions(journal: Journal, book: Predictions, ledger) -> list[Prediction]:
    """Close predictions whose window has passed: hit if a matching request came in the window."""
    now = journal.clock()
    closed = []
    for p in book.all():
        if p.status != "open" or now < p.due_to:
            continue
        reqs = [e for e in journal.recent_events(limit=400, since=p.due_from)
                if e.kind == (p.kind or "request") and e.ts <= p.due_to]
        hit = any(_jaccard(set(p.words), words(_plain_percept(e.text) if p.kind == "sense" else e.text)) >= SIMILAR
                  for e in reqs)
        book.update(p.id, status="hit" if hit else "miss")
        if ledger is not None:
            ledger.add("prediction_hit" if hit else "prediction_miss", drive="care", kind="look-ahead", note=p.text)
        closed.append(book.get(p.id))
    return closed
