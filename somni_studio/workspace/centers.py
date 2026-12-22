"""The first centers (docs/sentient-design.md, phase W1): events and senses, body, drives, jobs.

They wrap what the mind already computes (attention, drives, the job book) and add only what was missing: surprise
by hour from tallies, and the body's own readings. Each reads through small callables, so tests need no Studio.
"""
from __future__ import annotations

import datetime as dt
import math
import threading
from collections import deque
from collections.abc import Callable

from ..mind.attention import RELEVANCE
from .core import Center, Proposal
from .tallies import Tallies

ODD_BOOST = 0.3              # how much an unusual hour or a never-seen kind adds to an event's salience
REQUEST_SALIENCE = 1.0       # the user talking always wins the stage


class EventsCenter(Center):
    """Every journal event (chat, tools, connections, sleep, the GPU, percepts from the senses) as a proposal.

    Its salience is the mind's own attention score, plus a boost when this kind of happening is new or comes at an
    hour it usually does not (tallies)."""

    name = "senses"

    def __init__(self, tallies: Tallies) -> None:
        self.tallies = tallies
        self._queue: deque = deque(maxlen=50)
        self._lock = threading.Lock()
        self.recent: deque = deque(maxlen=12)        # (ts, kind, text, salience, surprise) for the UI

    def on_event(self, event) -> None:
        """Journal listener: quick, never raises into the journal (it catches anyway)."""
        with self._lock:
            self._queue.append(event)

    def propose(self, now: float) -> list[Proposal]:
        with self._lock:
            events, self._queue = list(self._queue), deque(maxlen=50)
        out = []
        for e in events:
            key = f"event:{e.kind}:{e.subject}"
            odd = self.tallies.observe(key, e.ts or now)
            if e.kind == "request":
                salience, kind = REQUEST_SALIENCE, "request"
            else:
                salience = min(1.0, float(e.attention or 0.0) + ODD_BOOST * odd * RELEVANCE.get(e.provenance, 0.5))
                kind = "event"
            text = (e.text or f"{e.kind} {e.subject}").strip()
            self.recent.append((e.ts or now, e.kind, text[:120], round(salience, 3), odd))
            what = f"{e.kind} {e.subject}" if e.subject and e.subject not in text else e.kind
            out.append(Proposal(self.name, kind, f"{what}: {text[:200]}", salience,
                                key=f"{key}:{e.id}", cites=(e.id,) if e.id else (), ts=e.ts or now,
                                data={"event_kind": e.kind, "surprise": odd}))
        return out

    def state(self) -> dict:
        return {"recent": [{"ts": t, "kind": k, "text": x, "salience": s, "surprise": o}
                           for t, k, x, s, o in reversed(self.recent)]}


class BodyCenter(Center):
    """Interoception: the GPU, the model, sleep pressure, how its tools are doing. Readings, not opinions."""

    name = "body"
    READ_EVERY_S = 30.0
    TIRED_AT = 0.6
    STRUGGLING_AT = 0.5          # share of tool calls failing in the last hour
    MIN_TOOL_CALLS = 3

    def __init__(self, journal, gpu_taken: Callable[[], str], model_state: Callable[[], str]) -> None:
        self.journal, self.gpu_taken, self.model_state = journal, gpu_taken, model_state
        self.readings: dict = {}
        self._read_at = -1e18

    def update(self, now: float) -> None:
        if now - self._read_at < self.READ_EVERY_S:
            return
        self._read_at = now
        events = self.journal.recent_events(limit=500, since=now - 7 * 86400)
        slept = [e.ts for e in events if e.kind == "sleep" and e.subject == "finished"]
        since = max(slept) if slept else now - 7 * 86400
        talks = [e for e in events if e.kind == "request" and e.ts > since]
        hours = (now - since) / 3600
        # Unconsolidated conversations and time awake both make it "tired"; either alone can.
        # With no sleep in the journal at all (a new home), only the conversations count.
        a, b = 1 - math.pow(0.9, len(talks)), (min(1.0, hours / 48) if slept else 0.0)
        pressure = 1 - (1 - a) * (1 - b)
        hour = [e for e in events if e.ts > now - 3600 and e.kind in ("tool", "tool-failed")]
        failed = sum(1 for e in hour if e.kind == "tool-failed")
        self.readings = {
            "gpu": self.gpu_taken() or "free", "model": self.model_state(),
            "sleep_pressure": round(pressure, 3), "unslept_conversations": len(talks),
            "hours_since_sleep": round(hours, 1) if slept else None,
            "tool_calls_hour": len(hour), "tool_failures_hour": failed,
        }

    def propose(self, now: float) -> list[Proposal]:
        r, out = self.readings, []
        if not r:
            return out
        if r["sleep_pressure"] >= self.TIRED_AT and r["gpu"] == "free":
            out.append(Proposal(self.name, "tired", f"sleep pressure {r['sleep_pressure']:.2f}: "
                                f"{r['unslept_conversations']} conversations not slept on",
                                0.2 + 0.2 * r["sleep_pressure"], key="body:tired"))
        calls, failed = r["tool_calls_hour"], r["tool_failures_hour"]
        if calls >= self.MIN_TOOL_CALLS and failed / calls >= self.STRUGGLING_AT:
            out.append(Proposal(self.name, "struggling", f"{failed} of {calls} tool calls failed this hour",
                                0.5, key="body:struggling"))
        return out

    def state(self) -> dict:
        return dict(self.readings)


class DrivesCenter(Center):
    """The mind's drives (mind/drives.py), read every few minutes; the strongest one past its setpoint proposes."""

    name = "drives"
    READ_EVERY_S = 300.0

    def __init__(self, levels: Callable[[], dict], weights: Callable[[], dict], setpoint: float = 0.5) -> None:
        self.levels, self.weights, self.setpoint = levels, weights, setpoint
        self.current: dict = {}
        self._read_at = -1e18

    def update(self, now: float) -> None:
        if now - self._read_at < self.READ_EVERY_S:
            return
        self._read_at = now
        levels, weights = self.levels() or {}, self.weights() or {}
        self.current = {d: {"level": v.get("level", 0.0), "weight": round(weights.get(d, 1.0), 3),
                            "pull": round(v.get("level", 0.0) * weights.get(d, 1.0), 3), "why": v.get("why", "")}
                        for d, v in levels.items()}

    def propose(self, now: float) -> list[Proposal]:
        if not self.current:
            return []
        name, d = max(self.current.items(), key=lambda kv: kv[1]["pull"])
        if d["pull"] <= self.setpoint:
            return []
        excess = (d["pull"] - self.setpoint) / (1 - self.setpoint)
        return [Proposal(self.name, "drive", f"{name}: {d['why']}", 0.2 + 0.4 * min(1.0, excess), key=f"drive:{name}")]

    def state(self) -> dict:
        return dict(self.current)


class JobsCenter(Center):
    """Reminders and scheduled requests coming due. It only notices; the job runner still runs them."""

    name = "jobs"
    LOOKAHEAD_S = 600.0

    def __init__(self, jobs: Callable[[], list], now_dt: Callable[[], dt.datetime] | None = None) -> None:
        self.jobs = jobs
        self.now_dt = now_dt or (lambda: dt.datetime.now().astimezone())
        self.soon: list = []

    def update(self, now: float) -> None:
        current, soon = self.now_dt(), []
        for job in self.jobs() or []:
            try:
                when = dt.datetime.fromisoformat(job.next_at) if job.next_at else None
            except ValueError:
                continue
            if when is None:
                continue
            if when.tzinfo is None and current.tzinfo is not None:
                when = when.replace(tzinfo=current.tzinfo)
            left = (when - current).total_seconds()
            if 0 <= left <= self.LOOKAHEAD_S:
                soon.append((left, job))
        self.soon = sorted(soon, key=lambda x: x[0])

    def propose(self, now: float) -> list[Proposal]:
        return [Proposal(self.name, "job-due", f"in {left / 60:.0f} min: {job.describe()}",
                         0.3 + 0.5 * (1 - left / self.LOOKAHEAD_S), key=f"job:{job.id}:{job.next_at}")
                for left, job in self.soon[:3]]

    def state(self) -> dict:
        return {"soon": [{"in_s": round(left), "job": job.describe()} for left, job in self.soon]}


def body_words(r: dict) -> str:
    """Its body in plain facts (2026-12-04: asked "are you tired?", it said goodbye and skipped the question; the
    note only said "sleep pressure 0.6"). The need for sleep is its own reading, from what it has not learned yet
    and how long it has been awake; what it makes of it is its own."""
    p = r.get("sleep_pressure", 0.0)
    need = "strong" if p >= 0.75 else "growing" if p >= 0.5 else "slight" if p >= 0.25 else "none"
    n, h = r.get("unslept_conversations", 0), r.get("hours_since_sleep")
    since = (f"{n} conversation{'s' if n != 1 else ''} since I last slept {h:.0f} hours ago, not learned yet"
             if h is not None else f"{n} conversation{'s' if n != 1 else ''} and no sleep yet")
    out = f"need for sleep {need} ({since}); running on {r.get('model')}; graphics card {r.get('gpu')}"
    calls, failed = r.get("tool_calls_hour", 0), r.get("tool_failures_hour", 0)
    if failed:
        out += f"; {failed} of my {calls} tool calls failed this hour"
    return out


def wants_words(current: dict, setpoint: float) -> str:
    """The drives pulling past their setpoint, strongest first, each with its real cause."""
    pulling = sorted(((d, v) for d, v in current.items() if v.get("pull", 0.0) > setpoint * 0.8),
                     key=lambda kv: -kv[1]["pull"])[:2]
    return "; ".join(f"{d} ({v.get('why', '')})" for d, v in pulling)


def awareness_note(workspace, limit_chars: int = 700) -> str:
    """What Somni is aware of right now, in one short paragraph for a chat answer (~170 tokens at most): its own
    state, its causes, for it to use or not, in its own words. Facts, never what to say."""
    snap_focus = workspace.focus
    parts = []
    if snap_focus is not None and snap_focus.kind != "request":
        parts.append(f"on my mind: {snap_focus.content}")
    more = [w["content"] for w in workspace.working_memory()
            if snap_focus is None or w["content"] != snap_focus.content]
    more = [m for m in more if not m.startswith("request:")][:2]
    if more:
        parts.append("also: " + "; ".join(more))
    for c in workspace.centers:
        if c.name == "affect" and hasattr(c, "affect"):
            parts.append(f"how I feel (say it in my own words, never as numbers): {c.affect.describe()[:200]}")
            words = getattr(workspace, "concept_words", None)
            learned = words() if words is not None else ""
            if learned:
                parts.append(f"learned state: {learned[:120]}")
            if c.affect.confidence_for("answer") < 0.4:
                parts.append("my answers have been landing badly lately: check facts with a tool or say I am unsure")
        if isinstance(c, BodyCenter) and c.readings:
            parts.append("body: " + body_words(c.readings))
        if isinstance(c, DrivesCenter) and c.current:
            wants = wants_words(c.current, c.setpoint)
            if wants:
                parts.append("what I want right now: " + wants)
    if not parts:
        return ""
    text = "Somni's awareness: " + " | ".join(parts) + "."
    return text if len(text) <= limit_chars else text[:limit_chars - 1].rstrip() + "…"

