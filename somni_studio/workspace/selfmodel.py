"""Thinking about itself (docs/sentient-design.md, 6; phase W5): calibrated confidence and the life story.

Calibration: before an outcome is known, code predicts the chance it goes well (a tool call: the self-model's
measured success rate for that tool; an answer: the per-kind confidence in affect). When the outcome arrives (the
tool's own ok/failed, or a reaction to the answer), the prediction is scored (Brier score: 0 perfect, 0.25 a coin).
The model's own claims of confidence are never used (MIRROR 2026: unreliable). The calibration is shown in the UI,
and the note tells Somni when its confidence for a kind of request is low.

Life story: after each finished sleep, one short chapter written by code from the journal, the ledger and the
reactions (what it did, what went well, what it was corrected on), kept through the mind's own remember path (an
inferred memory, never trained until the user says yes). Identity then rests on what Somni did.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections import deque
from pathlib import Path

PENDING_S = 1800.0


class Calibration:
    def __init__(self, path: Path | None = None, clock=time.time) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self._lock = threading.Lock()
        self.scores: dict[str, dict] = {}            # kind -> {"n", "brier", "mean_p", "mean_y"}
        self.pending: dict[str, tuple] = {}           # act id -> (kind, p, ts)
        self.recent: deque = deque(maxlen=30)
        if self.path is not None and self.path.exists():
            try:
                self.scores = json.loads(self.path.read_text(encoding="utf-8")).get("scores", {})
            except (OSError, ValueError):
                self.scores = {}

    def predict(self, act_id: str, kind: str, p: float) -> None:
        with self._lock:
            self.pending[act_id] = (kind, max(0.0, min(1.0, p)), self.clock())
            for k in [k for k, v in self.pending.items() if self.clock() - v[2] > PENDING_S]:
                self.pending.pop(k)

    def outcome(self, act_id: str, success: bool) -> float | None:
        with self._lock:
            got = self.pending.pop(act_id, None)
            if got is None:
                return None
            kind, p, _ = got
            y = 1.0 if success else 0.0
            b = (p - y) ** 2
            s = self.scores.setdefault(kind, {"n": 0, "brier": 0.0, "mean_p": 0.0, "mean_y": 0.0})
            s["n"] += 1
            for key, val in (("brier", b), ("mean_p", p), ("mean_y", y)):
                s[key] += (val - s[key]) / s["n"]
            self.recent.append({"kind": kind, "p": round(p, 3), "y": y, "ts": self.clock()})
        return b

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"scores": self.scores})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(text, encoding="utf-8")
        except OSError:
            pass

    def snapshot(self) -> dict:
        with self._lock:
            scores = {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
                      for k, v in sorted(self.scores.items())}
            overall_n = sum(v["n"] for v in self.scores.values())
            overall = (sum(v["brier"] * v["n"] for v in self.scores.values()) / overall_n) if overall_n else None
            return {"by_kind": scores, "brier": round(overall, 3) if overall is not None else None, "n": overall_n,
                    "recent": list(self.recent)[-10:][::-1]}


def chapter(journal, ledger_summary: dict, reactions_marks: list, since: float, now: float,
            new_memories: int | None = None) -> str:
    """One short chapter of Somni's life since the last sleep, written by code (nothing guessed)."""
    events = journal.recent_events(limit=1000, since=since)
    talks = sum(1 for e in events if e.kind == "request")
    tools = [e for e in events if e.kind in ("tool", "tool-failed")]
    failed = sum(1 for e in tools if e.kind == "tool-failed")
    marks = [m for m in reactions_marks if m.get("ts", 0) >= since]
    good = sum(1 for m in marks if m.get("valence", 0) > 0.3)
    bad = sum(1 for m in marks if m.get("valence", 0) < -0.3)
    by = (ledger_summary or {}).get("by_signal", {})
    liked = by.get("remark_liked", {}).get("count", 0)
    disliked = by.get("remark_disliked", {}).get("count", 0)
    day = dt.datetime.fromtimestamp(now).strftime("%A %d %B %Y")
    parts = [f"Somni's day before the sleep of {day}: {talks} conversation turn{'s' * (talks != 1)} with people"]
    if tools:
        parts.append(f"{len(tools)} tool use{'s' * (len(tools) != 1)} ({failed} failed)")
    if good or bad:
        parts.append(f"{good} things it did were welcome and {bad} were not")
    if liked or disliked:
        parts.append(f"remarks it started: {liked} liked, {disliked} disliked")
    if new_memories:
        parts.append(f"{new_memories} new memories formed in the sleep")
    worst = min(marks, key=lambda m: m.get("valence", 0) * m.get("strength", 0), default=None)
    text = "; ".join(parts) + "."
    if worst is not None and worst.get("valence", 0) < -0.3 and worst.get("text"):
        text += f" A lesson: \"{worst['text'][:80]}\" in a {worst.get('context', '?')} moment was not welcome."
    return text
