"""Habits: requests done the same way often enough become routines (docs/sentient-design.md, 3 Habits; phase W6).

Every finished turn is recorded as (the request's words, the tool calls it made). A turn counts as a success when
every call worked and no correction came within CORRECTION_S (a reaction about content or action, or a correction of
the turn). The same request done the same way MIN_SUCCESSES times, on at least MIN_DAYS different days, with no
correction in CORRECTION_WINDOW_DAYS, becomes a routine: engine/routines.py then runs those calls directly for a
request worded nearly the same way (MATCH), with no model, and says what was done. One correction demotes it.

Only action tools can become routines: a look-up's answer changes every time and needs the model to say it, and a
few actions are never routine (scheduling, remembering, sleeping, anything risky).
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from .core import Center, Proposal

MIN_SUCCESSES = 5
MIN_DAYS = 2
CORRECTION_S = 600.0
CORRECTION_WINDOW_DAYS = 30
MATCH = 0.85                 # word overlap with a routine's request for it to run
SAME_REQUEST = 0.8           # word overlap that makes two requests the same habit
NEVER = {"schedule", "memory_remember", "memory_remember_how", "sleep_start", "api_call", "ask_teacher",
         "email_send", "speaker_say", "device_connect", "find_tools"}
STOP = {"the", "a", "an", "please", "can", "could", "you", "would", "somni", "sir", "now", "for", "me", "to", "my"}


def words(text: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9%]+", text.lower()) if w not in STOP)


def _overlap(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _calls_key(calls: list) -> str:
    return json.dumps([[n, a] for n, a in calls], sort_keys=True)


class Habits:
    def __init__(self, path: Path | None = None, clock=time.time, read_only_tools=frozenset()) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self.read_only = set(read_only_tools)
        self._lock = threading.Lock()
        self.patterns: list[dict] = []     # {"words", "request", "calls", "ok": [ts], "corrected": [ts], "routine"}
        self.turn: dict | None = None
        self.last_turns: list[tuple[float, int]] = []    # (finished at, pattern index) for corrections
        if self.path is not None and self.path.exists():
            try:
                self.patterns = json.loads(self.path.read_text(encoding="utf-8")).get("patterns", [])
            except (OSError, ValueError):
                self.patterns = []

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"patterns": self.patterns[-300:]})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(text, encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------------ recording turns
    def started(self, question: str) -> None:
        self.turn = {"request": question.strip()[:200], "calls": [], "all_ok": True}

    def called(self, name: str, args: dict) -> None:
        if self.turn is not None and name not in ("home_assist",):
            self.turn["calls"].append([name, args if isinstance(args, dict) else {}])

    def result(self, ok: bool) -> None:
        if self.turn is not None and not ok:
            self.turn["all_ok"] = False

    def finished(self) -> dict | None:
        turn, self.turn = self.turn, None
        if not turn or not turn["calls"] or not turn["all_ok"]:
            return None
        names = {n for n, _ in turn["calls"]}
        if names & NEVER or names <= self.read_only:
            return None
        w = words(turn["request"])
        key = _calls_key(turn["calls"])
        now = self.clock()
        with self._lock:
            for i, p in enumerate(self.patterns):
                if p["calls_key"] == key and _overlap(frozenset(p["words"]), w) >= SAME_REQUEST:
                    p["ok"] = (p["ok"] + [now])[-50:]
                    break
            else:
                self.patterns.append({"words": sorted(w), "request": turn["request"], "calls": turn["calls"],
                                      "calls_key": key, "ok": [now], "corrected": [], "routine": False})
                i = len(self.patterns) - 1
            self.last_turns = [(t, j) for t, j in self.last_turns if now - t <= CORRECTION_S] + [(now, i)]
            promoted = self._judge(self.patterns[i])
        self.save()
        return self.patterns[i] if promoted else None

    def corrected(self) -> int:
        """A correction about content or action just came: the turns of the last CORRECTION_S take it."""
        now = self.clock()
        n = 0
        with self._lock:
            for t, i in self.last_turns:
                if now - t <= CORRECTION_S and i < len(self.patterns):
                    p = self.patterns[i]
                    p["corrected"] = (p["corrected"] + [now])[-20:]
                    if p["ok"] and p["ok"][-1] == t:
                        p["ok"].pop()
                    p["routine"] = False
                    n += 1
            self.last_turns = []
        if n:
            self.save()
        return n

    def _judge(self, p: dict) -> bool:
        """Promote to a routine when earned; True only when it just became one."""
        now = self.clock()
        recent_corrections = [t for t in p["corrected"] if now - t <= CORRECTION_WINDOW_DAYS * 86400]
        days = {int(t // 86400) for t in p["ok"]}
        earned = len(p["ok"]) >= MIN_SUCCESSES and len(days) >= MIN_DAYS and not recent_corrections
        was = p["routine"]
        p["routine"] = earned
        return earned and not was

    # ------------------------------------------------------------ using them
    def routine_for(self, question: str) -> dict | None:
        w = words(question)
        with self._lock:
            best = max(((_overlap(frozenset(p["words"]), w), p) for p in self.patterns if p["routine"]),
                       key=lambda x: x[0], default=(0.0, None))
        return best[1] if best[0] >= MATCH else None

    def snapshot(self) -> dict:
        with self._lock:
            return {"routines": [{"request": p["request"], "calls": p["calls"], "times": len(p["ok"])}
                                 for p in self.patterns if p["routine"]],
                    "forming": [{"request": p["request"], "times": len(p["ok"]), "corrected": len(p["corrected"])}
                                for p in sorted(self.patterns, key=lambda p: -len(p["ok"]))[:10] if not p["routine"]]}


class HabitsCenter(Center):
    """Shows habits forming; a new routine is proposed to the stage once ("I have a routine for ...")."""

    name = "habits"

    def __init__(self, habits: Habits) -> None:
        self.habits = habits
        self.new: list[dict] = []

    def propose(self, now: float) -> list[Proposal]:
        out, self.new = self.new, []
        return [Proposal(self.name, "routine", f"a new routine: \"{p['request'][:80]}\" done the same way "
                         f"{len(p['ok'])} times", 0.35, key=f"routine:{p['calls_key'][:60]}") for p in out]

    def state(self) -> dict:
        return self.habits.snapshot()
