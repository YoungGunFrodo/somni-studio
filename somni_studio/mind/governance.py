"""The governor: what the mind may do with what it decided (design: Governance, 6).

A thought ends in one intention. The governor decides, in code, whether it runs, becomes a
proposal for the user, or is refused:

* the charter's limits are absolute: messages to people, buying, accepting terms, locks and alarms,
  and changes to the mind's own scoring are never actions the mind can take;
* acting on the home follows an autonomy ladder per action class (lights, media, schedule, devices,
  memory, connections), stored in Studio's data folder and changed only by the user's actions:
    0 suggest      a proposal card only (the default for every class)
    1 ask          act after a one-tap yes
    2 act and tell act, then say so; reached on its own after the user said yes to that kind of action
                   UNLOCK_APPROVALS times in a row (the user, 2026-11-23: "it can learn approval faster";
                   jarvis-aio does the same after 3), or set by the user
    3 act quietly  act, journal only; the user's decision only
  a no resets the run of yeses; a revert or a correction drops the class one level;
* provenance: an intention whose evidence is only someone else's text (web pages, news, device
  names) can never act or hand off on its own (design review R3).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

LEVELS = {0: "suggest", 1: "ask", 2: "act and tell", 3: "act quietly"}
UNLOCK_APPROVALS = 3          # yeses in a row to the same kind of action
AUDIT_SIZE = 5                # an audit is still offered (a random sample of past actions to check)

# Words that put a request in a class. A request that matches no class, or a charter limit, is not
# something the mind may do on its own at any level.
CLASSES: dict[str, re.Pattern] = {
    "lights": re.compile(r"\b(lights?|lamps?|bulbs?|brightness|dim\w*|colou?r)\b", re.I),
    "media": re.compile(r"\b(music|radio|play\w*|pause|volume|speaker|tv|cast)\b", re.I),
    "schedule": re.compile(r"\b(remind\w*|schedule\w*|every (day|morning|weekday)|at \d{1,2}(:\d\d)?\s*(am|pm)?)\b",
                           re.I),
    "devices": re.compile(r"\b(name|rename|room|connect|add) (the |a |this )?(device|bulb|light|plug|speaker)", re.I),
    "memory": re.compile(r"\b(merge|forget|update) (the |these |those )?memor", re.I),
    "connections": re.compile(r"\b(reconnect|home assistant|connection)\b", re.I),
}
LIMITS = re.compile(r"\b(e-?mail|text|message|call|send|post|tweet|buy|order|pay|purchase|subscribe|accept|"
                    r"lock|unlock|alarm|garage|door|password|token|ledger|charter|gate|autonomy)\b", re.I)


@dataclass
class ClassRecord:
    level: int = 0
    approved: int = 0
    declined: int = 0
    reverted: int = 0
    audit_passed: bool = False
    streak: int = 0                                   # yeses in a row since the last no or revert
    history: list = field(default_factory=list)      # [ts, what, request] of every decision


@dataclass
class Decision:
    verdict: str                 # run | propose | refuse
    reason: str
    action_class: str = ""
    level: int = 0


def classify(request: str) -> str:
    hits = [name for name, rx in CLASSES.items() if rx.search(request or "")]
    return hits[0] if len(hits) == 1 else ""          # ambiguous: no class


class Ladder:
    """data/mind/ladder.json. Written only by user actions (approve, decline, revert, set level, audit)."""

    def __init__(self, path: Path, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.Lock()

    def _read(self) -> dict[str, ClassRecord]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        return {name: ClassRecord(**raw.get(name, {})) for name in CLASSES}

    def _write(self, data: dict[str, ClassRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in data.items()}, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> dict[str, ClassRecord]:
        with self._lock:
            return self._read()

    def get(self, action_class: str) -> ClassRecord:
        return self.all().get(action_class, ClassRecord())

    def record(self, action_class: str, what: str, request: str) -> ClassRecord:
        """what: approved | declined | reverted | done (an action that ran on its own)."""
        with self._lock:
            data = self._read()
            rec = data[action_class]
            if what == "approved":
                rec.approved += 1
                rec.streak += 1
            elif what == "declined":
                rec.declined += 1
                rec.streak = 0
            elif what == "reverted":
                rec.reverted += 1
                rec.level = max(0, rec.level - 1)
                rec.audit_passed = False
                rec.streak = 0
            rec.history = (rec.history + [[self.clock(), what, request[:200]]])[-200:]
            if rec.level < 2 and rec.streak >= UNLOCK_APPROVALS:
                rec.level = 2
                rec.streak = 0
                rec.history.append([self.clock(), f"level 2 after {UNLOCK_APPROVALS} yeses in a row", ""])
            self._write(data)
            return rec

    def set_level(self, action_class: str, level: int) -> ClassRecord:
        if action_class not in CLASSES or level not in LEVELS:
            raise ValueError("unknown class or level")
        with self._lock:
            data = self._read()
            rec = data[action_class]
            rec.level = level                     # the user's decision, at any level
            rec.history = (rec.history + [[self.clock(), f"level {level}", ""]])[-200:]
            self._write(data)
            return rec

    def audit_sample(self, action_class: str, rng: random.Random | None = None) -> list:
        done = [h for h in self.get(action_class).history if h[1] in ("approved", "done")]
        rng = rng or random.Random()           # noqa: S311 - picking items to show, not a secret
        return rng.sample(done, min(AUDIT_SIZE, len(done)))

    def audit(self, action_class: str, all_right: bool) -> ClassRecord:
        """The user reviewed a random sample of past actions (design review B3)."""
        with self._lock:
            data = self._read()
            rec = data[action_class]
            acted = [h for h in rec.history if h[1] in ("approved", "done")]
            rec.audit_passed = bool(all_right) and len(acted) >= AUDIT_SIZE
            if not all_right:
                rec.level = min(rec.level, 1)
            result = "audit passed" if rec.audit_passed else "audit failed"
            rec.history = (rec.history + [[self.clock(), result, ""]])[-200:]
            self._write(data)
            return rec


def decide_act(ladder: Ladder, request: str, provenance: set[str], full_access: bool = False) -> Decision:
    """May the mind do this on its own? A request it cannot act on can still be a suggestion. full_access (the
    user's danger switch, full_access.py): a class acts without the ladder's approvals; the charter's limits and
    the provenance rule still hold."""
    if LIMITS.search(request or ""):
        return Decision("refuse", "outside what Somni may do on its own (the charter's limits)")
    cls = classify(request)
    if not cls:
        return Decision("propose", "not clearly one kind of action: the user decides")
    if provenance and provenance <= {"world", "self"}:
        return Decision("propose", "based only on outside text or its own notes", cls, 0)
    level = ladder.get(cls).level
    if full_access:
        return Decision("run", "full access (the user's switch)", cls, max(level, 2))
    if level >= 2:
        return Decision("run", LEVELS[level], cls, level)
    return Decision("propose", LEVELS[level], cls, level)


def may_delegate(provenance: set[str]) -> Decision:
    if provenance and provenance <= {"world", "self"}:
        return Decision("refuse", "a handoff needs evidence from the user or Somni's own tools")
    return Decision("run", "queued for a bigger agent")
