"""The mind's working state, one small JSON file each in <home>/mind/ (design: Data layout).

  goals.json        goals and the agenda (design 4)
  queue.json        things to bring up: remarks, questions, proposals (design 13)
  skills.json       procedures that worked, with a check that proves it (design 9)
  strategies.json   ways of thinking, with their measured results and an archive of variants (design 12)
  handoffs.json     tasks for a bigger agent (design 15)
  predictions.json  what the user will probably ask, checked later (design 14)
  problems.json     things it could not work out yet: to look into in its free time, or with the teacher

All are data: the user can read, veto and delete every item (design principle 6).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


class JsonBook:
    """A list of dataclass items in one JSON file, written atomically."""
    item: type

    def __init__(self, path: Path, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.RLock()

    def _read(self) -> list:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        known = {f.name for f in fields(self.item)}
        return [self.item(**{k: v for k, v in r.items() if k in known}) for r in raw if isinstance(r, dict)]

    def _write(self, items: list) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(i) for i in items], indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> list:
        with self._lock:
            return self._read()

    def get(self, item_id: str):
        return next((i for i in self.all() if i.id == item_id), None)

    def add(self, item):
        with self._lock:
            items = self._read()
            items.append(item)
            self._write(items[-self.limit:])
        return item

    def update(self, item_id: str, **changes):
        with self._lock:
            items = self._read()
            for i in items:
                if i.id == item_id:
                    for k, v in changes.items():
                        setattr(i, k, v)
                    self._write(items)
                    return i
        return None

    def remove(self, item_id: str) -> bool:
        with self._lock:
            items = self._read()
            kept = [i for i in items if i.id != item_id]
            if len(kept) == len(items):
                return False
            self._write(kept)
            return True

    limit = 500


# ---------------------------------------------------------------- problems
@dataclass
class Problem:
    """Something it could not work out yet (2026-12-06, the user: when stuck it should "ask the teacher for help or
    log what it needs to investigate later", as a person would, instead of giving up). Logged by Somni itself
    (investigate_later), or when a goal about it stalls; worked on as a goal in its free time; taken to the teacher
    when that stalls too, whose reasoning is kept as a lesson."""
    id: str
    what: str                        # what is wrong or unknown, in its words
    tried: str = ""                  # what it checked already, and what that showed
    source: str = "self"             # self | user | stalled goal
    status: str = "open"             # open | asked | answered | solved
    goal_id: str = ""
    teacher: str = ""                # the teacher's reasoning, once asked
    request_id: str = ""             # the teacher's request (teacher/workshop.py)
    created: float = 0.0
    updated: float = 0.0


class ProblemBook(JsonBook):
    item = Problem

    def create(self, what: str, tried: str = "", source: str = "self", goal_id: str = "") -> Problem:
        now = self.clock()
        return self.add(Problem(new_id("p"), what.strip()[:400], tried.strip()[:1500], source, goal_id=goal_id,
                                created=now, updated=now))

    def open(self) -> list[Problem]:
        return [p for p in self.all() if p.status in ("open", "asked", "answered")]

    def for_goal(self, goal_id: str) -> Problem | None:
        return next((p for p in self.all() if goal_id and p.goal_id == goal_id), None)


# ---------------------------------------------------------------- goals
AGENDA_SIZE = 5
STALL_ATTEMPTS = 6                  # work steps without progress before a goal is parked
PARKED_DAYS = 7                     # parked this long: retired


@dataclass
class Goal:
    id: str
    text: str
    drive: str                       # care | competence | curiosity | upkeep | rapport | user
    cites: list = field(default_factory=list)
    provenance: list = field(default_factory=list)
    status: str = "active"           # active | parked | done | retired | vetoed
    value: float = 0.5               # expected value, moved by the ledger
    attempts: int = 0
    progress: list = field(default_factory=list)      # [ts, step summary]
    pinned: bool = False
    parent: str = ""
    created: float = 0.0
    updated: float = 0.0
    next_at: float = 0.0             # not worked on again before this
    steps: list = field(default_factory=list)         # read-only tool calls it made: a skill if it works


class GoalBook(JsonBook):
    item = Goal

    def create(self, text: str, drive: str, cites: list, provenance: list, value: float, parent: str = "") -> Goal:
        now = self.clock()
        return self.add(Goal(new_id("g"), text.strip()[:300], drive, cites, sorted(set(provenance)), value=value,
                             parent=parent, created=now, updated=now))

    def agenda(self) -> list[Goal]:
        active = [g for g in self.all() if g.status == "active"]
        active.sort(key=lambda g: (not g.pinned, g.drive != "user", -g.value))
        return active[:AGENDA_SIZE]

    def has_room(self) -> bool:
        return len([g for g in self.all() if g.status == "active"]) < AGENDA_SIZE

    def step(self, goal_id: str, summary: str, progressed: bool, wait_s: float = 1800) -> Goal | None:
        g = self.get(goal_id)
        if g is None:
            return None
        attempts = g.attempts + 1
        progress = (g.progress + [[self.clock(), summary[:200]]])[-20:]
        status = g.status
        if not progressed and attempts >= STALL_ATTEMPTS and not g.pinned and g.drive != "user":
            status = "parked"
        return self.update(goal_id, attempts=0 if progressed else attempts, progress=progress, status=status,
                           updated=self.clock(), next_at=self.clock() + wait_s)

    def tidy(self) -> None:
        """Parked goals retire after PARKED_DAYS; finished ones are kept for the record."""
        with self._lock:
            items = self._read()
            for g in items:
                if g.status == "parked" and self.clock() - g.updated > PARKED_DAYS * 86400:
                    g.status = "retired"
            self._write(items)


# ---------------------------------------------------------------- bring-up queue
@dataclass
class QueueItem:
    id: str
    kind: str                        # tell | ask | propose
    text: str
    cites: list = field(default_factory=list)
    provenance: list = field(default_factory=list)
    goal_id: str = ""
    thought_id: int | None = None
    urgent: bool = False
    value: float = 0.5
    request: str = ""                # propose: what to run if the user says yes
    action_class: str = ""
    memory_id: str = ""              # ask: an inferred memory waiting for the user's yes or no
    created: float = 0.0
    expires: float = 0.0
    status: str = "waiting"          # waiting | said | accepted | declined | liked | disliked | expired
    said_at: float = 0.0
    tries: int = 0                   # times it was brought up (a missed question is brought up again)
    about: str = ""                  # the person it is about ("unnamed person 1"), when its words do not say it


FRESH_HALF_LIFE_S = 6 * 3600


class Queue(JsonBook):
    item = QueueItem

    def waiting(self) -> list[QueueItem]:
        now = self.clock()
        items = self.all()
        out = []
        for i in items:
            if i.status == "waiting" and i.expires and now > i.expires:
                self.update(i.id, status="expired")
            elif i.status == "waiting":
                out.append(i)
        # What is happening now first, then fresher and more valuable things: an item's value halves every
        # FRESH_HALF_LIFE_S (a half-day-old question about lights came before the person at the camera).
        out.sort(key=lambda i: (not i.urgent, -i.value * 0.5 ** (max(0.0, now - i.created) / FRESH_HALF_LIFE_S),
                                i.created))
        return out

    def said_today(self) -> int:
        start = time.mktime(time.localtime(self.clock())[:3] + (0, 0, 0, 0, 0, -1))
        # A remark that went back in the queue as missed (nobody saw it) does not use up the day's remarks
        # (measured: three notifications at 7-8 am, unseen, used all three and kept Somni quiet all day).
        return len([i for i in self.all() if i.said_at >= start and not i.urgent and i.status != "waiting"])


# ---------------------------------------------------------------- skills
@dataclass
class Skill:
    id: str
    name: str
    when: str                        # the words a situation uses
    steps: list = field(default_factory=list)    # [{"tool": name, "args": {...}}]: read-only tool calls
    check: dict = field(default_factory=dict)    # {"tool": name, "args": {...}, "expect": "substring"}
    attempts: int = 0
    successes: int = 0
    last_ok: float = 0.0
    last_checked: float = 0.0
    source: str = ""                 # how it was learned (thought id, investigation)
    status: str = "active"           # active | retired


class SkillBook(JsonBook):
    item = Skill

    def matching(self, text: str, k: int = 3) -> list[Skill]:
        from .journal import words
        mine = words(text)
        scored = [(len(mine & words(s.when + " " + s.name)), s) for s in self.all() if s.status == "active"]
        return [s for n, s in sorted(scored, key=lambda x: -x[0]) if n][:k]


# ---------------------------------------------------------------- strategies (phase 4, redesigned)
@dataclass
class Strategy:
    id: str
    focus: str                       # consider | look-back | work | form | look-ahead
    text: str
    parent: str = ""
    trials: int = 0
    wins: float = 0.0                # checkable rewards only (adversarial review A5)
    status: str = "active"           # active | retired
    created: float = 0.0


class StrategyBook(JsonBook):
    item = Strategy


# ---------------------------------------------------------------- handoffs
@dataclass
class Handoff:
    id: str
    goal: str
    evidence: list = field(default_factory=list)
    tried: str = ""
    done_when: str = ""
    budget: str = "15 minutes, no spending"
    data_allowed: str = "only what is quoted here; no personal data, no secrets"
    goal_id: str = ""
    status: str = "waiting for a bigger agent"   # waiting... | sent | done | failed | cancelled
    result: str = ""
    verified: bool = False
    created: float = 0.0


class HandoffBook(JsonBook):
    item = Handoff


# ---------------------------------------------------------------- predictions
@dataclass
class Prediction:
    id: str
    text: str                        # what the user will probably ask
    words: list = field(default_factory=list)
    hour: int = 0
    due_from: float = 0.0
    due_to: float = 0.0
    status: str = "open"             # open | hit | miss
    evidence: list = field(default_factory=list)
    kind: str = "request"            # request: the user will ask it | sense: a sense will report it


class Predictions(JsonBook):
    item = Prediction
