"""The global workspace: many centers, one stage, a broadcast (docs/sentient-design.md, 2).

Each center runs cheap code (no model, no GPU) and may propose something for the stage. Every tick the strongest
proposal competes with the current focus, which keeps a fading bonus so attention does not flicker; it must beat the
focus by a margin to take the stage. The winner is broadcast to every center (an in-process call) and logged with all
its competitors, which is what the UI's "why?" shows. A few recent winners stay in working memory and fade.

Nothing here waits for the model. A winner that needs words is handed to `on_conscious` (the existing mind or chat).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

log = logging.getLogger(__name__)

FOCUS_BONUS = 0.15          # the current focus's head start, fading with FOCUS_HALF_LIFE_S
FOCUS_HALF_LIFE_S = 30.0
FOCUS_FADE_S = 60.0         # the focus's own strength halves this often (found in a live run on 2026-12-03: without
                            # it, one strong alert held the stage for good and nothing weaker was ever noticed)
MARGIN = 0.05               # a newcomer must beat the focus (with its bonus) by this much
MIN_SALIENCE = 0.2          # below this nothing takes the stage (idle: the default mode may muse)
PROPOSAL_TTL_S = 60.0       # a proposal not chosen within this long is dropped
WM_SIZE = 5                 # working memory: the last few winners that still matter
WM_HALF_LIFE_S = 300.0
WM_FLOOR = 0.1              # a working-memory item that fades below this is forgotten
LOG_SIZE = 200


@dataclass
class Proposal:
    center: str
    kind: str                       # e.g. "event", "tired", "drive", "job-due", "request"
    content: str                    # one plain line: what this is about
    salience: float                 # 0..1
    key: str = ""                   # the same key again refreshes, it is not news ("event:door:open")
    cites: tuple = ()               # journal event ids or memory ids it rests on
    needs_words: bool = False       # the conscious layer should think or speak about it
    ts: float = 0.0
    data: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.salience = max(0.0, min(1.0, float(self.salience)))
        self.key = self.key or f"{self.center}:{self.kind}:{self.content[:80]}"

    def to_wire(self) -> dict:
        d = asdict(self)
        d["salience"] = round(self.salience, 3)
        d["cites"] = list(self.cites)
        return d


@dataclass
class Broadcast:
    id: int
    ts: float
    item: Proposal
    score: float                    # the winner's salience at the moment it won
    competitors: list               # [(center, kind, content, salience)], strongest first, the winner excluded
    replaced: str = ""              # the focus it took over from ("" when the stage was empty)

    def to_wire(self) -> dict:
        return {"id": self.id, "ts": self.ts, "item": self.item.to_wire(), "score": round(self.score, 3),
                "competitors": [{"center": c, "kind": k, "content": t, "salience": round(s, 3)}
                                for c, k, t, s in self.competitors], "replaced": self.replaced}


class Center:
    """A part of the unconscious layer. Subclasses override what they need; every call must be quick (ms)."""

    name = "center"

    def update(self, now: float) -> None:
        """Refresh this center's own state."""

    def propose(self, now: float) -> list[Proposal]:
        return []

    def receive(self, broadcast: Broadcast) -> None:
        """React to what just took the stage."""

    def state(self) -> dict:
        """What the UI shows for this center."""
        return {}


class Workspace:
    def __init__(self, centers: list[Center], clock: Callable[[], float] = time.time,
                 on_broadcast: Callable[[Broadcast], None] | None = None,
                 on_conscious: Callable[[Broadcast], None] | None = None) -> None:
        self.centers = list(centers)
        self.clock = clock
        self.on_broadcast = on_broadcast
        self.on_tick: Callable[[dict], None] | None = None   # every look, for the brain view
        self.last_proposals: list[dict] = []
        self.last_proposals_ts: float | None = None
        self.on_conscious = on_conscious
        self.focus: Proposal | None = None
        self.focus_ts = 0.0
        self.focus_score = 0.0
        self.working: deque = deque(maxlen=WM_SIZE)       # (Proposal, salience at entry, ts)
        self.log: deque = deque(maxlen=LOG_SIZE)
        self.pending: dict[str, Proposal] = {}           # injected from outside (a chat message), by key
        self.ticks = 0
        self.tick_ms = 0.0                                 # running mean of how long one tick takes
        self.tick_ms_max = 0.0
        self._next_id = 1
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.interval: Callable[[], float] = lambda: 1.0
        self.active: Callable[[], bool] = lambda: True   # the setting, read each tick (switching needs no restart)
        self.errors: dict[str, int] = {}

    # ------------------------------------------------------------ the tick
    def inject(self, proposal: Proposal) -> None:
        """Something from outside the centers (the user talking): competes at the next tick, which comes at once."""
        proposal.ts = proposal.ts or self.clock()
        with self._lock:
            self.pending[proposal.key] = proposal
        self._wake.set()

    def focus_strength(self, now: float) -> float:
        if self.focus is None:
            return 0.0
        age = max(0.0, now - self.focus_ts)
        return (self.focus_score * math.pow(0.5, age / FOCUS_FADE_S)
                + FOCUS_BONUS * math.pow(0.5, age / FOCUS_HALF_LIFE_S))

    def _call(self, center: Center, what: str, *args):
        try:
            return getattr(center, what)(*args)
        except Exception:
            self.errors[center.name] = self.errors.get(center.name, 0) + 1
            if self.errors[center.name] <= 3:
                log.exception("workspace center %s failed in %s", center.name, what)
            return None

    def tick(self, now: float | None = None) -> Broadcast | None:
        started = time.perf_counter()
        now = self.clock() if now is None else now
        with self._lock:
            proposals: list[Proposal] = []
            for c in self.centers:
                self._call(c, "update", now)
                for p in self._call(c, "propose", now) or []:
                    p.ts = p.ts or now
                    proposals.append(p)
            proposals += list(self.pending.values())
            self.pending.clear()
            proposals = [p for p in proposals if now - p.ts <= PROPOSAL_TTL_S]
            # What every center offered this tick, for the UI's flow into the stage (not used to decide).
            self.last_proposals = [{"center": p.center, "kind": p.kind, "content": p.content[:200],
                                    "salience": round(p.salience, 3)}
                                   for p in sorted(proposals, key=lambda p: -p.salience)[:24]]
            self.last_proposals_ts = now
            self._fade_working(now)
            winner = self._choose(proposals, now)
            out = None
            if winner is not None:
                out = self._broadcast(winner, proposals, now)
        ms = (time.perf_counter() - started) * 1000
        if self.on_tick is not None:
            try:
                with self._lock:
                    focus = self.focus.to_wire() if self.focus is not None else None
                    strength = round(self.focus_strength(now), 3) if self.focus is not None else 0.0
                self.on_tick({"proposals": list(self.last_proposals), "focus": focus, "strength": strength})
            except Exception:
                log.exception("the workspace tick listener failed")
        self.ticks += 1
        self.tick_ms += (ms - self.tick_ms) / min(self.ticks, 100)
        self.tick_ms_max = max(self.tick_ms_max, ms)
        if out is not None:
            for fn in (self.on_broadcast, self.on_conscious if out.item.needs_words else None):
                if fn is not None:
                    try:
                        fn(out)
                    except Exception:
                        log.exception("a workspace broadcast handler failed")
        return out

    def _choose(self, proposals: list[Proposal], now: float) -> Proposal | None:
        best = max(proposals, key=lambda p: p.salience, default=None)
        if best is None or best.salience < MIN_SALIENCE:
            return None
        if self.focus is not None and best.key == self.focus.key:
            # The same thing again refreshes the focus; it is not news and is not broadcast again.
            self.focus_score, self.focus_ts = best.salience, now
            return None
        if best.salience < self.focus_strength(now) + MARGIN:
            return None
        return best

    def _broadcast(self, winner: Proposal, proposals: list[Proposal], now: float) -> Broadcast:
        others = sorted((p for p in proposals if p is not winner), key=lambda p: -p.salience)
        b = Broadcast(self._next_id, now, winner, winner.salience,
                      [(p.center, p.kind, p.content, p.salience) for p in others[:8]],
                      self.focus.content if self.focus is not None else "")
        self._next_id += 1
        self.focus, self.focus_ts, self.focus_score = winner, now, winner.salience
        self.working = deque([w for w in self.working if w[0].key != winner.key], maxlen=WM_SIZE)
        self.working.append((winner, winner.salience, now))
        self.log.append(b)
        for c in self.centers:
            self._call(c, "receive", b)
        return b

    def _fade_working(self, now: float) -> None:
        keep = [w for w in self.working if w[1] * math.pow(0.5, (now - w[2]) / WM_HALF_LIFE_S) >= WM_FLOOR]
        self.working = deque(keep, maxlen=WM_SIZE)
        if self.focus is not None and self.focus_strength(now) < WM_FLOOR:
            self.focus = None                       # the stage empties when its content has faded

    # ------------------------------------------------------------ reading it
    def working_memory(self, now: float | None = None) -> list[dict]:
        now = self.clock() if now is None else now
        with self._lock:
            return [{"content": p.content, "center": p.center, "kind": p.kind,
                     "strength": round(s * math.pow(0.5, (now - ts) / WM_HALF_LIFE_S), 3)}
                    for p, s, ts in reversed(self.working)]

    def snapshot(self, limit: int = 50) -> dict:
        now = self.clock()
        with self._lock:
            return {
                "focus": self.focus.to_wire() if self.focus is not None else None,
                "focus_strength": round(self.focus_strength(now), 3),
                "working": self.working_memory(now),
                "centers": {c.name: self._call(c, "state") or {} for c in self.centers},
                "broadcasts": [b.to_wire() for b in list(self.log)[-limit:]][::-1],
                "tick_ms": round(self.tick_ms, 3), "tick_ms_max": round(self.tick_ms_max, 3),
                "ticks": self.ticks, "errors": dict(self.errors),
                "proposals": list(getattr(self, "last_proposals", [])),
                "proposals_ts": getattr(self, "last_proposals_ts", None),
            }

    # ------------------------------------------------------------ running
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="workspace", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self.active():
                    self.tick()
            except Exception:
                log.exception("workspace tick failed")
            self._wake.wait(timeout=max(0.05, float(self.interval())))
            self._wake.clear()
