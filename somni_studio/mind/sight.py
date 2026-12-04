"""Sight: what is in the room, from a fast detector (vision.Vision.things, D-FINE-M, 365 kinds, ~0.2 s on the CPU),
kept as a steady set of things so a flicker is not news (2026-12-03, the user: "is there not a lightweight object
detection model that can fill in a whole scene?").

A thing joins the steady set when it is seen clearly (>= ENTER) in ENTER_LOOKS of the last ENTER_OF looks, and
leaves only when it has not been seen even faintly (< LEAVE) for LEAVE_LOOKS looks in a row. A real change of the
steady set is what wakes the scene model (scene.SceneWatch): it describes the moment only when something changed,
not on a timer.

Measured 2026-12-03 (scripts/experiments/scene_changes.py): one plain threshold at 0.5 changed the set 38 times in
12 minutes, things near the line (bed, necklace, slippers) flickering in and out; the thresholds below come from
replaying recorded scores (scripts/experiments/sight_replay.py).

Only words and numbers are kept; the frame is dropped after each look.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

log = logging.getLogger(__name__)

# Replayed on 10 min of recorded scores at the live pace (a look per camera check, ~30 s): 4 changes, against 6
# looks for a 90 s timer and 38 flickers for one plain threshold; 3 of 3 to enter was slower to notice anything.
ENTER = 0.6
ENTER_LOOKS, ENTER_OF = 2, 3
LEAVE = 0.35
LEAVE_LOOKS = 3


class Steady:
    """The steady set of things from looks of {kind: confidence}. Pure, for tests and replay."""

    def __init__(self, enter: float = ENTER, enter_looks: int = ENTER_LOOKS, enter_of: int = ENTER_OF,
                 leave: float = LEAVE, leave_looks: int = LEAVE_LOOKS) -> None:
        self.enter, self.enter_looks, self.leave, self.leave_looks = enter, enter_looks, leave, leave_looks
        self.recent: deque[dict] = deque(maxlen=enter_of)
        self.things: set[str] = set()
        self._missing: dict[str, int] = {}

    def feed(self, scores: dict[str, float]) -> tuple[list[str], list[str]]:
        """One look; returns (came, went) for the steady set."""
        self.recent.append(scores)
        came = []
        for kind in {k for s in self.recent for k in s} - self.things:
            if sum(1 for s in self.recent if s.get(kind, 0.0) >= self.enter) >= self.enter_looks:
                came.append(kind)
        went = []
        for kind in self.things:
            if scores.get(kind, 0.0) < self.leave:
                self._missing[kind] = self._missing.get(kind, 0) + 1
                if self._missing[kind] >= self.leave_looks:
                    went.append(kind)
            else:
                self._missing.pop(kind, None)
        for kind in went:
            self.things.discard(kind)
            self._missing.pop(kind, None)
        self.things.update(came)
        return sorted(came), sorted(went)


class SightWatch:
    """Looks with the detector while someone is at the camera (fed frames by camera.WebcamPresence)."""

    def __init__(self, vision, enabled: Callable[[], bool], clock=time.time,
                 on_percept: Callable[[str], None] | None = None) -> None:
        self.vision, self.enabled, self.clock, self.on_percept = vision, enabled, clock, on_percept
        self.steady = Steady()
        self.changed_at = -1e12           # when the steady set last changed (after the first one was formed)
        self.looked_at = -1e12
        self.formed = False
        self.last_change: tuple[list[str], list[str]] = ([], [])
        self._lock = threading.Lock()

    def available(self) -> bool:
        return bool(self.vision is not None and self.vision.things_available())

    def active(self) -> bool:
        try:
            return self.available() and self.enabled()
        except Exception:
            return False

    def look(self, frame) -> tuple[list[str], list[str]]:
        """One look at a BGR frame; returns (came, went) for the steady set."""
        self.looked_at = self.clock()
        try:
            found = self.vision.things(frame)
        except Exception:
            log.exception("sight could not look")
            return [], []
        finally:
            del frame
        with self._lock:
            came, went = self.steady.feed({k: c for k, c, _b in found})
            if not self.formed:
                self.formed = bool(self.steady.things)
                return [], []                      # the first set is the room, not a change
            if came or went:
                self.changed_at = self.clock()
                self.last_change = (came, went)
        if (came or went) and self.on_percept is not None:
            parts = ([f"now in view: {', '.join(came)}"] if came else []) + \
                    ([f"gone from view: {', '.join(went)}"] if went else [])
            self.on_percept("at the camera, " + "; ".join(parts))
        return came, went

    def in_view(self) -> list[str]:
        with self._lock:
            return sorted(self.steady.things)

    def reset(self) -> None:
        """Nobody at the camera any more: the next visit starts a new set."""
        with self._lock:
            self.steady = Steady()
            self.formed = False
