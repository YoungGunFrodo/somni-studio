"""Now: what is going on, kept as one running picture (the user, 2026-11-30: "fully think through how senses are
integrated and how the model is interpreting that information").

Why (measured 2026-11-30, the week before): every percept was its own happening and its own thought ("a cup came
into view", "the display is buffering"), so the model restated them one at a time: of ~4,100 thoughts 145 were kept,
and everything Somni said by itself was a greeting or "What can I do for you, sir?". It missed what the percepts meant
together: the living room display was playing an oven-igniter repair video.

How a person does it, and so this does (event segmentation, predictive processing): keep one picture of the moment
(who is here, what they are doing, what is playing, what it sounds like, for how long) and let each new percept
either fit it, and only refresh it (habituation: the same activity seen again is not news), or break it. A break is a
boundary: the stretch before it closes as one episode ("14:05-14:45: the user was watching an oven repair video on the
living room display") and one happening about the whole new situation goes to the mind, which thinks once about what
is going on and whether a word would help. Percepts still go to the journal as the record, at a low attention.

Code keeps the picture; what it means is the model's (situations.py "now"). The picture is also one line in every
chat answer (engine/providers.py), so Somni answers knowing what is going on.
"""
from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .scene import same_scene

THINK_GAP_S = 300.0            # a thought about a new situation at most this often
THINK_PER_HOUR = 6
EPISODE_MIN_S = 180.0          # a shorter stretch is not an episode of its own
STALE_S = 1800.0               # a reading this old is left out of the picture
SCENE_PREFIX = "at the camera: "
ARRIVED = re.compile(r"^(?P<who>.+?) arrived at the camera\b")


@dataclass
class Slot:
    value: str
    since: float
    seen: float


@dataclass
class Boundary:
    change: str                                   # what broke the picture, in words
    episode: str = ""                             # the stretch it closed, if long enough
    think: bool = False                           # worth a thought now (rate-limited)


@dataclass
class Now:
    clock: Callable[[], float] = time.time
    moment: Callable[[], object] | None = None    # presence.Moment: using the PC, gaming, away
    activity: Slot | None = None                  # what the camera shows going on
    who: Slot | None = None                       # who arrived at the camera
    sound: Slot | None = None                     # the kind of sound around
    media: dict = field(default_factory=dict)     # player name -> Slot (what it plays)
    _episode_start: float = 0.0
    _closing: str = ""
    _thoughts: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ------------------------------------------------------------ percepts in
    def observe(self, kind: str, name: str, state: str, text: str) -> Boundary | None:
        """A percept from a sense (its kind and name, its reading now, what it said). None: it fits the picture."""
        now = self.clock()
        with self._lock:
            if not self._episode_start:
                self._episode_start = now
            self._closing = self._episode(now)            # the stretch so far, before this percept changes it
            if text.startswith(SCENE_PREFIX):
                seen = text[len(SCENE_PREFIX):].strip().rstrip(".")
                old = self.activity
                if old is not None and same_scene(seen, old.value) and now - old.seen < STALE_S:
                    old.seen = now
                    return None
                self.activity = Slot(seen, now, now)
                if old is None or now - old.seen >= STALE_S:
                    return self._boundary(f"the camera now shows: {seen}", now)
                return self._boundary(f"what the camera shows changed: it was \"{old.value}\", now \"{seen}\"", now)
            m = ARRIVED.search(text)
            if m:
                self.who = Slot(m.group("who"), now, now)
                return self._boundary(f"{m.group('who')} arrived at the camera", now)
            if kind == "media":
                playing = _playing(state)
                old = self.media.get(name)
                if old is not None and old.value == playing:
                    old.seen = now
                    return None
                if not playing and old is None:
                    return None
                if playing:
                    self.media[name] = Slot(playing, now, now)
                    return self._boundary(f"{name} started playing: {playing}", now)
                self.media.pop(name, None)
                return self._boundary(f"{name} stopped playing {old.value}", now)
            if kind == "microphone":
                value = state.lower()
                if self.sound is None or self.sound.value != value:
                    self.sound = Slot(value, now, now)   # it colours the picture; alone it is not a new situation
                else:
                    self.sound.seen = now
                return None
            return None

    def _episode(self, now: float) -> str:
        if now - self._episode_start < EPISODE_MIN_S:
            return ""
        return self._episode_line(self._episode_start, now)

    def _boundary(self, change: str, now: float) -> Boundary:
        episode = self._closing
        self._episode_start = now
        self._thoughts = [t for t in self._thoughts if now - t < 3600]
        think = (not self._thoughts or now - self._thoughts[-1] >= THINK_GAP_S) and len(self._thoughts) < THINK_PER_HOUR
        if think:
            self._thoughts.append(now)
        return Boundary(change, episode, think)

    def _episode_line(self, start: float, end: float) -> str:
        parts = self._parts(end, with_times=False)
        if not parts:
            return ""
        return f"Episode {time.strftime('%H:%M', time.localtime(start))}-{time.strftime('%H:%M', time.localtime(end))}: " \
               + "; ".join(parts)

    # ------------------------------------------------------------ the picture out
    def _parts(self, now: float, with_times: bool = True) -> list[str]:
        def since(slot: Slot) -> str:
            mins = int((now - slot.since) // 60)
            return f" (for {mins} min)" if with_times and mins >= 1 else ""
        parts = []
        if self.activity is not None and now - self.activity.seen < STALE_S:
            parts.append(f"at the camera: {self.activity.value}{since(self.activity)}")
        for name, slot in self.media.items():
            if now - slot.seen < 4 * STALE_S:
                parts.append(f"{name} is playing {slot.value}{since(slot)}")
        if self.sound is not None and now - self.sound.seen < STALE_S and self.sound.value not in ("off", "busy"):
            parts.append(f"sound near the PC: {self.sound.value}{since(self.sound)}")
        return parts

    def line(self) -> str:
        """The picture in one line ("" when nothing is known), for a thought and for every chat answer."""
        now = self.clock()
        with self._lock:
            parts = self._parts(now)
        pc = ""
        if self.moment is not None:
            try:
                pc = _presence(self.moment())
            except Exception:
                pc = ""
        parts = ([pc] if pc else []) + parts
        return ("Right now: " + "; ".join(parts) + ".") if parts else ""


def _presence(m) -> str:
    """Where the user is, from the moment's own readings (its one-word context hides some: "just talked" outranks
    "using the PC", and "seen" said nothing at all)."""
    from .presence import SEEN_S
    if getattr(m, "gaming", False):
        return "the user is playing a game"
    if getattr(m, "using_pc", False):
        return "the user is using the PC"
    seen = getattr(m, "seen_s", None)
    if seen is not None and seen < SEEN_S:
        mins = int(seen // 60)
        return "the user is in view of the camera" if mins < 1 else f"the user was seen by the camera {mins} min ago"
    return "nobody is at the PC"


def _playing(state: str) -> str:
    """What a media player's reading says it plays ("" when it plays nothing)."""
    low = state.lower()
    if not low or low.startswith(("off", "idle", "standby", "unavailable", "paused")):
        return ""
    m = re.search(r", playing (.+?)(?: \(was [^)]*\))?$", state)     # senses.ha_reading: "<state>, playing <title>"
    return m.group(1).strip() if m else ""
