"""Surprise from counting, no model (docs/sentient-design.md, 3 Senses).

For each kind of happening ("event:door:open"), counts by hour of the day, fading slowly (half-life 28 days) so the
picture follows a changing routine. Two parts:

  novelty       = 1 / (1 + times seen at all)                   never seen before: 1
  odd hour      = 1 - min(1, seen at this hour / average hour)   the door at 6 pm (usual): 0; at 3 am: ~1
                  (this hour is smoothed with its neighbours: 17:59 and 18:01 are the same routine)
  surprise      = novelty + (1 - novelty) * confidence * odd hour,   confidence = seen / (seen + 10)

So the first few sightings are surprising because they are new, and the hour only counts once there is a routine to
break. Counts are kept in a JSON file and saved at most every SAVE_EVERY_S.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import threading
import time
from pathlib import Path

HALF_LIFE_S = 28 * 86400
CONFIDENT_AT = 10.0
SAVE_EVERY_S = 60.0
MAX_KEYS = 2000


class Tallies:
    def __init__(self, path: Path | None = None, clock=time.time,
                 hour_of=lambda ts: dt.datetime.fromtimestamp(ts).hour) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self.hour_of = hour_of
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}          # key -> {"ts": last update, "h": [24 counts]}
        self._saved = 0.0
        if self.path is not None and self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8")).get("keys", {})
            except (OSError, ValueError):
                self._data = {}

    def _decayed(self, key: str, now: float) -> list[float]:
        rec = self._data.get(key)
        if rec is None:
            return [0.0] * 24
        f = math.pow(0.5, max(0.0, now - rec["ts"]) / HALF_LIFE_S)
        return [c * f for c in rec["h"]]

    def surprise(self, key: str, ts: float | None = None) -> float:
        """How surprising one more of `key` is at time ts, before counting it."""
        ts = self.clock() if ts is None else ts
        with self._lock:
            h = self._decayed(key, ts)
        total = sum(h)
        novelty = 1.0 / (1.0 + total)
        if total <= 0:
            return 1.0
        hour = self.hour_of(ts)
        here = h[hour] + 0.5 * (h[(hour - 1) % 24] + h[(hour + 1) % 24])
        average = 2.0 * total / 24.0                  # the same smoothing applied to an even spread
        odd = 1.0 - min(1.0, here / average) if average > 0 else 1.0
        confidence = total / (total + CONFIDENT_AT)
        return round(min(1.0, novelty + (1.0 - novelty) * confidence * odd), 3)

    def observe(self, key: str, ts: float | None = None) -> float:
        """Count one `key` at ts; returns its surprise (measured before counting it)."""
        ts = self.clock() if ts is None else ts
        s = self.surprise(key, ts)
        with self._lock:
            h = self._decayed(key, ts)
            h[self.hour_of(ts)] += 1.0
            self._data[key] = {"ts": ts, "h": [round(c, 4) for c in h]}
            if len(self._data) > MAX_KEYS:            # forget the kinds of happening not seen for longest
                for k, _ in sorted(self._data.items(), key=lambda kv: kv[1]["ts"])[:len(self._data) - MAX_KEYS]:
                    self._data.pop(k, None)
        self._maybe_save(ts)
        return s

    def count(self, key: str, ts: float | None = None) -> float:
        ts = self.clock() if ts is None else ts
        with self._lock:
            return round(sum(self._decayed(key, ts)), 3)

    def _maybe_save(self, now: float, force: bool = False) -> None:
        if self.path is None or (not force and now - self._saved < SAVE_EVERY_S):
            return
        with self._lock:
            text = json.dumps({"keys": self._data})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)
            self._saved = now
        except OSError:
            pass

    def save(self) -> None:
        self._maybe_save(self.clock(), force=True)
