"""Learning when to talk (the user's request, 2026-11-22).

Every remark Somni starts is said in some kind of moment ("just talked|evening", "using the
PC|morning", "seen|afternoon", "away|night"; presence.py). Whether the user then engaged (answered
the remark, or talked to Somni within ENGAGE_S) is recorded for that moment. Each moment keeps a
Beta distribution of the chance of a reply; Somni draws from it (Thompson sampling), so it keeps
trying moments it knows little about and settles on the ones that work for this user.

Priors encode the obvious before any data: right after a conversation is a good moment, while
the user is at the PC is fair, when only a sensor saw them is unsure, at night is poor. Gaming is
never a moment (presence.Moment.reachable).

What is said matters as well as when (PRISM, arXiv 2602.01532: speak when the chance the user welcomes it is
high enough for what it is worth). Each kind of remark (tell, ask, ...) keeps its own counts in each moment,
starting from what the moment as a whole has learned (KIND_PRIOR_N remarks' worth), so a kind with little data
behaves like its moment and one with data moves away from it. A remark the user dislikes or snoozes ("not now")
counts against its moment; until 2026-11-30 any answer counted for it, snooze included.
"""
from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path

ENGAGE_S = 600                       # a reply within 10 minutes counts as engaging
MIN_GAP_S = 45 * 60                  # between two remarks Somni starts itself
PRIORS = {"just talked": (3.0, 1.0), "using the PC": (2.0, 2.0), "seen": (1.5, 2.0), "away": (1.0, 4.0)}
NIGHT_PRIOR = (1.0, 6.0)
KIND_PRIOR_N = 4.0                   # how many remarks' worth the moment's chance counts for a kind of remark
UNWELCOME = ("disliked", "snooze")   # answers that say the remark was not wanted (then)


class Timing:
    def __init__(self, path: Path, clock=time.time, rng: random.Random | None = None) -> None:
        self.path, self.clock = Path(path), clock
        self.rng = rng or random.Random()  # noqa: S311 - choosing moments, not a secret
        self._lock = threading.Lock()

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"moments": {}, "pending": {}, "last_started": 0.0}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def prior(key: str) -> tuple[float, float]:
        context, _, part = key.partition("|")
        if part == "night":
            return NIGHT_PRIOR
        return PRIORS.get(context, (1.0, 3.0))

    def counts(self, key: str, data: dict | None = None) -> tuple[float, float]:
        data = data or self._read()
        a0, b0 = self.prior(key)
        m = data["moments"].get(key, {"yes": 0, "no": 0})
        return a0 + m["yes"], b0 + m["no"]

    def kind_counts(self, key: str, kind: str | None, data: dict | None = None) -> tuple[float, float]:
        """The moment's counts, or for a kind of remark: the moment's chance as a prior worth KIND_PRIOR_N
        remarks, plus that kind's own outcomes in this moment."""
        data = data or self._read()
        a, b = self.counts(key, data)
        if not kind:
            return a, b
        n0 = min(a + b, KIND_PRIOR_N)
        m = data["moments"].get(f"{key}#{kind}", {"yes": 0, "no": 0})
        return a / (a + b) * n0 + m["yes"], b / (a + b) * n0 + m["no"]

    def chance(self, key: str, kind: str | None = None) -> float:
        a, b = self.kind_counts(key, kind)
        return a / (a + b)

    def good_moment(self, key: str, value: float = 0.5, started_by_somni: bool = True,
                    kind: str | None = None) -> bool:
        """Draw from what Somni has learned about this kind of moment (and this kind of remark in it); a valuable
        remark needs less."""
        with self._lock:
            data = self._read()
            if started_by_somni and self.clock() - data.get("last_started", 0.0) < MIN_GAP_S:
                return False
            a, b = self.kind_counts(key, kind, data)
        return self.rng.betavariate(a, b) * (0.5 + value) >= 0.5

    def said(self, item_id: str, key: str, started_by_somni: bool, kind: str | None = None) -> None:
        with self._lock:
            data = self._read()
            data["pending"][item_id] = {"key": key, "at": self.clock(), "kind": kind}
            if started_by_somni:
                data["last_started"] = self.clock()
            self._write(data)

    def engaged(self, item_id: str | None = None, welcome: bool = True) -> list[str]:
        """The user answered a remark (item_id) or talked to Somni (None: every remark said recently). `welcome`
        False: the answer was that it was not wanted (UNWELCOME), which counts against the moment."""
        with self._lock:
            data = self._read()
            done = [i for i, p in data["pending"].items()
                    if (item_id is None or i == item_id) and self.clock() - p["at"] <= ENGAGE_S]
            for i in done:
                p = data["pending"].pop(i)
                self._count(data, p["key"], welcome, p.get("kind"))
            self._write(data)
            return done

    def expire(self) -> list[str]:
        """Remarks nobody reacted to in time: those moments were not good ones."""
        with self._lock:
            data = self._read()
            old = [i for i, p in data["pending"].items() if self.clock() - p["at"] > ENGAGE_S]
            for i in old:
                p = data["pending"].pop(i)
                self._count(data, p["key"], False, p.get("kind"))
            if old:
                self._write(data)
            return old

    @staticmethod
    def _count(data: dict, key: str, yes: bool, kind: str | None = None) -> None:
        for k in (key, f"{key}#{kind}") if kind else (key,):
            m = data["moments"].setdefault(k, {"yes": 0, "no": 0})
            m["yes" if yes else "no"] += 1

    def summary(self) -> dict:
        data = self._read()
        keys = sorted({k for k in data["moments"] if "#" not in k} | {f"{c}|{p}" for c in PRIORS for p in ("morning", "afternoon", "evening")})
        return {k: {"chance": round(self.chance(k), 3), **data["moments"].get(k, {"yes": 0, "no": 0})} for k in keys}
