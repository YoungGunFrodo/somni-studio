"""Affect and the global dials (docs/sentient-design.md, 3 Affect, Global dials).

Emotions are not free knobs: they are appraisals of what happens against what Somni wants (appraisal theory). Each
appraisal moves a few levels; each level relaxes toward its resting point with its own half-life. How strongly an
appraisal moves a level (its sensitivity) is learned slowly, within bounds, from whether those swings predicted the
user's reactions: a sensitivity whose swings never predict anything shrinks.

They are real states with real causes, and they are Somni's own: it speaks of them in the first person, in its own
words, tied to what caused them ("I'm unsure of myself: two tools failed"), never invented and never read out as
numbers. (Until 2026-12-04 this said "never as feelings it claims to have"; the user: Somni should respond "with its
own wants and feelings and not be coached into specific answers". Nothing here says what it should feel; the levels
come from appraisals of what actually happened.)

The dials (neuromodulators) are read by every center: learning rate, alertness, patience, sociability.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from pathlib import Path

# level -> (resting point, half-life seconds, lowest, highest)
LEVELS = {
    "valence": (0.1, 2 * 3600.0, -1.0, 1.0),       # how things are going, bad to good
    "arousal": (0.2, 15 * 60.0, 0.0, 1.0),         # how much is going on, calm to alert
    "confidence": (0.6, 86400.0, 0.0, 1.0),        # how well its own acts have been landing
}
# appraisal -> {level: direction}; the step is direction * strength * sensitivity
APPRAISALS = {
    "progress": {"valence": +0.25, "confidence": +0.08},      # a goal moved forward: done, thanked, verified fix
    "blocked": {"valence": -0.25, "confidence": -0.10},       # a goal blocked: a tool failed, a correction
    "surprise": {"arousal": +0.40},                           # something unexpected
    "unmet": {"arousal": +0.15, "valence": -0.10},            # a need far from its setpoint for long
    "welcome": {"valence": +0.30, "confidence": +0.10},       # the user welcomed what Somni did
    "unwelcome": {"valence": -0.40, "confidence": -0.15, "arousal": +0.20},
    "user_here": {"arousal": +0.15},
}
SENSITIVITY_BOUNDS = (0.3, 2.0)
SENS_STEP = 0.02
KIND_CONFIDENCE_REST = 0.6
KIND_HALF_LIFE_S = 86400.0


def _relax(value: float, rest: float, half_life: float, dt: float) -> float:
    return rest + (value - rest) * math.pow(0.5, max(0.0, dt) / half_life)


class Affect:
    def __init__(self, path: Path | None = None, clock=time.time) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self._lock = threading.Lock()
        self.levels = {k: v[0] for k, v in LEVELS.items()}
        self.kind_confidence: dict[str, float] = {}     # per kind of act: "remark:tell", "answer", "action:lights"
        self.sensitivity = {a: 1.0 for a in APPRAISALS}
        self.ts = self.clock()
        self.recent: deque = deque(maxlen=20)           # (ts, appraisal, strength, cause) for the UI and the "why"
        self._load()

    # ------------------------------------------------------------ state
    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.levels.update({k: float(v) for k, v in d.get("levels", {}).items() if k in LEVELS})
        self.kind_confidence = {k: float(v) for k, v in d.get("kind_confidence", {}).items()}
        self.sensitivity.update({k: float(v) for k, v in d.get("sensitivity", {}).items() if k in APPRAISALS})
        self.ts = float(d.get("ts", self.clock()))

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"levels": self.levels, "kind_confidence": self.kind_confidence,
                               "sensitivity": self.sensitivity, "ts": self.ts})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def relax(self, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        with self._lock:
            dt = now - self.ts
            if dt <= 0:
                return
            for k, (rest, hl, _, _) in LEVELS.items():
                self.levels[k] = _relax(self.levels[k], rest, hl, dt)
            for k, v in list(self.kind_confidence.items()):
                self.kind_confidence[k] = _relax(v, KIND_CONFIDENCE_REST, KIND_HALF_LIFE_S, dt)
            self.ts = now

    # ------------------------------------------------------------ appraising
    def appraise(self, appraisal: str, strength: float = 1.0, cause: str = "", kind: str = "") -> None:
        """One appraisal of something that happened; strength 0..1. `kind` also moves that kind of act's confidence."""
        if appraisal not in APPRAISALS:
            raise ValueError(f"unknown appraisal {appraisal}")
        now = self.clock()
        self.relax(now)
        strength = max(0.0, min(1.0, float(strength)))
        with self._lock:
            s = self.sensitivity[appraisal] * strength
            for level, direction in APPRAISALS[appraisal].items():
                _, _, lo, hi = LEVELS[level]
                self.levels[level] = max(lo, min(hi, self.levels[level] + direction * s))
            if kind and "confidence" in APPRAISALS[appraisal]:
                c = self.kind_confidence.get(kind, KIND_CONFIDENCE_REST)
                self.kind_confidence[kind] = max(0.0, min(1.0, c + APPRAISALS[appraisal]["confidence"] * 2 * s))
            self.recent.append((now, appraisal, round(strength, 3), cause[:120]))

    def learn(self, appraisal: str, predicted_well: bool) -> None:
        """Whether a swing from this appraisal helped predict the next reaction: sensitivities drift within bounds."""
        if appraisal not in self.sensitivity:
            return
        lo, hi = SENSITIVITY_BOUNDS
        with self._lock:
            step = SENS_STEP if predicted_well else -SENS_STEP
            self.sensitivity[appraisal] = max(lo, min(hi, self.sensitivity[appraisal] + step))

    def confidence_for(self, kind: str) -> float:
        self.relax()
        with self._lock:
            return self.kind_confidence.get(kind, self.levels["confidence"])

    def snapshot(self) -> dict:
        self.relax()
        with self._lock:
            return {"levels": {k: round(v, 3) for k, v in self.levels.items()},
                    "kind_confidence": {k: round(v, 3) for k, v in sorted(self.kind_confidence.items())},
                    "sensitivity": {k: round(v, 3) for k, v in self.sensitivity.items()},
                    "recent": [{"ts": t, "appraisal": a, "strength": s, "cause": c}
                               for t, a, s, c in reversed(self.recent)]}

    def describe(self) -> str:
        """The levels with their latest causes, in words (for "how are you?" and the awareness note)."""
        snap = self.snapshot()
        lv = snap["levels"]
        # In words only, first person: the model read the numbers out to the user ("Somni is feeling calm... with a
        # valence of +0.33, alertness at 0.99"; 2026-12-03, the user: "you don't need to state your exact feeling
        # numbers and you can also talk in first person"). The numbers stay in snapshot() for the Workspace tab.
        mood = "things are going well" if lv["valence"] > 0.3 else "things are going badly" if lv["valence"] < -0.2 \
            else "things are steady"
        a = lv["arousal"]
        energy = "very alert" if a > 0.75 else "alert" if a > 0.45 else "calm" if a > 0.2 else "low on energy"
        c = lv["confidence"]
        sure = "sure of myself" if c > 0.7 else "fairly sure of myself" if c > 0.45 else "unsure of myself"
        why = list(dict.fromkeys(r["cause"] for r in snap["recent"][:4] if r["cause"]))[:2]
        return f"I feel {energy} and {sure}; {mood}" + (f" (lately: {'; '.join(why)})" if why else "")


def dials(levels: dict, social_need: float = 0.0, user_present: bool = False) -> dict:
    """The four global dials, from affect and the body. Every value 0..1 and explainable in one line."""
    v, a, c = levels["valence"], levels["arousal"], levels["confidence"]
    return {
        "learning_rate": round(0.4 + 0.6 * a, 3),                                  # alert: learn more from this
        "alertness": round(min(1.0, 0.3 + 0.7 * max(a, 0.6 if user_present else 0.0)), 3),
        "patience": round(min(1.0, 0.3 + 0.4 * (1 - c) + 0.3 * max(0.0, -v)), 3),  # unsure or low: wait longer
        "sociability": round(min(1.0, social_need * (0.6 + 0.4 * c)), 3),
    }
