"""How far along a sleep is, and roughly how long is left.

A sleep runs in stages (memory formation, lessons, tagging, training, dreaming, evaluation). Some
report their own progress (formation: conversations read; training: steps); the rest are timed.
The estimate comes from how long each stage took last time, per unit where the work scales
(seconds per conversation, per training step), so it improves after every sleep. A stage's pace is measured
between its own progress reports, never from when it began: training spends minutes loading the model and
building practice answers before step 1, and counting that as step time read 13 s a step instead of 6.5 at
step 100 (2026-11-23: "19 hours left" for a 7-hour run); that setup time is kept separately. Kept in
<home>/studio_sleep_times.json. A first sleep uses rough defaults for a 4B model on one GPU.
"""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path

STAGES = ("formation", "lessons", "checking", "tagging", "training", "dreaming", "evaluation")
FILE = "studio_sleep_times.json"
DEFAULTS = {"formation_per_item": 12.0, "formation_items": 20, "lessons": 30.0, "checking": 60.0, "tagging": 90.0,
            "training_per_step": 1.0, "training_steps": 1200, "training_setup": 300.0, "dreaming": 900.0,
            "evaluation": 600.0}
PER_UNIT = {"formation": ("formation_per_item", "formation_items"),
            "training": ("training_per_step", "training_steps")}
SMOOTH = 0.5                     # new measurement's share of the stored one


class SleepProgress:
    def __init__(self, home: Path | None = None, clock=time.time) -> None:
        self.home, self.clock = home, clock
        self.times = dict(DEFAULTS)
        if home is not None:
            try:
                stored = json.loads((Path(home) / FILE).read_text(encoding="utf-8"))
                self.times.update({k: float(v) for k, v in stored.items() if k in DEFAULTS})
            except (OSError, ValueError, TypeError):
                pass
        self.started = clock()
        self.stage = ""
        self.stage_started = self.started
        self.step = self.total = 0
        self.first: tuple[float, int] | None = None    # (when, step) of this stage's first progress report
        self.last: tuple[float, int] | None = None     # ... and of its latest
        self.done: dict[str, dict] = {}             # stage -> {"seconds", "units", "setup", "paced"}

    # ------------------------------------------------------------ events
    def begin(self, stage: str) -> None:
        if stage not in STAGES or stage == self.stage:
            return
        self._close()
        self.stage, self.stage_started, self.step, self.total = stage, self.clock(), 0, 0
        self.first = self.last = None

    def progress(self, stage: str, step: int, total: int) -> None:
        if stage != self.stage:
            self.begin(stage)
        self.step, self.total = step, total
        if step > 0:
            now = self.clock()
            if self.first is None:
                self.first = (now, step)
            self.last = (now, step)

    def end(self, stage: str) -> None:
        if stage == self.stage:
            self._close()
            self.stage = ""

    def _close(self) -> None:
        if self.stage and self.stage not in self.done:
            d = {"seconds": self.clock() - self.stage_started, "units": self.total}
            rate = self._rate()
            if rate is not None and self.first is not None:
                # Setup: the time before the first report less the steps it covered.
                d["setup"] = max(0.0, self.first[0] - self.stage_started - rate * self.first[1])
                d["paced"] = rate
            self.done[self.stage] = d

    def _rate(self) -> float | None:
        """Seconds per unit between this stage's first and latest progress reports."""
        if self.first is None or self.last is None or self.last[1] <= self.first[1]:
            return None
        return (self.last[0] - self.first[0]) / (self.last[1] - self.first[1])

    # ------------------------------------------------------------ the estimate
    def _expected(self, stage: str) -> float:
        if stage in PER_UNIT:
            rate, units = PER_UNIT[stage]
            n = self.total if stage == self.stage and self.total else self.times[units]
            return self.times[rate] * n + (self.times["training_setup"] if stage == "training" else 0.0)
        return self.times[stage]

    def estimate(self) -> dict:
        """{"fraction": 0..1, "left_s": seconds, "stage", "step", "total"}."""
        now = self.clock()
        current = STAGES.index(self.stage) if self.stage else -1
        last_done = max((STAGES.index(s) for s in self.done), default=-1)
        position = max(current, last_done)
        spent = sum(d["seconds"] for d in self.done.values())
        here_done = here_left = 0.0
        if self.stage:
            elapsed = now - self.stage_started
            expected = self._expected(self.stage)
            rate = self._rate()
            if self.total and self.step and rate is not None:
                since = now - self.last[0]
                here_left = max(rate * (self.total - self.step) - since, 0.0)   # its own pace, between reports
            elif self.total and self.step and self.stage in PER_UNIT:
                since = now - self.last[0] if self.last else 0.0
                here_left = max(self.times[PER_UNIT[self.stage][0]] * (self.total - self.step) - since, 0.0)
            else:
                here_left = max(expected - elapsed, 0.1 * expected)
            here_done = elapsed
        later = sum(self._expected(s) for s in STAGES[position + 1:])
        left = here_left + later
        total = spent + here_done + left
        return {"fraction": round(min(0.99, (spent + here_done) / total) if total else 0.0, 3),
                "left_s": int(left), "stage": self.stage, "step": self.step, "total": self.total,
                "elapsed_s": int(now - self.started)}

    # ------------------------------------------------------------ learning from this sleep
    def save(self) -> None:
        """After a finished sleep: remember how long each stage really took."""
        self._close()
        for stage, d in self.done.items():
            if stage in PER_UNIT:
                rate, units = PER_UNIT[stage]
                if d["units"]:
                    pace = d.get("paced") or d["seconds"] / d["units"]
                    self.times[rate] = self._blend(self.times[rate], pace)
                    self.times[units] = round(self._blend(self.times[units], d["units"]))
                    if stage == "training" and "setup" in d:
                        self.times["training_setup"] = self._blend(self.times["training_setup"], d["setup"])
            elif stage in self.times:
                self.times[stage] = self._blend(self.times[stage], d["seconds"])
        if self.home is None:
            return
        with contextlib.suppress(OSError):           # an estimate is never worth an error
            (Path(self.home) / FILE).write_text(json.dumps(self.times, indent=2), encoding="utf-8")

    @staticmethod
    def _blend(old: float, new: float) -> float:
        return round(old * (1 - SMOOTH) + new * SMOOTH, 3)
