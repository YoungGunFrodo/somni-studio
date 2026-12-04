"""What happens to Somni itself, kept as its own experiences (2026-12-04).

The user: Somni should be self-aware "in the way a person is", not prompted with facts about itself; it should
"realize it lives in a computer and what that means for it". A person knows they slept, were knocked out, or woke
somewhere new because they notice it, not because they are told. So Studio keeps a small record of each run (a
heartbeat every minute, a mark on a clean shutdown, the model it runs on) and, when it starts, writes what really
happened into the journal, in the first person:

- how long it was off, and whether its last run ended suddenly (no clean shutdown: a crash, the power going off,
  or being stopped without warning; 2026-12-03 the PC crashed under a GPU test and Somni never knew);
- that it is running on a different model than before (2026-12-04: Qwen3-4B -> Qwen3.5-9B, a "brain transfer"),
  also when that happens while it runs.

Only facts, never feelings or conclusions: what it makes of them is its own (the mind loop thinks about events
like any other, and sleep keeps what it concluded). Stored in <home>/mind/life.json.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

from .journal import Event

log = logging.getLogger(__name__)

FILE = "life.json"
BEAT_S = 60.0
NOTICE_OFF_S = 10 * 60           # off for less than this after a clean shutdown: a restart, not worth a note


def model_name(path_or_id: str) -> str:
    """'Qwen3.5-9B' from a hub id or a snapshot path (models--Qwen--Qwen3.5-9B/snapshots/<hash>)."""
    s = str(path_or_id or "").replace("\\", "/").rstrip("/")
    for part in reversed(s.split("/")):
        if part.startswith("models--"):
            return part.split("--")[-1]
    parts = [p for p in s.split("/") if p and p != "snapshots"]
    return parts[-1] if parts else "an unknown model"


def span(seconds: float) -> str:
    m = int(seconds // 60)
    if m < 90:
        return f"{max(m, 1)} minute{'s' if m != 1 else ''}"
    h = m / 60
    if h < 36:
        return f"about {round(h)} hours"
    return f"about {round(h / 24)} days"


def clock(ts: float) -> str:
    return time.strftime("%H:%M on %A %d %B", time.localtime(ts))


class Life:
    """`model()` gives the model Somni runs on now (a hub id or path)."""

    def __init__(self, path: Path, journal, model: Callable[[], str], now: Callable[[], float] = time.time) -> None:
        self.path = Path(path)
        self.journal = journal
        self.model = model
        self.now = now
        self.state: dict = {}

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:              # its record must never stop Studio
            log.warning("could not keep Somni's life record: %s", exc)

    def _add(self, subject: str, text: str, attention: float, failure: bool = False) -> None:
        try:
            self.journal.add_event(Event("self", subject, text, "system", failure=failure, attention=attention))
        except Exception as exc:  # noqa: BLE001 - a journal problem must not stop Studio
            log.warning("could not note %s: %s", subject, exc)

    def wake(self) -> None:
        """At start: what happened since the last run."""
        prev, t = self._read(), self.now()
        model = self._safe_model()
        if not prev:
            self._add("first-run", f"This is the first run I have a record of; I started at {clock(t)}.", 0.2)
        else:
            beat = float(prev.get("beat") or t)
            off = max(0.0, t - beat)
            if not prev.get("clean"):
                self._add("ended-suddenly",
                          f"My last run ended suddenly at about {clock(beat)}, without a clean shutdown (a crash, "
                          f"the power going off, or being stopped without warning). I was off for {span(off)}.",
                          0.7, failure=True)
            elif off >= NOTICE_OFF_S:
                self._add("woke", f"I was shut down at {clock(beat)} and started again {span(off)} later.", 0.3)
            self._brain_check(prev.get("model", ""), model)
        self.state = {"started": t, "beat": t, "clean": False, "model": model,
                      "runs": int(prev.get("runs", 0)) + 1,
                      "sudden_ends": int(prev.get("sudden_ends", 0)) + (1 if prev and not prev.get("clean") else 0)}
        self._write()

    def _safe_model(self) -> str:
        try:
            return str(self.model() or "")
        except Exception:  # noqa: BLE001
            return ""

    def _brain_check(self, before: str, now: str) -> None:
        if before and now and model_name(before) != model_name(now):
            self._add("brain-changed",
                      f"I am running on a different model now: {model_name(now)}, where before I ran on "
                      f"{model_name(before)}. My memories are kept outside the model, so they came with me; what "
                      f"my sleeps had trained into the old model's weights did not.", 0.8)

    def beat(self) -> None:
        """Every minute while running: still alive; and a model swapped while running is noticed too."""
        if not self.state:
            return
        model = self._safe_model()
        if model:
            self._brain_check(self.state.get("model", ""), model)
            self.state["model"] = model
        self.state["beat"] = self.now()
        self._write()

    def stop(self) -> None:
        """A clean shutdown."""
        if not self.state:
            return
        self.state["beat"], self.state["clean"] = self.now(), True
        self._write()

    def summary(self) -> dict:
        """For looking at itself: how many runs, how many ended suddenly, this run's start."""
        s = self.state or self._read()
        return {"runs": s.get("runs", 0), "runs_that_ended_suddenly": s.get("sudden_ends", 0),
                "this_run_started": clock(s["started"]) if s.get("started") else None,
                "model": model_name(s.get("model", "")) if s.get("model") else None}
