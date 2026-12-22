"""Sleep by itself, once a night (setting somni.nightly_sleep; 2026-12-02, phase E of docs/target-architecture.md).

Until now a sleep started only when the user pressed Sleep, so what a day taught waited for someone to remember.
This starts one sleep a night inside somni.nightly_hours (the user's, 2026-12-03: "22-5", they get up around 5),
never in the last LAST_START_H hours (a sleep takes 2-3 h, so it is over by the end), when nothing needs the PC:
no sleep running, no answer being written, the GPU guard not paused, no other program using the graphics card
heavily (a game, or a lab job such as a training run: Studio's guard ignores python.exe, which its own sleeps run
as), and nobody at the keyboard for somni.nightly_idle_min minutes. The sleep is the usual one
(somni_studio/somni/sleep_entry.py: practice, the skill pool with the teacher's lessons when somni.skills_in_sleep is
on, then the framework's night); its candidate waits for morning review as always. Each try is recorded in
<home>/nightly.json, so a night is not slept twice and the reason it did not sleep can be read in the morning.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

log = logging.getLogger(__name__)

CHECK_S = 300
IDLE_MIN = 30                # default for somni.nightly_idle_min
LAST_START_H = 2             # no sleep starts with less than this left in the hours (a sleep takes 2-3 h)
BUSY_PERCENT = 30.0


def night_of(now: dt.datetime) -> str:
    """The night a moment belongs to: the evening's date (01:00 on the 3rd is the night of the 2nd)."""
    return (now - dt.timedelta(hours=12)).date().isoformat()


def parse_hours(text: str) -> tuple[int, int]:
    start, _, end = str(text).partition("-")
    a, b = int(start), int(end)
    if not (0 <= a <= 23 and 1 <= b <= 24 and a != b):
        raise ValueError(f"nightly hours must look like 1-6, not {text!r}")
    return a, b


def in_hours(hour: int, hours: tuple[int, int]) -> bool:
    a, b = hours
    return a <= hour < b if a < b else hour >= a or hour < b


def latest_start(hours: tuple[int, int]) -> int:
    """The hour starts stop at: LAST_START_H before the end of the hours (22-5: no start from 03:00)."""
    return (hours[1] - LAST_START_H) % 24


def reason_not(now: dt.datetime, *, enabled: bool, hours: tuple[int, int], last_night: str, sleeping: bool,
               answering: bool, gpu_paused: bool, gpu_users: list[tuple[str, float]], idle_s: float | None,
               idle_min: float = IDLE_MIN) -> str:
    """Why no sleep starts now; "" when one should."""
    if not enabled:
        return "off"
    if not in_hours(now.hour, (hours[0], latest_start(hours))):
        return "outside the nightly hours"
    if last_night == night_of(now):
        return "already slept tonight"
    if sleeping:
        return "asleep"
    if answering:
        return "answering"
    if gpu_paused:
        return "the GPU guard has paused Somni"
    busy = [f"{n} ({p:.0f}%)" for n, p in gpu_users if p >= BUSY_PERCENT]
    if busy:
        return "the graphics card is in use: " + ", ".join(busy)
    if idle_s is not None and idle_s < idle_min * 60:
        return f"someone is at the PC (input {int(idle_s)} s ago)"
    return ""


class NightlySleep:
    def __init__(self, studio, begin: Callable[[], Awaitable[None]], clock=dt.datetime.now,
                 idle=None, gpu_users=None) -> None:
        self.studio, self.begin, self.clock = studio, begin, clock
        self._idle = idle
        self._gpu_users = gpu_users
        self.last_reason = ""

    @property
    def file(self) -> Path:
        return Path(self.studio.paths.home) / "nightly.json"

    def record(self) -> dict:
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, **fields) -> None:
        r = {**self.record(), **fields}
        self.file.write_text(json.dumps(r, indent=1), encoding="utf-8")

    def _inputs(self) -> dict:
        s = self.studio.settings.somni
        idle = self._idle
        if idle is None:
            from ..mind.presence import input_idle_s
            idle = input_idle_s
        users = self._gpu_users
        if users is None:
            gpu = getattr(self.studio, "gpu", None)
            monitor = getattr(gpu, "_monitor", None)
            users = (lambda: [(u.name, u.percent) for u in monitor.sample()]) if monitor and monitor.available \
                else (lambda: [])
        gpu = getattr(self.studio, "gpu", None)
        hours = parse_hours(getattr(s, "nightly_hours", "1-6"))
        return dict(enabled=bool(getattr(s, "nightly_sleep", False)), hours=hours,
                    last_night=self.record().get("slept_night", "") or "", sleeping=bool(self.studio.sleep.running),
                    answering=bool(self.studio.engine.busy), gpu_paused=bool(gpu is not None and gpu.paused),
                    gpu_users=users(), idle_s=idle(), idle_min=float(getattr(s, "nightly_idle_min", IDLE_MIN)))

    def _slept_by_hand(self, hours: tuple[int, int]) -> str:
        """The night of a sleep started some other way (the user, or the morning review's button) inside the nightly
        hours: that night is slept. One started at 22:16 by hand did not count, and the nightly one could have started
        on top of the GPU jobs queued after it (2026-12-04)."""
        try:
            started = self.studio.sleep.status().get("started_at")
        except Exception:  # noqa: BLE001 - no runner status: nothing known
            return ""
        if not started:
            return ""
        when = dt.datetime.fromtimestamp(float(started))
        return night_of(when) if in_hours(when.hour, hours) else ""

    async def check(self) -> bool:
        """One look: start the night's sleep if nothing stands in the way. True when it started."""
        now = self.clock()
        inputs = await asyncio.to_thread(self._inputs)
        by_hand = self._slept_by_hand(inputs["hours"])
        if by_hand and by_hand == night_of(now) and inputs["last_night"] != by_hand:
            inputs["last_night"] = by_hand
            self._save(slept_night=by_hand)
        reason = reason_not(now, **inputs)
        if reason != self.last_reason and reason not in ("off", "outside the nightly hours"):
            self._save(last_check=now.isoformat(timespec="minutes"), not_now=reason)
        self.last_reason = reason
        if reason:
            return False
        self._save(slept_night=night_of(now), started=now.isoformat(timespec="minutes"), not_now="")
        log.info("the night's sleep starts by itself")
        try:
            await self.begin()
        except Exception as exc:                     # the night is spent either way: no retry storm
            log.warning("the nightly sleep could not start: %s", exc)
            self._save(error=str(exc)[:300])
        return True

    async def run(self) -> None:
        while True:
            await asyncio.sleep(CHECK_S)
            try:
                await self.check()
            except Exception:
                log.exception("the nightly sleep check failed")
