"""Lab GPU work shares the user's nights with Studio's own nightly sleep (2026-12-03).

The user: Somni may use the PC from 22:00 until about 05:00, when they get up (somni.nightly_hours). Studio's sleep
goes first each night (it learns from the day); a lab step (training, a measure) runs after it, only when it can
finish before the hours end, and otherwise waits for the next night with Studio's model given back for the day.

    from somni_studio.lab import night
    night.wait_for_slot(hours_needed=3.2)          # before each long GPU step
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from .paths import STUDIO

CHECK_S = 300


def settings():
    from somni_studio.settings import load_settings
    return load_settings(STUDIO / "studio.json")


def hours_left(now: dt.datetime, hours: tuple[int, int]) -> float:
    """Hours until the end of the night's hours (0 outside them)."""
    from somni_studio.somni.nightly import in_hours
    if not in_hours(now.hour, hours):
        return 0.0
    end = now.replace(hour=hours[1] % 24, minute=0, second=0, microsecond=0)
    if end <= now:
        end += dt.timedelta(days=1)
    return (end - now).total_seconds() / 3600


def sleep_had_its_turn(now: dt.datetime, hours: tuple[int, int], record: dict, enabled: bool) -> bool:
    """Studio's sleep has slept tonight, or can no longer start (past its last start), or is off."""
    from somni_studio.somni.nightly import in_hours, latest_start, night_of
    if not enabled:
        return True
    if record.get("slept_night") == night_of(now):
        return True
    return not in_hours(now.hour, (hours[0], latest_start(hours)))


def reason_to_wait(now: dt.datetime, hours_needed: float, *, hours: tuple[int, int], record: dict, enabled: bool,
                   sleeping: bool) -> str:
    if sleeping:
        return "Studio is asleep"
    left = hours_left(now, hours)
    if left < hours_needed:
        return f"{left:.1f} h of the night left, {hours_needed:.1f} h needed"
    if not sleep_had_its_turn(now, hours, record, enabled):
        return "Studio's own sleep goes first tonight"
    return ""


def wait_for_slot(hours_needed: float, log=print, clock=dt.datetime.now, sleep=time.sleep) -> None:
    """Return when a step of `hours_needed` may start now; meanwhile Studio keeps (or gets back) its model."""
    from . import studio
    gave_back = False
    while True:
        s = settings()
        from somni_studio.somni.nightly import parse_hours
        hours = parse_hours(s.somni.nightly_hours)
        try:
            record = json.loads((Path(s.somni.home_path) / "nightly.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        try:
            sleeping = studio.api("/sleep").get("state") in ("sleeping", "waking")
        except OSError:
            sleeping = False
        reason = reason_to_wait(clock(), hours_needed, hours=hours, record=record,
                                enabled=bool(s.somni.nightly_sleep), sleeping=sleeping)
        if not reason:
            return
        if not gave_back and hours_left(clock(), hours) < hours_needed and not sleeping:
            studio.reload_engine()              # the day is the user's: their model back while this waits
            gave_back = True
        log(f"[night] waiting: {reason}")
        sleep(CHECK_S)
