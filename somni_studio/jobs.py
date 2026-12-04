"""Scheduled jobs: things the user asked Somni to do later, or regularly.

"Remind me in 20 minutes to check the oven", "turn the office lights on at 6 pm", "every weekday at 7,
give me a briefing on the kitchen display". The model makes a job with the schedule tool; a job is
either a reminder (words said as they are, no model needed) or a request (run through Somni exactly
as if the user had typed it then, with every tool and memory). The answer goes to the chat, and to a
speaker if the user named one.

Jobs live in data/jobs.json. A clock thread looks every JOB_TICK_S seconds. A one-off job missed
while Somni was off runs late if it is less than LATE_OK_S late, else it is reported missed; a
repeating job just moves on to its next time.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

JOB_TICK_S = 20
LATE_OK_S = 3600
MAX_JOBS = 100
DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WEEKDAYS, WEEKEND = list(DAY_NAMES[:5]), list(DAY_NAMES[5:])
DAY_WORDS = {**{d: d for d in DAY_NAMES}, "monday": "mon", "tuesday": "tue", "tues": "tue", "wednesday": "wed",
             "thursday": "thu", "thur": "thu", "thurs": "thu", "friday": "fri", "saturday": "sat",
             "sunday": "sun"}

_running = threading.local()


def running_job() -> str | None:
    """The job being run on this thread (its schedule tool is hidden: a job must not make jobs)."""
    return getattr(_running, "name", None)


class ScheduleError(ValueError):
    """The time or days could not be understood; the message says what was wrong."""


# ---------------------------------------------------------------- understanding times
CLOCK = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$", re.I)
IN = re.compile(r"^in\s+(\d+|an?|half an?)\s*(minutes?|mins?|hours?|hrs?|days?|weeks?)$", re.I)
WORD_TIMES = {"noon": "12:00", "midday": "12:00", "midnight": "00:00", "morning": "08:00", "afternoon": "15:00",
              "evening": "18:00", "tonight": "20:00", "night": "21:00"}
# A day by name inside a one-off time ("friday at noon", "on Monday at 9am", "9am next tuesday"): 2026-11-29, a
# reminder lesson's "Friday at noon" was refused as "not a time", and so would any user's.
DAY_IN = re.compile(r"\b(?:on |next |this )?(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day|nesday|sday|urday|"
                    r"rsday)?\b", re.I)


def clock_time(text: str) -> tuple[int, int]:
    t = text.strip().lower().removeprefix("at ").strip()
    t = WORD_TIMES.get(t, t)
    m = CLOCK.match(t)
    if not m:
        raise ScheduleError(f"'{text}' is not a time; say e.g. 7am, 18:30 or noon")
    hour, minute, half = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(".", "").lower()
    if half == "pm" and hour < 12:
        hour += 12
    if half == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        raise ScheduleError(f"'{text}' is not a time of day")
    return hour, minute


def days_of(text: str) -> list[str]:
    """'weekdays' / 'sat sun' / 'every day' / '' -> ['mon', ...] ([] = every day)."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    out: list[str] = []
    for w in words:
        if w in ("weekday", "weekdays", "workdays"):
            out += WEEKDAYS
        elif w in ("weekend", "weekends"):
            out += WEEKEND
        elif w.rstrip("s") in DAY_WORDS:
            out.append(DAY_WORDS[w.rstrip("s")])
    out = [d for d in DAY_NAMES if d in out]
    return [] if len(out) == 7 else out


def one_time(text: str, now: dt.datetime) -> dt.datetime:
    """'in 20 minutes' / 'at 6pm' / 'tomorrow at 9am' / 'tonight' -> when (the next such time)."""
    t = re.sub(r"\s+", " ", text.strip().lower())
    m = IN.match(t)
    if m:
        amount = {"a": 1, "an": 1, "half a": 0.5, "half an": 0.5}.get(m.group(1))
        amount = float(m.group(1)) if amount is None else amount
        unit = m.group(2).lower()
        minutes = amount * (60 * 24 * 7 if unit.startswith("w") else 60 * 24 if unit.startswith("d")
                            else 60 if unit.startswith("h") else 1)
        if not 0 < minutes <= 60 * 24 * 30:
            raise ScheduleError("say a time from a minute to a month from now")
        return now + dt.timedelta(minutes=minutes)
    day = now.date()
    weekday = DAY_IN.search(t)
    if weekday:
        target = DAY_NAMES.index(DAY_WORDS.get(weekday.group(1).lower(), weekday.group(1).lower()[:3]))
        t = (t[:weekday.start()] + t[weekday.end():]).strip()
        t = re.sub(r"^(at|on)\s+|\s+(at|on)$", "", t).strip() or "morning"
        hour, minute = clock_time(t)
        ahead = (target - now.weekday()) % 7
        when = dt.datetime.combine(day + dt.timedelta(days=ahead), dt.time(hour, minute), tzinfo=now.tzinfo)
        return when if when > now else when + dt.timedelta(days=7)
    if t.startswith("tomorrow"):
        day += dt.timedelta(days=1)
        t = t.removeprefix("tomorrow").strip() or "morning"
    today = bool(re.match(r"^(today|this|tonight)\b", t)) or t.endswith(" today")
    if not t.startswith("tomorrow"):
        t = re.sub(r"^(today|this)\s+", "", t).strip()
        t = re.sub(r"\s+today$", "", t).strip()
    hour, minute = clock_time(t)
    when = dt.datetime.combine(day, dt.time(hour, minute), tzinfo=now.tzinfo)
    if when <= now:
        if today:                                # "tonight" at 20:39 means later tonight, not tomorrow at 20:00
            later = (now + dt.timedelta(hours=1)).hour
            raise ScheduleError(f"'{text}' would be {when:%H:%M}, which has passed today; say the time, e.g. "
                                f"{later % 12 or 12}{'pm' if later >= 12 else 'am'}")
        when += dt.timedelta(days=1)
    return when


# ---------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    name: str
    do: str = ""                      # a request to run, as if the user said it then
    say: str = ""                     # or a reminder: said as it is
    at: str = ""                      # one-off: ISO time
    time: str = ""                    # repeating: "HH:MM"
    days: list[str] = field(default_factory=list)     # repeating on these days ([] = every day)
    every_minutes: int = 0            # or repeating every N minutes
    deliver: str = ""                 # a speaker's name, or "" for the chat only
    next_at: str = ""
    last_at: str = ""
    last_result: str = ""
    created_at: str = ""
    # The conversation it was asked in (the last few turns): it runs with them, so "turn them back on" still
    # means the office lights at 13:00 (2026-11-22 it ran with no conversation behind it).
    context: list[dict] = field(default_factory=list)

    @property
    def repeats(self) -> bool:
        return bool(self.time or self.every_minutes)

    def describe(self) -> str:
        what = f"remind: {self.say}" if self.say else self.do
        if self.every_minutes:
            when = f"every {self.every_minutes} minutes"
        elif self.time:
            when = f"{'every day' if not self.days else ', '.join(self.days)} at {self.time}"
        else:
            when = f"once at {_nice(self.at)}"
        return f"{self.name}: {what} ({when}{', on ' + self.deliver if self.deliver else ''})"

    def following(self, after: dt.datetime) -> dt.datetime | None:
        """The next time it is due after `after` (None: a one-off that has run)."""
        if self.every_minutes:
            return after + dt.timedelta(minutes=self.every_minutes)
        if not self.time:
            return None
        hour, minute = (int(x) for x in self.time.split(":"))
        for i in range(0, 8):
            day = after.date() + dt.timedelta(days=i)
            when = dt.datetime.combine(day, dt.time(hour, minute), tzinfo=after.tzinfo)
            if when > after and (not self.days or DAY_NAMES[when.weekday()] in self.days):
                return when
        return None


def _now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def _nice(iso: str) -> str:
    try:
        when = dt.datetime.fromisoformat(iso)
    except ValueError:
        return iso
    today = _now().date()
    day = "today" if when.date() == today else "tomorrow" if when.date() == today + dt.timedelta(days=1) \
        else when.strftime("%a %d %b")
    return f"{day} {when.strftime('%H:%M')}"


JOB_CONTEXT_TURNS = 4            # turns of the conversation a job keeps (two exchanges)


class JobBook:
    def __init__(self, path: Path, clock: Callable[[], dt.datetime] = _now) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.RLock()
        self._jobs: list[Job] = self._read()

    def _read(self) -> list[Job]:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8")).get("jobs", [])
        except (OSError, ValueError):
            return []
        fields = set(Job.__dataclass_fields__)
        return [Job(**{k: v for k, v in r.items() if k in fields}) for r in rows if isinstance(r, dict)]

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"jobs": [asdict(j) for j in self._jobs]}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def jobs(self) -> list[Job]:
        with self._lock:
            return list(self._jobs)

    def add(self, *, name: str = "", do: str = "", say: str = "", when: str = "", days: str = "",
            every_minutes: int = 0, deliver: str = "", context: list[dict] | None = None) -> Job:
        """`when` is a time ('7am', '18:30'), with `days` (or 'every day') for a repeating job; or
        'in 20 minutes' / 'tomorrow at 9' / 'tonight' for a one-off."""
        do, say = do.strip()[:300], say.strip()[:300]
        if not do and not say:
            raise ScheduleError("say what to do (or what to remind the user of)")
        now = self.clock()
        job = Job(id=uuid.uuid4().hex[:8], name=(name.strip() or (say or do))[:60], do=do, say=say,
                  deliver=deliver.strip()[:60], created_at=now.isoformat(timespec="seconds"),
                  context=[{"role": m["role"], "content": str(m.get("content", ""))[:400]}
                           for m in (context or [])[-JOB_CONTEXT_TURNS:]])
        repeating = bool(days.strip()) or every_minutes > 0
        if every_minutes:
            if not 5 <= every_minutes <= 60 * 24:
                raise ScheduleError("repeat every 5 minutes to every day at most")
            job.every_minutes = int(every_minutes)
            first = now + dt.timedelta(minutes=job.every_minutes)
        elif repeating:
            hour, minute = clock_time(when or "morning")
            job.time, job.days = f"{hour:02d}:{minute:02d}", days_of(days)
            first = job.following(now)
        else:
            if not when.strip():
                raise ScheduleError("say when: a time like 6pm, 'in 20 minutes' or 'tomorrow at 9'")
            first = one_time(when, now)
            job.at = first.isoformat(timespec="seconds")
        job.next_at = first.isoformat(timespec="seconds") if first else ""
        with self._lock:
            if len(self._jobs) >= MAX_JOBS:
                raise ScheduleError(f"there are already {MAX_JOBS} scheduled jobs; cancel some first")
            self._jobs.append(job)
            self._write()
        return job

    def remove(self, words: str) -> list[Job]:
        """Cancel the jobs whose id or name matches ('all' cancels every one)."""
        w = words.strip().lower()
        with self._lock:
            gone = [j for j in self._jobs if w in ("all", "everything") or w == j.id
                    or (w and w in j.describe().lower())]
            if gone:
                self._jobs = [j for j in self._jobs if j not in gone]
                self._write()
        return gone

    def remove_id(self, job_id: str) -> Job | None:
        with self._lock:
            gone = next((j for j in self._jobs if j.id == job_id), None)
            if gone is not None:
                self._jobs = [j for j in self._jobs if j is not gone]
                self._write()
        return gone

    def get(self, job_id: str) -> Job | None:
        return next((j for j in self.jobs() if j.id == job_id), None)

    def note(self, job_id: str, result: str) -> None:
        """What a run of it answered (shown in the Schedule tab)."""
        with self._lock:
            for job in self._jobs:
                if job.id == job_id:
                    job.last_result = result.strip()[:300]
                    self._write()

    def due(self) -> list[tuple[Job, bool]]:
        """Jobs to run now, each with whether it is still on time; repeating ones move to their next
        time, one-offs leave the book. A one-off missed by more than LATE_OK_S comes back as not on time."""
        now = self.clock()
        out = []
        with self._lock:
            keep = []
            for job in self._jobs:
                try:
                    when = dt.datetime.fromisoformat(job.next_at) if job.next_at else None
                except ValueError:
                    when = None
                if when is None or when > now:
                    keep.append(job)
                    continue
                late = (now - when).total_seconds()
                if job.repeats:
                    if late <= LATE_OK_S:
                        out.append((job, True))
                    nxt = job.following(now)
                    job.next_at = nxt.isoformat(timespec="seconds") if nxt else ""
                    keep.append(job)
                else:
                    out.append((job, late <= LATE_OK_S))
                job.last_at = now.isoformat(timespec="seconds")
            if out:
                self._jobs = keep
                self._write()
        return out


class JobRunner:
    """The clock: runs due jobs. `run_request(job)` and `remind(job, missed)` do the work (the app wires
    them to the engine and the speakers)."""

    def __init__(self, book: JobBook, run_request: Callable[[Job], None],
                 remind: Callable[[Job, bool], None], tick_s: float = JOB_TICK_S) -> None:
        self.book, self.run_request, self.remind, self.tick_s = book, run_request, remind, tick_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="jobs", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            self.tick()

    def tick(self) -> None:
        for job, on_time in self.book.due():
            try:
                if job.say or not on_time:
                    self.remind(job, not on_time)
                else:
                    self.run_request(job)
            except Exception:                   # one job failing must not stop the clock
                log.exception("scheduled job %s failed", job.name)
