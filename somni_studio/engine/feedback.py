"""What the world said back after a tool turn, not only what the user typed.

A person learns that they got something wrong without being told: the light they switched on is switched off
again a minute later, the reminder they set is pushed back as soon as it goes off. Somni already keeps the user's
next message after a tool turn for sleep (lessons.record_followup; the teacher decides there whether it said the
turn was wrong). This adds the house's own evidence, as rows of kind "world" in the same log:

  override   Home Assistant's logbook shows a device Somni changed being changed again soon after by someone
             else (the app, a wall switch, an automation): who it was is the logbook's context user, and Somni's
             own changes are told apart as its calls: the same entity and service just after one of its turns.
  reminder   a reminder Somni set went off; whatever the user does next (a tool turn soon after: "ten more
             minutes", "cancel that") is linked to the turn that set it, so a reminder at the wrong time or
             about the wrong thing can be learned from.

No word list judges any of it: the rows are evidence, read by the teacher at sleep with the turn they belong to
(lessons.corrections / lessons.form), as the user's own words are. Only home_control turns are checked against
the logbook for now (home_assist's devices are not named in its call).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from pathlib import Path
from typing import Callable

from . import lessons

log = logging.getLogger(__name__)

WINDOW_S = lessons.FOLLOW_WINDOW_S      # changed back within this, after the turn: evidence about it
OWN_S = 90                              # a logbook entry this soon after Somni's call, for its action, is Somni's
CHECKED = "tool_lessons.world.json"     # the tool turns already checked against the logbook

Logbook = Callable[[str, str, str], list]   # (start ISO UTC, end ISO UTC, entity_id) -> logbook entries


def acted(lesson: dict) -> list[tuple[str, str]]:
    """(entity_id, action) for each home_control call of a tool turn that came back without an error."""
    out = []
    steps = lesson.get("steps") or []
    for i, m in enumerate(steps):
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if fn.get("name") != "home_control" or not args.get("entity_id"):
                continue
            reply = next((s for s in steps[i + 1:] if s.get("role") == "tool" and s.get("tool_call_id") == c.get("id")),
                         None)
            if reply is not None and '"error"' in str(reply.get("content", ""))[:40]:
                continue
            out.append((str(args["entity_id"]), str(args.get("action", ""))))
    return out


def stamp_epoch(stamp: str) -> float | None:
    """A lesson's local "YYYY-mm-dd HH:MM" as seconds since the epoch."""
    try:
        return time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M"))
    except (TypeError, ValueError):
        return None


def entry_epoch(entry: dict) -> float | None:
    try:
        return dt.datetime.fromisoformat(str(entry.get("when", "")).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _utc(epoch: float) -> str:
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


SERVICE = {"set": "turn_on"}          # home_control's actions as the Home Assistant service they call


def somnis(entry: dict, calls: list[tuple[float, str, str]], entity: str) -> bool:
    """Whether a logbook entry is one of Somni's own calls: the same entity and service, within OWN_S after a tool
    turn's minute. Not by the Home Assistant user: Somni signs in as the user's own account (2026-11-30, every
    change in the logbook was by the one user), so the user's app and Somni look the same there."""
    t = entry_epoch(entry)
    if t is None:
        return False
    service = entry.get("context_service")
    return bool(service) and any(e == entity and SERVICE.get(a, a) == service and -60 <= t - at <= OWN_S + 60
               for at, e, a in calls)


def _by(entry: dict) -> str:
    if entry.get("context_user_id"):
        return "someone in the Home Assistant app or dashboard"
    if entry.get("context_event_type") == "automation_triggered" or entry.get("context_domain") == "automation":
        return "a Home Assistant automation"
    return "the device itself (a wall switch, its own app or a power cut)"


def overrides(lesson: dict, at: float, entity: str, entries: list, calls: list[tuple[float, str, str]],
              window: float = WINDOW_S) -> list[dict]:
    """The changes to `entity` within `window` after the turn that were not Somni's: each a "world" row.
    calls: every Somni tool turn's (epoch, entity, action)."""
    out = []
    timed = sorted((t, e) for e in entries if (t := entry_epoch(e)) is not None and t >= at)  # at: the turn's minute
    # From Somni's own change in this turn (2026-11-30 dry run: a change 13 s before the turn, inside its minute,
    # was counted); from the minute's start when nothing changed (it was already so).
    start = next((t for t, e in timed if t <= at + 60 + OWN_S and somnis(e, calls, entity)), at)
    for t, e in timed:
        if t <= start or t > start + window or somnis(e, calls, entity):
            continue
        after = max(0, int(t - start))
        state = e.get("state") or e.get("message") or "changed"
        out.append({"kind": "world", "signal": "override", "of": lesson["id"], "entity": entity, "state": state,
                    "after_s": after, "by": _by(e), "when": e.get("when"),
                    "detail": f"{entity} was set to {state} again about {_ago(after)} after this, by {_by(e)}"})
    return out


def _ago(seconds: int) -> str:
    return f"{seconds} seconds" if seconds < 90 else f"{round(seconds / 60)} minutes"


def _checked(home: Path) -> set[str]:
    try:
        return set(json.loads((Path(home) / CHECKED).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def check(home: Path, logbook: Logbook, now: float | None = None, write: bool = True) -> list[dict]:
    """Every home_control turn whose window has passed and that has not been checked: its overrides, appended to the
    lesson log as "world" rows (write=False: only returned). Returns the new rows."""
    now = time.time() if now is None else now
    done = _checked(home)
    calls, todo = [], []
    for r in lessons._rows(home):
        at = stamp_epoch(r.get("time", "")) if not r.get("kind") and r.get("id") else None
        if at is None:
            continue
        calls += [(at, entity, action) for entity, action in acted(r)]
        if r["id"] in done or at + 60 + WINDOW_S > now:
            continue
        todo += [(r, at, entity) for entity, _action in acted(r)]
        done.add(r["id"])
    rows, seen = [], set()
    for r, at, entity in todo:
        try:
            entries = logbook(_utc(at - 60), _utc(at + 60 + WINDOW_S), entity) or []
        except Exception as exc:                 # Home Assistant away: try these again next time
            log.warning("could not read Home Assistant's logbook: %s", exc)
            return []
        for row in overrides(r, at, entity, [e for e in entries if isinstance(e, dict)], calls):
            key = (row["entity"], row["when"])
            if key not in seen:                  # two turns in one minute: the change is told once
                seen.add(key)
                rows.append(row)
    if write:
        for row in rows:
            row.update(id=lessons.uuid.uuid4().hex[:10], time=time.strftime("%Y-%m-%d %H:%M"))
            lessons._append(home, row)
        try:
            (Path(home) / CHECKED).write_text(json.dumps(sorted(done)), encoding="utf-8")
        except OSError as exc:
            log.warning("could not note the checked tool turns: %s", exc)
    return rows


def ha_logbook(url: str, token: str) -> Logbook:
    """A Logbook reading Home Assistant's /api/logbook."""
    import urllib.parse

    from ..integrations.home_assistant import _get

    def read(start: str, end: str, entity: str) -> list:
        q = urllib.parse.urlencode({"entity": entity, "end_time": end})
        return _get(url, token, f"/api/logbook/{urllib.parse.quote(start)}?{q}") or []
    return read


# ---------------------------------------------------------------- reminders
def setter_of(home: Path, describe: str) -> str:
    """The id of the latest tool turn whose tool results show this job being made (Job.describe())."""
    quoted = json.dumps(describe, ensure_ascii=False)[1:-1]
    for r in reversed(lessons._rows(home)):
        if r.get("kind"):
            continue
        for m in r.get("steps") or []:
            content = str(m.get("content") or "") if m.get("role") == "tool" else ""
            if describe in content or quoted in content or json.dumps(quoted)[1:-1] in content:
                return r["id"]
    return ""


def reminder_went_off(home: Path, describe: str, said: str, day: int) -> dict | None:
    """A reminder Somni set went off: noted against the turn that set it, so what the user does next is linked."""
    of = setter_of(home, describe)
    if not of:
        return None
    row = {"id": lessons.uuid.uuid4().hex[:10], "kind": "world", "signal": "reminder", "of": of, "day": day,
           "time": time.strftime("%Y-%m-%d %H:%M"), "detail": f"the reminder went off: \"{said}\""}
    return row if lessons._append(home, row) else None
