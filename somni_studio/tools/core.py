"""The assistant's own tools (the clock, its memory, sleep) and the words requests are read by."""
from __future__ import annotations

import datetime as dt
import re
from typing import TYPE_CHECKING

from .base import ToolFailed

if TYPE_CHECKING:
    from .base import ToolContext


# ---------------------------------------------------------------- built-in tools
def _now(_args: dict, _ctx: ToolContext) -> dict:
    now = dt.datetime.now().astimezone()
    return {"date": now.strftime("%A %d %B %Y"), "time": now.strftime("%H:%M"),
            "timezone": now.tzname() or ""}


# Whether the user asked for an action is not decided by words here (2026-11-26: a word list per tool did not
# know "go ahead", "you can do that" or a new tool's phrasing). Tools that must only run when asked say so
# (Tool.only_if_asked) and the agent asks the model. What stays here are words that help find what a request
# means (which bulbs "the new bulb" is), never whether it may run.
ASKED_TO_CONNECT = re.compile(r"\b(connect|pair|add|set ?up|link|hook (it |them )?up|install|yes|yeah|yep|sure|"
                              r"ok|okay|please|do it|go ahead|all of them|both)\b", re.I)
KIND_DOMAINS = {"light": "light", "switch": "switch", "speaker": "media_player", "tv": "media_player"}


# A time said any way (2026-11-30: "switch the snug lamp off in a quarter of an hour" went to the fast path and the
# lamp went off at once): "in" + an amount (a digit, a number word, a few, a couple of, a quarter of, half an,
# an hour and a half) + a unit; "in a bit/while/moment"; "soon"; "this evening"; "on Friday".
_AMOUNT = (r"(\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
           r"forty|forty-five|fifty|sixty|ninety|a few|few|a couple( of)?|a quarter of an?|quarter of an?|"
           r"half an?|another)")
LATER = re.compile(r"\b(at \d{1,2}(:\d\d)?\s*(am|pm)?|\d{1,2}(:\d\d)?\s*(am|pm)|"
                   r"in " + _AMOUNT + r"\s+(more\s+)?(sec\w*|min\w*|hours?|hrs?|days?|weeks?)|"
                   r"in (a (bit|while|moment|sec|tick|jiffy)|five|ten|twenty|thirty)|soon|shortly|"
                   r"this (morning|afternoon|evening)|"
                   r"(on |next |this )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
                   r"in half an hour|tomorrow|tonight|later|o'?clock|at noon|at midnight|"
                   r"remind\w*|every (day|morning|night|evening|week\w*|monday|tuesday|wednesday|thursday|friday|"
                   r"saturday|sunday|\d+ (min\w*|hours?))|each (day|morning|night|evening)|daily|nightly|"
                   r"on (weekdays|weekends|mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays))\b",
                   re.I)


RISKY = re.compile(r"\b((un)?lock(s|ed)?|(dis)?arm(ed)?|alarms?|doors?|garage|gates?|covers?|blinds?|shades?|"
                   r"shutters?|windows?|valves?|security|cameras?)\b", re.I)


def risky_request(text: str) -> bool:
    """Locks, alarms, doors and covers are left out of what Somni may change by itself (settings:
    tools.allowed_domains); a request in plain words to Home Assistant must not get round that."""
    return bool(RISKY.search(text))


def _remember(args: dict, ctx: ToolContext) -> dict:
    """The one way Somni saves what it is told (2026-11-26: a word list before the model also saved facts, and
    when it fired the model lost this tool and its answer skipped the goal check, so a correction like "you do have
    face recognition" depended on which words were used). With `replaces` (a memory's key, from the memories in
    context or memory_search) the new fact takes that memory's place: correcting is replacing, not adding a second,
    contradicting memory. What is saved goes through sleep's checks and the user's morning review."""
    text = args["fact"].strip()[:1000]
    saved = ctx.remember(text, about=str(args.get("about") or "").strip()[:40],
                         replaces=str(args.get("replaces") or "").strip())
    if not saved:
        raise ToolFailed("that could not be saved as a memory (too long, or not one clear fact); say it as one "
                         "short sentence")
    return {"saved": True, "key": saved}


def _remember_how(_args: dict, ctx: ToolContext) -> dict:
    sentence = ctx.remember_how()
    if not sentence:
        raise ToolFailed("nothing done with a tool in the last few minutes worked, so there is no how to remember")
    return {"saved": sentence}


def _memory_search(args: dict, ctx: ToolContext) -> dict:
    found = ctx.search_memory(args["query"].strip()[:200])
    return {"memories": found, "found": len(found)}


def _sleep(_args: dict, ctx: ToolContext) -> dict:
    ctx.request_sleep()
    return {"sleeping": True}
