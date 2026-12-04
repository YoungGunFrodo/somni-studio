"""Later and regularly: schedules, reminders, the news and the briefing."""
from __future__ import annotations

import datetime as dt
import re

from ..integrations.base import CheckFailed
from .services import HERE, WEB
from .base import ToolContext, ToolFailed


# ---------------------------------------------------------------- later and regularly
def _schedule(args: dict, ctx: ToolContext) -> dict:
    from ..jobs import ScheduleError
    action = args.get("action", "create")
    if action == "list":
        jobs = ctx.jobs.jobs()
        return {"scheduled": [{"id": j.id, "job": j.describe()} for j in jobs], "count": len(jobs)}
    if action == "cancel":
        gone = ctx.jobs.remove(args.get("name") or args.get("do") or args.get("remind") or "")
        if not gone:
            # Each job with its id, so the next try can name it exactly (2026-11-26 replay: "the 1pm office
            # lights" never matched "... (every day at 13:00)", and with no ids shown it failed twice).
            jobs = ctx.jobs.jobs()
            if not jobs:
                raise ToolFailed("nothing is scheduled, so there is nothing to cancel")
            names = "; ".join(f"id {j.id}: {j.describe()}" for j in jobs)
            raise ToolFailed(f"no scheduled job matches that; cancel one by its id. Scheduled: {names}")
        return {"cancelled": [j.describe() for j in gone]}
    speaker = (args.get("on") or "").strip()
    if speaker and ctx.devices is not None and \
            len([d for d in ctx.devices.find(speaker) if d.kind == "speaker"]) != 1:
        names = ", ".join(d.name for d in ctx.devices.devices(max_age=60) if d.kind == "speaker") or "none"
        raise ToolFailed(f"there is no single speaker called '{speaker}'; the speakers are: {names}")
    try:
        job = ctx.jobs.add(name=args.get("name", ""), do=args.get("do", ""), say=args.get("remind", ""),
                           when=args.get("when", ""), days=args.get("days", ""),
                           every_minutes=int(args.get("every_minutes") or 0), deliver=speaker,
                           context=list(ctx.recent) + [{"role": "user", "content": ctx.question}])
    except ScheduleError as exc:
        raise ToolFailed(str(exc)) from None
    return {"scheduled": job.describe(), "first": job.next_at}


def _schedule_list(args: dict, ctx: ToolContext) -> dict:
    return _schedule({"action": "list"}, ctx)


def _schedule_cancel(args: dict, ctx: ToolContext) -> dict:
    """Cancelling is its own tool, as reminding is (2026-11-26: with create, list and cancel behind one "action",
    every cancel in the chat replay ended with a list, or nothing, and a reply saying it was cancelled)."""
    return _schedule({"action": "cancel", "name": str(args.get("which", ""))}, ctx)


def _reminder(args: dict, ctx: ToolContext) -> dict:
    """A reminder is a job that says something: its own tool, so the model never has to pick between "do" and
    "remind" inside one (2026-11-26: with both fields on schedule, every reminder in the chat replay and in
    practice was saved as a request to carry out)."""
    return _schedule({"action": "create", "remind": args.get("what", ""), "when": args.get("when", ""),
                      "days": args.get("days", ""), "every_minutes": args.get("every_minutes") or 0,
                      "on": args.get("on", ""), "name": args.get("what", "")[:40]}, ctx)


NOT_A_TOPIC = {"the", "and", "any", "news", "about", "what", "whats", "what's", "with", "for", "new", "latest",
               "today", "stories", "headlines", "top", "world", "local"}


def _taste_words(topic: str, question: str) -> bool:
    """The topic is the user's own (their words), not one the model picked for them."""
    words = {w for w in re.findall(r"[a-z0-9']+", topic.lower()) if len(w) > 2} - NOT_A_TOPIC
    said = set(re.findall(r"[a-z0-9']+", question.lower()))
    return bool(words) and bool(words & said)


def _news(args: dict, ctx: ToolContext) -> dict:
    from ..integrations import news
    from ..jobs import running_job
    topic = (args.get("topic") or "").strip()
    taste = ctx.news_taste
    by_user = taste is not None and topic and running_job() is None and _taste_words(topic, ctx.question)
    wants = (args.get("preference") or "").strip().lower()
    if wants in ("less", "more"):
        # Whether the user asked is the agent's check (only_if_asked); a scheduled job never changes the taste.
        if taste is None or not topic or running_job() is not None:
            raise ToolFailed("the news taste can only change when the user asks, about a topic; just get the news")
        (taste.less if wants == "less" else taste.more)(topic)
        out = {"topic": topic, "preference": wants,
               "note": "briefings will leave this out from now on" if wants == "less"
               else "briefings will include this from now on"}
        return out
    try:
        found = news.headlines(topic, 6)
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None
    if by_user:
        taste.like(topic)                      # they asked about it themselves
    if taste is not None and not topic:
        found = taste.keep(found)
    return {"topic": topic or "top stories", "headlines": found}


def _briefing(args: dict, ctx: ToolContext) -> dict:
    """Everything for a briefing in one call (a small model gathering it tool by tool stops halfway)."""
    from ..integrations import news
    now = dt.datetime.now().astimezone()
    out: dict = {"now": now.strftime("%A %d %B, %H:%M")}
    place = (args.get("place") or "").strip()
    if place.lower() not in HERE:
        try:
            weather = WEB.weather(place)
            out["weather"] = {"place": weather.get("place"), "now": weather.get("now"),
                              "today": (weather.get("forecast") or [None])[0]}
        except Exception as exc:                 # a briefing without the weather is still a briefing
            out["weather"] = f"not available ({exc})"
    else:
        out["weather"] = "no place given: pass the town the user lives in (from memory)"
    taste = ctx.news_taste
    keep = taste.keep if taste is not None else (lambda stories: stories)
    try:
        out["top_stories"] = keep(news.headlines("", 8))[:5]
    except CheckFailed as exc:
        out["top_stories"] = f"not available ({exc})"
    topics = [t.strip() for t in re.split(r"[,;/]| and ", args.get("topics", "")) if t.strip()][:4]
    if taste is not None:                       # what they keep asking about, also when memory missed it
        topics += [t for t in taste.favourites(3) if t.lower() not in {x.lower() for x in topics}]
        topics = [t for t in topics if not taste.is_muted(t)][:5]
    out["for_the_user"] = {}
    for topic in topics:
        try:
            out["for_the_user"][topic] = keep(news.headlines(topic, 3))
        except CheckFailed:
            continue
    if taste is not None and taste.muted:
        out["not_wanted"] = ("the user asked not to hear about: " + ", ".join(taste.muted)
                             + ". Leave out any story about these.")
    out["how"] = ("Write a short spoken briefing: the time and weather in a sentence, then the two or three "
                  "stories this user would most want to hear (theirs first, and say why in a few words), "
                  "then one or two top stories. No lists, no links.")
    return out
