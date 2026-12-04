"""Attention: which happenings deserve a thought (docs/mind-design.md, 2; adversarial review A4).

    attention = surprise x relevance          (when it is noted)
    priority  = attention x urgency           (when the mind picks what to think about; urgency fades)

Surprise is computed, never judged by the model:
  * a failure (a tool that failed, a connection that broke, a sleep that failed) is surprising,
  * otherwise rarity: something seen rarely in the last 30 days scores high, the tenth "turn the
    lights on" today scores low.
Relevance is by provenance: what the user said and what Somni's own tools found matter most;
what someone else wrote (web pages, news) less; Studio's own status changes least.

Only some events are noted at all (review A7): tokens, layer activity, graph updates and sleep log
lines are UI traffic, not happenings.
"""
from __future__ import annotations

import math
import re
import time

from ..events import EventType
from .journal import Event, Journal, words

RARITY_WINDOW_S = 30 * 86400
SIMILAR_SENSE = 0.6                  # two sense reports this alike are the same kind of news
COLLAPSE_S = 600                     # the same event again within 10 minutes is the same event
URGENCY_HALF_LIFE_S = 6 * 3600
RELEVANCE = {"user": 1.0, "tool": 0.9, "world": 0.6, "system": 0.5, "self": 0.3}
# Tools whose results are text someone else wrote (provenance "world", docs/mind-design.md, Governance).
WORLD_TOOLS = {"web_search", "web_read", "news", "briefing", "weather", "api_call", "email_unread", "email_search"}
SIMILAR_CHAT = 0.6                   # word overlap above this: "the same request again"


def to_event(kind: EventType, payload: dict) -> Event | None:
    """A bus event as a journal event, or None for UI traffic and things that are not happenings."""
    p = payload
    if p.get("by_mind"):
        return None                     # the mind's own recall and checks (shown in the brain view), not news
    if kind is EventType.CHAT_START:
        if p.get("scheduled"):
            return Event("job", str(p.get("scheduled")), str(p.get("question", "")), "system")
        return Event("request", "", str(p.get("question", "")), "user")
    if kind is EventType.CHAT_DONE:
        return Event("answer", "", str(p.get("text", ""))[:400], "self")
    if kind is EventType.CHAT_ERROR:
        return Event("answer-failed", "", str(p.get("message", "")), "system", failure=True)
    if kind is EventType.TOOL_RESULT:
        name = str(p.get("name", ""))
        ok = bool(p.get("ok"))
        prov = "world" if name in WORLD_TOOLS and ok else "tool"
        return Event("tool" if ok else "tool-failed", name, str(p.get("summary", ""))[:400], prov, failure=not ok)
    if kind is EventType.CONNECTION:
        status = p.get("status") or {}
        state = str(status.get("state", ""))
        if state not in ("connected", "error"):          # checking, not configured: not a happening
            return None
        return Event("connection", str(p.get("id", "")), f"{state}: {status.get('message', '')}".strip(": "),
                     "system", failure=state == "error")
    if kind is EventType.SLEEP_STATUS:
        state = str(p.get("state", ""))
        if state not in ("finished", "failed", "started", "waking"):
            return None
        return Event("sleep", state, str(p.get("summary", "") or p.get("detail", "")), "system",
                     failure=state == "failed")
    if kind is EventType.GPU_STATUS:
        by = (p.get("by") or {}).get("name", "")
        return Event("gpu", "paused" if p.get("paused") else "free", f"used by {by}" if by else "", "system")
    return None


def surprise(journal: Journal, event: Event) -> float:
    if event.failure:
        return 1.0
    if event.kind == "request":
        recent = journal.recent_events(limit=60, since=event.ts - RARITY_WINDOW_S)
        mine = words(event.text)
        overlap = max((_jaccard(mine, words(e.text)) for e in recent if e.kind == "request" and e.id != event.id),
                      default=0.0)
        return round(1.0 - min(overlap / SIMILAR_CHAT, 1.0) * 0.8, 3)     # a repeat still counts a little
    if event.kind == "sense":
        # By what was seen, not which sense saw it: a cat coming into view is new however often the same camera
        # reported movement (measured 2026-11-23: a new face scored 0.08 after a morning of movement).
        mine = words(event.text)
        recent = journal.recent_events(limit=200, since=event.ts - RARITY_WINDOW_S)
        seen = sum(1 for e in recent if e.kind == "sense" and e.id != event.id and mine
                   and _jaccard(mine, words(e.text)) >= SIMILAR_SENSE)
        return round(1.0 / (1.0 + seen), 3)
    seen = journal.count_like(event.kind, event.subject, event.ts - RARITY_WINDOW_S)
    return round(1.0 / (1.0 + seen), 3)


def score(journal: Journal, event: Event) -> float:
    base = {"answer": 0.3, "gpu": 0.2, "tool": 0.6}.get(event.kind, 1.0)   # context more than news
    return round(surprise(journal, event) * RELEVANCE.get(event.provenance, 0.5) * base, 3)


def urgency(event: Event, now: float | None = None) -> float:
    age = max(0.0, (now or time.time()) - event.ts)
    return math.pow(0.5, age / URGENCY_HALF_LIFE_S)


def note(journal: Journal, kind: EventType, payload: dict) -> Event | None:
    """Turn a bus event into a scored journal event (or ignore it)."""
    event = to_event(kind, payload)
    if event is None or (not event.text and event.kind not in ("gpu", "sleep")):
        return None
    event.text = re.sub(r"\s+", " ", event.text).strip()
    event.ts = event.ts or journal.clock()
    if journal.similar_recent(event.kind, event.subject, event.text, COLLAPSE_S):
        return None
    before = journal.last_text(event.kind, event.subject) if event.kind == "connection" else None
    if event.kind == "connection" and before == event.text:
        return None                                     # unchanged since last time (a restart re-checks it)
    event.attention = score(journal, event)
    if event.kind == "connection" and not event.failure:
        # Working is not news; working again after a failure is.
        event.attention = 0.6 if before and before.startswith("error") else 0.05
    return journal.add_event(event)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0
