"""News headlines from Google News' public RSS feeds (made for news readers: no key, no account).

Top stories, or stories about a topic (only the topic's words are sent). Somni picks what to tell
the user from these, using what it remembers about them.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import re
import urllib.parse
import xml.etree.ElementTree as ET  # noqa: S405 - RSS from a fixed news host; expat refuses entity bombs

from .base import CheckFailed
from .web import _fetch

FEED = "https://news.google.com/rss"
SEARCH = "https://news.google.com/rss/search"
LOCALE = {"hl": "en-US", "gl": "US", "ceid": "US:en"}
MAX_BYTES = 2_000_000
MAX_AGE_DAYS = 3


def headlines(topic: str = "", limit: int = 6) -> list[dict]:
    """[{title, source, when}], newest first. `topic` empty: the top stories."""
    topic = re.sub(r"\s+", " ", topic).strip()[:80]
    if topic:
        url = SEARCH + "?" + urllib.parse.urlencode({"q": f"{topic} when:{MAX_AGE_DAYS}d", **LOCALE})
    else:
        url = FEED + "?" + urllib.parse.urlencode(LOCALE)
    raw, _type = _fetch(url)
    raw = raw[:MAX_BYTES]
    try:
        root = ET.fromstring(raw)  # noqa: S314 - see the import
    except ET.ParseError:
        raise CheckFailed("the news feed sent something that is not a feed") from None
    out, seen = [], set()
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].strip()       # Google appends " - Source" to each title
        key = re.sub(r"\W+", "", title.lower())[:60]
        if not title or key in seen:
            continue
        seen.add(key)
        out.append({"title": title, "source": source, "when": _ago(item.findtext("pubDate") or "")})
        if len(out) >= limit:
            break
    return out


def _ago(stamp: str) -> str:
    try:
        when = email.utils.parsedate_to_datetime(stamp)
    except (TypeError, ValueError):
        return ""
    hours = (dt.datetime.now(dt.timezone.utc) - when).total_seconds() / 3600
    if hours < 1:
        return "within the hour"
    if hours < 36:
        return f"{int(hours)} hour{'s' if int(hours) != 1 else ''} ago"
    days = int(hours // 24)
    return f"{days} day{'s' if days != 1 else ''} ago"
