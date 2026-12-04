"""Finding the right tools for a request, the way memories are found (the user's idea, 2026-11-23).

Every request starts from find_tools (catalog.offered_tools): the model says in a few words what it needs, and the
tools found here become usable in that answer. Each tool has tags, and the need is matched against
  * the tool's tags (weighted most) and the words of its title and description, and
  * what it learned from use: which tools actually did the job for requests with these words before
    (<home>/tool_use.json; only successful calls count).
The search gets better with use: every call that did the job teaches it which words that tool is for.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path

log = logging.getLogger(__name__)

# Tags per tool: what a request about it would say, beyond its description. New tools should bring their own
# (Tool.tags); these cover the tools that existed before tags.
TAGS: dict[str, str] = {
    "clock_now": "time date day today hour clock now week month year",
    "memory_remember": "remember note save keep fact forget correct correction actually wrong call me my",
    "memory_search": "remember recall know memory memories said told before what did",
    "sleep_start": "sleep learn rest train nap tonight",
    "home_states": "lights lamp bulb switch plug device state status on off is are home sensor temperature which",
    "home_control": "turn on off dim bright brightness color colour lights lamp bulb switch plug fan tv volume set "
                    "scene warm cozy",
    "devices_find": "new device find scan discover network pair connect bulb plug speaker",
    "device_connect": "connect add pair device bulb plug speaker set up",
    "play_music": "music play song songs radio station jazz rock pop playlist speaker listen",
    "speaker_say": "say announce speaker tell broadcast message aloud",
    "google_command": "google assistant nest command fan tv",
    "home_assist": "home assistant ask scene everything house",
    "home_routine": "routine automation automate sunset sunrise whenever every when schedule trigger",
    "home_discovered": "new devices discovered found add home assistant integration",
    "home_organize": "name rename call room move assign put organize label",
    "schedule": "later tomorrow tonight every daily weekly minutes hours at pm am routine",
    "schedule_list": "scheduled schedule list what planned jobs routines reminders upcoming",
    "schedule_cancel": "cancel stop remove delete clear unschedule scheduled schedule routine reminder every daily "
                       "anymore",
    "reminder": "remind reminder remember tell me later minutes hours tomorrow alarm timer",
    "news": "news headlines stories happening update articles",
    "briefing": "briefing morning summary brief catch up day",
    "web_search": "search look up find internet web online who what when where why price score wikipedia",
    "weather": "weather rain snow forecast temperature hot cold wind sunny tomorrow umbrella",
    "diagnose": "troubleshoot fix why broken not working problem wrong diagnose check unplugged down offline error "
                "camera microphone mic home assistant lights connected answering",
    "look_at_myself": "myself who what am i my body brain model computer graphics card hardware history how was i "
                      "made built design my mind sleeps runs crashed",
    "fix_part": "restart reboot fix repair home assistant not answering",
    "system_status": "status system model gpu memory connected working version health you yourself can do "
                     "abilities able capable features",
    "camera_look": "camera see look view who face faces recognise recognize recognition watching webcam there",
    "computer_info": "computer pc location where town city machine hardware cpu",
    "web_read": "read page website link url article open",
    "api_call": "api endpoint request call service",
    "email_unread": "email mail inbox unread new messages",
    "email_search": "email mail find search sender subject from",
    "find_tools": "",
}
STOP = {"the", "a", "an", "and", "or", "to", "of", "in", "on", "it", "is", "my", "me", "i", "you", "for", "with",
        "please", "can", "could", "would", "will", "do", "be", "this", "that", "at", "up", "so", "just", "some"}
TAG_WEIGHT, TEXT_WEIGHT, USE_WEIGHT = 2.0, 1.0, 1.5
MAX_LEARNED_WORDS = 3000


def stem(w: str) -> str:
    for end in ("ing", "ed", "es", "s"):
        if len(w) > len(end) + 2 and w.endswith(end):
            return w[: -len(end)]
    return w


def words(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-z][a-z0-9]+", str(text).lower()) if w not in STOP}


class ToolIndex:
    """Scores tools for a request; learns from the calls that worked. Thread-safe; one file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._use: dict[str, dict[str, int]] = {}
        if self.path and self.path.exists():
            try:
                self._use = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("tool_use.json could not be read; starting fresh")

    def score(self, tool, request_words: set[str]) -> float:
        tags = words(" ".join([TAGS.get(tool.name, ""), " ".join(getattr(tool, "tags", ()) or ())]))
        text = words(f"{tool.title} {tool.description} {tool.name.replace('_', ' ')}")
        s = TAG_WEIGHT * len(request_words & tags) + TEXT_WEIGHT * len(request_words & text)
        with self._lock:
            for w in request_words:
                n = self._use.get(w, {}).get(tool.name, 0)
                if n:
                    s += USE_WEIGHT * math.log1p(n)
        return s

    def rank(self, tools: list, text: str, k: int) -> list:
        """The k best tools for this text that score above nothing, best first."""
        rw = words(text)
        if not rw:
            return []
        scored = sorted(((self.score(t, rw), i, t) for i, t in enumerate(tools)), key=lambda x: (-x[0], x[1]))
        return [t for s, _i, t in scored[:k] if s > 0]

    def learn(self, text: str, tool_name: str) -> None:
        """A call to this tool did the job for a request with these words."""
        if tool_name == "find_tools":
            return
        rw = words(text)
        if not rw:
            return
        with self._lock:
            for w in rw:
                row = self._use.setdefault(w, {})
                row[tool_name] = min(row.get(tool_name, 0) + 1, 1000)
            if len(self._use) > MAX_LEARNED_WORDS:                 # keep the most used words
                keep = sorted(self._use, key=lambda w: -sum(self._use[w].values()))[:MAX_LEARNED_WORDS]
                self._use = {w: self._use[w] for w in keep}
            if self.path:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self._use), encoding="utf-8")
                    tmp.replace(self.path)
                except OSError:
                    log.warning("could not save tool_use.json")
