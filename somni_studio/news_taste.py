"""What news the user cares about, learned from what they do (data/news_taste.json).

- Asking for news on a topic yourself ("any news on electric cars?") counts towards it; interest fades
  over a few weeks unless they keep asking (a half-life, so one question is not forever).
- Saying "less of" / "stop telling me about" a topic mutes it: briefings leave out stories about it.
  Saying "more" about it again unmutes it and counts strongly.

Briefings add the user's strongest topics to the ones the model picked from memory, and drop muted
ones from every list of stories. Only topics are kept, never what was read.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path

HALF_LIFE_DAYS = 21
MAX_TOPICS = 60
MIN_SCORE = 0.6                    # weaker than this: not one of "their" topics yet
ASKED = 1.0
MORE = 3.0


def _key(topic: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", topic.lower())).strip()[:60]


class NewsTaste:
    def __init__(self, path: Path, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.Lock()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.topics: dict[str, dict] = data.get("topics", {}) if isinstance(data.get("topics"), dict) else {}
        self.muted: list[str] = [m for m in data.get("muted", []) if isinstance(m, str)]

    def _score(self, row: dict) -> float:
        days = max(0.0, (self.clock() - float(row.get("at", 0))) / 86400)
        return float(row.get("score", 0)) * math.pow(0.5, days / HALF_LIFE_DAYS)

    def _save(self) -> None:
        keep = sorted(self.topics.items(), key=lambda kv: self._score(kv[1]), reverse=True)[:MAX_TOPICS]
        self.topics = dict(keep)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"topics": self.topics, "muted": self.muted}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def like(self, topic: str, weight: float = ASKED) -> None:
        key = _key(topic)
        if not key:
            return
        with self._lock:
            row = self.topics.get(key, {})
            self.topics[key] = {"score": round(self._score(row) + weight, 3) if row else weight, "at": self.clock()}
            self.muted = [m for m in self.muted if m != key]
            self._save()

    def more(self, topic: str) -> None:
        self.like(topic, MORE)

    def less(self, topic: str) -> None:
        key = _key(topic)
        if not key:
            return
        with self._lock:
            self.topics.pop(key, None)
            if key not in self.muted:
                self.muted.append(key)
            self._save()

    def favourites(self, n: int = 3) -> list[str]:
        with self._lock:
            scored = sorted(((self._score(r), k) for k, r in self.topics.items()), reverse=True)
        return [k for s, k in scored if s >= MIN_SCORE][:n]

    def is_muted(self, title: str) -> bool:
        words = set(re.findall(r"[\w']+", title.lower()))
        return any(all(w in words for w in m.split()) for m in self.muted)

    def keep(self, stories: list[dict]) -> list[dict]:
        """The stories, without the ones about a muted topic."""
        return [s for s in stories if not self.is_muted(str(s.get("title", "")))]

    def describe(self) -> dict:
        return {"favourite_topics": self.favourites(5), "muted": list(self.muted)}
