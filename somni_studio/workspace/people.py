"""People: a model of everyone Somni knows (docs/sentient-design.md, 3 People; phase W5).

Built on what exists: faces.py's People (fingerprints, names, visits), and the memories tagged with a person (their
linked memory group, mind/service.py observation_tags). Per person it keeps:
  * anchors: label, name, confirmed;
  * their memory group, newest first;
  * their routine: tallies of their visits by hour (usual hours), and how often they come;
  * right now: present (seen within VISIT_GAP_S), how long since last seen;
  * the feeling of the relationship: a slow running mean of Somni's valence when they are on the stage.
The user is a person too ("the user"): profile memories, and their mood read from recent reactions.

When someone is recognised (a broadcast that names them), their memory group is primed and, if Somni knows
something about them, it is proposed: "about Sam: <the newest thing remembered>". Nothing here guesses health,
beliefs or other sensitive traits; it only arranges what was seen or told. Deleting a person (/api/people) removes
them here at the next update.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .core import Broadcast, Center, Proposal
from .tallies import Tallies

PRESENT_S = 300.0
RELATION_STEP = 0.1
READ_EVERY_S = 30.0
USER = "the user"


class PeopleCenter(Center):
    name = "people"

    def __init__(self, people: Callable[[], list], memories_for: Callable[[str], list[tuple[str, str]]],
                 mood: Callable[[], dict], user_mood: Callable[[], dict] = lambda: {},
                 prime: Callable[[list[str]], None] = lambda texts: None, path: Path | None = None,
                 clock=time.time) -> None:
        self.people, self.memories_for, self.mood, self.user_mood, self.prime = (
            people, memories_for, mood, user_mood, prime)
        self.path = Path(path) if path else None
        self.clock = clock
        self.tallies = Tallies(None, clock=clock)
        self.relations: dict[str, float] = {}
        self.models: dict[str, dict] = {}
        self._pending: list[Proposal] = []
        self._read_at = -1e18
        self._counted: dict[str, int] = {}     # visits already counted per person
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.relations = {k: float(v) for k, v in d.get("relations", {}).items()}
        except (OSError, ValueError):
            pass

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"relations": self.relations}), encoding="utf-8")
        except OSError:
            pass

    def update(self, now: float) -> None:
        if now - self._read_at < READ_EVERY_S:
            return
        self._read_at = now
        models = {}
        people = list(self.people() or [])
        for p in people:
            if getattr(p, "merged_into", ""):
                continue
            visits = list(getattr(p, "visits", []) or [])
            done = self._counted.get(p.id, 0)
            for v in visits[done:]:
                self.tallies.observe(f"person:{p.id}", v[0])
            self._counted[p.id] = len(visits)
            hours = self._usual_hours(p.id)
            mems = self.memories_for(p.label) if p.name else []
            last = float(getattr(p, "last_seen", 0.0) or 0.0)
            models[p.id] = {"id": p.id, "label": p.label, "name": p.name, "confirmed": bool(p.confirmed),
                            "present": bool(last) and now - last <= PRESENT_S,
                            "last_seen_s": round(now - last) if last else None,
                            "visits": len(visits), "usual_hours": hours,
                            "memories": [{"id": i, "text": t} for i, t in mems[:5]],
                            "memory_count": len(mems),
                            "relation": round(self.relations.get(p.id, 0.0), 3)}
        user_mems = self.memories_for(USER)
        models[USER] = {"id": USER, "label": USER, "name": "", "confirmed": True, "present": None,
                        "memories": [{"id": i, "text": t} for i, t in user_mems[:5]],
                        "memory_count": len(user_mems), "relation": round(self.relations.get(USER, 0.0), 3),
                        "mood": self.user_mood()}
        # The user's own face record (faces.py names it "the user"): one person, not two (seen live 2026-12-03).
        for pid in [k for k, m in models.items() if k != USER and USER in (m["label"].lower(), m["name"].lower())]:
            face = models.pop(pid)
            models[USER].update({k: face[k] for k in ("present", "last_seen_s", "visits", "usual_hours")})
            models[USER]["face_id"] = pid
        known = {p.id for p in people} | {USER}
        self.relations = {k: v for k, v in self.relations.items() if k in known}   # a deleted person is forgotten
        with self._lock:
            self.models = models

    def _usual_hours(self, pid: str) -> list[int]:
        rec = self.tallies._data.get(f"person:{pid}")
        if not rec:
            return []
        h = rec["h"]
        total = sum(h)
        return [i for i, c in enumerate(h) if total and c / total >= 0.15]

    def _named(self, text: str) -> list[dict]:
        low = text.lower()
        with self._lock:
            models = list(self.models.values())
        out = []
        for m in models:
            label = m["label"].lower()
            if m["id"] == USER:
                if re.search(r"\bthe user\b", low):
                    out.append(m)
            elif re.search(r"\b" + re.escape(label) + r"\b", low):
                out.append(m)
        return out

    def receive(self, b: Broadcast) -> None:
        mood = self.mood() or {}
        v = float(mood.get("valence", 0.0))
        for m in self._named(b.item.content):
            old = self.relations.get(m["id"], 0.0)
            self.relations[m["id"]] = old + RELATION_STEP * (v - old)
            if m["id"] == USER or b.item.center == self.name:
                continue
            if m["memories"]:
                self.prime([m["label"]] + [x["text"] for x in m["memories"][:4]])
                if re.search(r"\barrived\b|\bat the camera\b|\bcame (in|home)\b", b.item.content.lower()):
                    newest = m["memories"][0]["text"]
                    self._pending.append(Proposal(self.name, "person", f"about {m['label']}: {newest[:160]}",
                                                  0.45, key=f"person:{m['id']}:{int(b.ts // 3600)}",
                                                  cites=(m["memories"][0]["id"],)))

    def propose(self, now: float) -> list[Proposal]:
        out, self._pending = self._pending, []
        return out

    def state(self) -> dict:
        with self._lock:
            return {"people": list(self.models.values())}
