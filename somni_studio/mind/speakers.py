"""Who is talking (the user, 2026-11-23: Somni should remember things about different people, whether they say
who they are in chat, are recognised at the camera, or later by their voice).

Each chat request gets a speaker, from (first that applies):
  1. their own words at the start: "this is Sam", "it's Sam here", "I'm Sam" (or "it's me": the user);
  2. the last speaker, if they spoke in the last STICKY_S (a conversation keeps its speaker);
  3. the camera: exactly one person matched at it in the last CAMERA_S (faces.FaceWatch.in_view);
  4. otherwise the user (the PC's owner).
A name from their own words is checked by the model ("It's Monday, what's on?" is not Monday speaking): the
check runs as a thought, after the answer, and a "no" takes the name back (the conversation is the user's
again, and nothing is written down for it). Verdicts are kept per name in speakers.json. Without the model
(tests, no engine) a short list of words that are not names stands in.
Only someone other than the user is written down: <home>/speakers.json maps each conversation (episode) to
its speaker, so at sleep their facts become memories about them, not the user (somni/sleep_entry.py,
per_person). The model is told who is speaking (engine/providers.py, a live note).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

STICKY_S = 600
CAMERA_S = 120
OWNER = "the user"
SAID = re.compile(r"^\W*(?i:(?:hi|hey|hello|yo)\W+)?(?i:somni\W+)?(?i:this is|it'?s|i'?m|i am|my name is)\s+"
                  r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)(?:\s+here)?\b")
ITS_ME = re.compile(r"^\W*(?:(?:hi|hey|hello)\W+)?(?:it'?s|this is) me\b", re.I)
NOT_NAMES = {"Somni", "Sorry", "Okay", "Ok", "Not", "Just", "Back", "Home", "Here", "Done", "Fine", "Good", "Going",
             "Trying", "Looking", "So", "Still", "Really", "The", "A", "An", "Sure", "Gonna", "About"}


class Speakers:
    def __init__(self, path: Path | None, clock=time.time,
                 in_view: Callable[[float], list[tuple[str, bool]]] | None = None,
                 check_name: Callable[[str, str], object] | None = None,
                 voice: Callable[[], dict | None] | None = None) -> None:
        self.path = Path(path) if path else None
        self.clock = clock
        self.in_view = in_view                     # seconds -> [(label, is the user)] matched at the camera
        # (name, their words) -> True/False/None, or a Future of one: is that person saying who they are?
        self.check_name = check_name
        # speech/voices.py: whose voice the request just said was in ({"who": name or None, ...}), or None.
        self.voice = voice
        self._names: dict[str, bool] = {}          # the model's verdicts
        self._unsure: dict[str, list[str]] = {}    # name -> episodes written before its verdict
        self._checking: set[str] = set()
        self._lock = threading.Lock()
        self._current: tuple[str, str] | None = None      # (name, how) for someone other than the user
        self._since = 0.0
        self._pending: tuple[str, str] | None = None
        self._episodes: dict[str, str] = {}
        if self.path and self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                self._episodes = saved.get("episodes", {})
                self._names = {str(k): bool(v) for k, v in saved.get("names", {}).items()}
            except (OSError, ValueError, AttributeError):
                log.warning("speakers.json could not be read; starting fresh")

    def resolve(self, question: str) -> tuple[str, str] | None:
        """(name, how) when someone other than the user is speaking; None for the user."""
        now = self.clock()
        if ITS_ME.search(question):
            return None
        m = SAID.search(question)
        if m and self._may_be_name(m.group(1), question):
            return m.group(1), "they said so"
        # Their voice, when it is someone Somni knows by voice: before the conversation so far, so a new speaker
        # taking over is noticed (people do this by ear when they cannot see who is talking).
        heard = None
        if self.voice is not None:
            try:
                heard = self.voice()
            except Exception:
                log.exception("could not ask whose voice it was")
        if heard and heard.get("who"):
            name = heard["who"]
            if name.strip().lower() == OWNER:
                return None
            return name, "recognised by voice"
        with self._lock:
            if self._current is not None and now - self._since <= STICKY_S:
                return self._current
            if self._current is None and self._since and now - self._since <= STICKY_S:
                return None                                   # the user is still talking
        seen = []
        if self.in_view is not None:
            try:
                seen = self.in_view(CAMERA_S)
            except Exception:
                log.exception("could not ask the camera who is in view")
        if len(seen) == 1 and not seen[0][1]:
            return seen[0][0], "seen at the camera"
        return None

    def _may_be_name(self, name: str, question: str) -> bool:
        if self.check_name is None:
            return name.split()[0] not in NOT_NAMES
        with self._lock:
            verdict = self._names.get(name)
        if verdict is None:
            self._ask(name, question)
            with self._lock:
                verdict = self._names.get(name)
        return True if verdict is None else verdict          # unsure: a name until the model says otherwise

    def _ask(self, name: str, question: str) -> None:
        with self._lock:
            if name in self._checking:
                return
            self._checking.add(name)
        try:
            got = self.check_name(name, question)
        except Exception:
            log.exception("could not ask the model about a name")
            got = None
        if hasattr(got, "add_done_callback"):
            got.add_done_callback(lambda f: self._heard(name, None if f.exception() else f.result()))
        else:
            self._heard(name, got)

    def _heard(self, name: str, verdict) -> None:
        with self._lock:
            self._checking.discard(name)
            if verdict is None:                               # no answer (a question came first): ask next time
                return
            self._names[name] = bool(verdict)
            unsure = self._unsure.pop(name, [])
            if not verdict:
                log.info("'%s' is not someone saying their name; taken back", name)
                if self._current is not None and self._current[0] == name:
                    self._current = None                      # the user's conversation again
                if self._pending is not None and self._pending[0] == name:
                    self._pending = None
                for eid in unsure:
                    if self._episodes.get(eid) == name:
                        del self._episodes[eid]
        self._save()

    def current(self) -> tuple[str, str] | None:
        with self._lock:
            if self._current is not None and self.clock() - self._since <= STICKY_S:
                return self._current
            return None

    def on_bus(self, kind, payload: dict) -> None:
        value = getattr(kind, "value", kind)
        if value == "chat.start" and not payload.get("scheduled"):
            who = self.resolve(str(payload.get("question", "")))
            with self._lock:
                self._current, self._since = who, self.clock()
                self._pending = who
        elif value == "chat.done":
            eid = payload.get("episode_id")
            with self._lock:
                who = self._pending
                self._pending = None
            if eid is not None and who is not None:
                self._note(str(eid), who[0])

    def of(self, episode_id) -> str | None:
        with self._lock:
            return self._episodes.get(str(episode_id))

    def _note(self, episode_id: str, name: str) -> None:
        with self._lock:
            self._episodes[episode_id] = name
            if self.check_name is not None and name not in self._names:
                self._unsure.setdefault(name, []).append(episode_id)
        self._save()

    def _save(self) -> None:
        if not self.path:
            return
        with self._lock:
            data = {"episodes": dict(self._episodes), "names": dict(self._names)}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                log.warning("could not save speakers.json")


def speaking_note(who: tuple[str, str] | None) -> str | None:
    if who is None:
        return None
    name, how = who
    return (f"Speaking now: {name} ({how}), not the usual user. What they say about themselves (I, my) is about "
            f"{name}, not the user.")
