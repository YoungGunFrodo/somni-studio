"""Memories form while awake (2026-12-08).

Conversations became memories only at the start of a sleep. With the nightly sleep off, 14 conversations (Dec 1-8)
sat unread, and Somni could not recall what the user had told it since: the memory store is meant to be the
short-term store BEFORE training (the user, 2026-12-04), and sleep only trains what is in it. So a conversation that
has ended (the open one never) is now read into memories while Somni is awake and idle, with the model already
loaded, exactly as a sleep's formation would read it: the same framework step (run_formation), the same teacher
settings, and the same checks after it (the user's corrections become lessons; every new memory is checked). A sleep
then finds the episode formed and trains its memories as usual.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from types import SimpleNamespace

log = logging.getLogger(__name__)

MAX_EPISODES = 6                 # read at most this many in one go; the rest next time (the mind stays responsive)
_lock = threading.Lock()
THINK_TOKENS = 5000             # room to think before the answer


class _Without:
    """The store, with the open conversation (and anything past the batch) hidden from formation."""

    def __init__(self, store, skip: set, limit: int) -> None:
        self._store, self._skip, self._limit = store, skip, limit

    def __getattr__(self, name):
        return getattr(self._store, name)

    def unformed_episodes(self):
        return [e for e in self._store.unformed_episodes() if e.id not in self._skip][:self._limit]

    def count_unformed(self) -> int:
        return len(self.unformed_episodes())


def make_teacher(url: str, home: str | None):
    """The framework's teacher over Studio's own model server, THINKING ON, with the settings Studio's sleeps use
    (sleep_entry.studio_settings). Measured 2026-12-08 on the real home's conversations: with thinking off the model
    returned [] for every one (real sleeps formed 0 memories from 14 conversations); thinking first, it kept the
    user's game, where they live, why "sir". The thinking needs room, so the reply's budget is raised."""
    import json
    import urllib.request

    from sleepai.models.llm import LLMTeacher

    from ..engine import model_profile

    class AwakeTeacher(LLMTeacher):
        def _chat(self, messages, temperature: float = 0.2, max_tokens: int = 1024) -> str:
            payload = {"messages": messages, "temperature": max(temperature, 0.6), "max_tokens": max_tokens + THINK_TOKENS}
            model_profile.think_payload(payload, model_profile.of_server(self.url), True)
            req = urllib.request.Request(self.url.rstrip("/") + "/v1/chat/completions",
                                         data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1200) as r:
                text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
            return model_profile.strip_thinking(text)

    teacher = AwakeTeacher(url)
    if hasattr(teacher, "second_look"):
        teacher.second_look, teacher.pair_styles = True, True
        if home:
            from .sleep_entry import speakers_of
            teacher.speaker_of = speakers_of(home)
    return teacher


def form_now(store, teacher, home: str, open_episode: int | None, day: int, hooks=None) -> dict:
    """Read the ended conversations into memories. Returns what was done, for the log."""
    from sleepai.sleep.formation import run_formation
    view = _Without(store, {open_episode} if open_episode else set(), MAX_EPISODES)
    if not view.unformed_episodes():
        return {"episodes": 0}
    result = run_formation(view, teacher, day=day)
    if hooks is None:
        from .hooks import StudioHooks
        hooks = StudioHooks(home, train_extra=False)
    # The night's own checks after formation: corrections -> lessons, every new memory checked (kept or retired).
    hooks.after_formation(SimpleNamespace(store=store, teacher=teacher), result, day)
    return {"episodes": result.episodes, "created": len(result.created), "updated": len(result.updated),
            "superseded": len(result.superseded), "rejected": len(result.rejected)}


def _note(studio, **what) -> None:
    """<home>/mind/awake_formation.json: the last attempt and why it did or did not run (the console is hidden)."""
    import json
    import time
    try:
        (studio.paths.home / "mind" / "awake_formation.json").write_text(
            json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **what}), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def form_awake(studio) -> dict | None:
    """Called by the mind's housekeeping. Runs only when the machine is free (no game, no sleep, not answering, the
    model loaded) and never twice at once; None when it did not run."""
    if studio.settings.somni.read_only or not _lock.acquire(blocking=False):
        return None
    try:
        from ..mind.service import _store, may_think
        why = may_think(studio)
        if why:
            _note(studio, ran=False, why=why)
            return None
        status = studio.engine.status()
        if status.get("state") != "ready":
            _note(studio, ran=False, why=f"model {status.get('state')}")
            return None
        url = getattr(getattr(studio.engine, "_provider", None), "url", None)
        if not url:
            _note(studio, ran=False, why="no model server address")
            return None
        _note(studio, ran=True, why="forming")
        env = getattr(studio.engine, "_tool_env", None)
        conv = getattr(env, "conversation", None)
        open_episode = conv.episode if conv is not None and not conv._stale(None) else None
        store = _store(studio, writable=True)
        try:
            row = store.db.execute("SELECT MAX(COALESCE((SELECT MAX(day) FROM episodes), 0), "
                                   "COALESCE((SELECT MAX(created_day) FROM memories), 0))").fetchone()
            from .store_reader import somni_today
            day = somni_today(int(row[0] or 0))
            home = str(studio.paths.home)
            out = form_now(store, make_teacher(url, home), home, open_episode, day)
        finally:
            store.db.close()
        if out.get("episodes"):
            log.info("formed while awake: %s", out)
        _note(studio, ran=True, done=out)
        return out
    except Exception as exc:  # noqa: BLE001 - never breaks the mind
        log.exception("forming memories while awake failed")
        _note(studio, ran=False, why=f"failed: {type(exc).__name__}: {exc}")
        return None
    finally:
        _lock.release()
