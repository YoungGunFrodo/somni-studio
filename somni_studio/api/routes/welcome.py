"""First start: a new Somni asks what to call the user and what they want it for, and keeps both as memories.

A new install knows its own name and maker (somni/bootstrap.py) and nothing about the person. Two answers given in
the welcome are the user's own words, so they are saved the way the remember tool saves them (user-confirmed,
"about-user", recalled in every answer) and the first sleep learns them. Shown once: it is skipped for good, and an
existing home with anything known about the user never sees it.
"""
from __future__ import annotations

import asyncio
import json
import re
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..state import Studio, get_studio, require_writable

router = APIRouter(prefix="/api", tags=["welcome"])

MARK = "welcome.json"          # in the Somni home: the welcome was answered or skipped
NAME_KEY = "user/preferred-name"
PLANS_KEY = "user/plans-for-somni"


class Answers(BaseModel):
    name: str = Field("", max_length=60)
    uses: list[str] = Field(default_factory=list, max_length=8)
    other: str = Field("", max_length=300)


def _mark(studio: Studio):
    return studio.paths.home / MARK


def _knows_user(studio: Studio) -> bool:
    """Anything about the user already (an existing home): no welcome."""
    from ...engine.recall import PROFILE_TAG
    from ...mind.service import _store
    if not studio.paths.memory_db.exists():
        return False
    store = _store(studio)
    try:
        return any(m.key.startswith("user/") or PROFILE_TAG in (m.tags or []) for m in store.all("active"))
    finally:
        store.db.close()


def needed(studio: Studio) -> bool:
    return not _mark(studio).exists() and not studio.settings.somni.read_only and not _knows_user(studio)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip(".")


def sentences(a: Answers) -> list[tuple[str, str]]:
    """(key, sentence) for each answer given, in the words the remember tool would save."""
    out = []
    name = _clean(a.name)
    if name:
        out.append((NAME_KEY, f"The user wants to be called {name}."))
    uses = [_clean(u) for u in a.uses if _clean(u)] + ([_clean(a.other)] if _clean(a.other) else [])
    # Mid-sentence, each choice starts lowercase ("Coding help" -> "coding help"); an acronym ("AI research") keeps
    # its capitals, and names later in the phrase are untouched.
    uses = [u[:1].lower() + u[1:] if re.match(r"[A-Z][a-z]", u) else u for u in uses]
    if uses:
        listed = uses[0] if len(uses) == 1 else ", ".join(uses[:-1]) + " and " + uses[-1]
        out.append((PLANS_KEY, f"The user plans to use Somni for {listed}."))
    return out


def save(studio: Studio, a: Answers) -> list[str]:
    from sleepai.memory.lint import lint_memory
    from sleepai.memory.store import Memory

    from ...engine.recall import PROFILE_TAG
    from ...mind.service import _store
    from ...somni.store_reader import somni_today
    store = _store(studio, writable=True)
    saved = []
    try:
        row = store.db.execute("SELECT MAX(created_day) FROM memories").fetchone()
        day = somni_today(int(row[0] or 0))
        for key, text in sentences(a):
            m = Memory(key=key, type="fact", summary=text, value=text, strength="user-confirmed",
                       sources=["welcome", "user-confirmed"], tags=[PROFILE_TAG], created_day=day,
                       last_verified_day=day)
            if lint_memory(m):
                continue
            old = store.active_by_key(key)
            saved.append((store.supersede(old.id, m) if old else store.insert(m)).id)
    finally:
        store.db.close()
    return saved


def _done(studio: Studio, how: str) -> None:
    _mark(studio).write_text(json.dumps({"done": how, "at": time.time()}), encoding="utf-8")


@router.get("/welcome")
async def get_welcome(studio: Studio = Depends(get_studio)):
    return {"needed": await asyncio.to_thread(needed, studio)}


@router.post("/welcome")
async def answer_welcome(answers: Answers, studio: Studio = Depends(get_studio)):
    require_writable(studio, "saving the welcome answers")
    if not sentences(answers):
        raise HTTPException(422, "nothing to save: give a name or what Somni is for, or skip")
    ids = await asyncio.to_thread(save, studio, answers)
    _done(studio, "answered")
    return {"saved": ids}


@router.post("/welcome/skip")
async def skip_welcome(studio: Studio = Depends(get_studio)):
    _done(studio, "skipped")
    return {"needed": False}
