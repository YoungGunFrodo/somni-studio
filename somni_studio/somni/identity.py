"""Who the assistant is: a few core memories every home starts with.

Without them a fresh model answers "I am Qwen, made by Alibaba": it has no idea it is Somni, that
it runs in this studio, or that it can remember things. These are ordinary Somni memories
(user-confirmed, so sleep trains them in like any other), tagged "identity". Recall always puts
them in the model's context (engine/recall.py), whatever the question.

ensure_identity() adds any that are missing; it never overwrites one the user has changed (a memory
with the same key but a different, non-studio source is left alone).

2026-12-04: only what a person is told about themselves is seeded now: their name and where they come
from. What it is for, how it should speak, which model it thinks with, how its memory works and what
it can connect to were handed to it as facts; the user wants Somni self-aware "in the way a person is",
not prompted. It can find those out itself (tools look_at_myself, system_status), and its manner grows
from its own life. The seeded ones still in a home are retired (reversibly, memory_check.restore).
"""
from __future__ import annotations

from .home import HomePaths, base_model

IDENTITY_TAG = "identity"
SOURCE = "studio:identity"


def _model_name(model: str) -> str:
    """A readable name for a model id or a local snapshot folder."""
    text = model.replace("\\", "/")
    if "/snapshots/" in text and "models--" in text:
        text = text.split("models--", 1)[1].split("/snapshots/", 1)[0].replace("--", "/")
    return text


def core_memories(model: str) -> list[tuple[str, str, str]]:
    """(key, summary, value) for each core memory."""
    return [
        ("somni/name", "The assistant's name is Somni.", "Somni"),
        ("somni/creator",
         "Somni is built from Somni Studio (its interface) and the Somni sleep-learning memory framework, both "
         "open source. The language model underneath is made by someone else and can be swapped; the "
         "memories stay.",
         "Somni Studio and the Somni framework, open source; the model can be swapped"),
    ]


# Seeded before 2026-12-04; retired by ensure_identity when still the studio's own (never a user's version).
NO_LONGER_SEEDED = ("somni/what-it-is", "somni/base-model", "somni/connections", "somni/style", "somni/memory")


CONNECTION_TAGS = ["connections"]          # not "somni": shared with identity, it pulled branches together


def note_connection(paths: HomePaths, thing: str, sentence: str) -> None:
    """A memory of what Somni is connected to, made when something is connected or disconnected (from
    chat or the Connect tab), so it knows and, after sleep, has learned what it is hooked up to."""
    import re

    from sleepai.memory.store import Memory, MemoryStore
    key = "somni/connected/" + (re.sub(r"[^a-z0-9]+", "-", thing.lower()).strip("-")[:48] or "thing")
    store = MemoryStore(paths.memory_db)
    try:
        existing = store.active_by_key(key)
        if existing is not None and existing.summary == sentence:
            return
        memory = Memory(key=key, type="fact", summary=sentence, value=sentence, strength="verified",
                        sources=[SOURCE], tags=CONNECTION_TAGS)
        if existing is None:
            store.insert(memory)
        else:
            store.supersede(existing.id, memory)
    finally:
        store.db.close()


def ensure_identity(paths: HomePaths) -> int:
    """Add missing core memories (and refresh the base-model one). Returns how many changed."""
    from sleepai.memory.store import Memory, MemoryStore
    store = MemoryStore(paths.memory_db)
    changed = 0
    try:
        for key, summary, value in core_memories(base_model(paths)):
            existing = store.active_by_key(key)
            if existing is not None:
                if SOURCE not in existing.sources or existing.summary == summary:
                    continue                     # the user's own version, or already current
                memory = Memory(key=key, type="fact", summary=summary, value=value, strength="user-confirmed",
                                sources=[SOURCE], tags=[IDENTITY_TAG, "somni"])
                store.supersede(existing.id, memory)
            else:
                store.insert(Memory(key=key, type="fact", summary=summary, value=value, strength="user-confirmed",
                                    sources=[SOURCE], tags=[IDENTITY_TAG, "somni"]))
            changed += 1
        from .memory_check import retire
        for key in NO_LONGER_SEEDED:
            old = store.active_by_key(key)
            if old is not None and SOURCE in old.sources:
                retire(store, old.id, "no longer seeded (2026-12-04): Somni finds this out about itself")
                changed += 1
        for m in store.all("active"):            # older connection notes were tagged "somni, connections"
            if m.key.startswith("somni/connected/") and SOURCE in m.sources and list(m.tags) != CONNECTION_TAGS:
                store.set_tags(m.id, CONNECTION_TAGS)
                changed += 1
    finally:
        store.db.close()
    return changed
