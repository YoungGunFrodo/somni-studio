"""One memory per detail (2026-12-07, the user's request after the proof run).

A sentence memory with several details ("The user's dog Losa is 5 years old and is scared of mirrors") was trained as
one block: questions about one detail name another, the teacher's pairs were mostly dropped, and the proof run learned
0-50% of such details. Short facts in the canonical form ("The age of the user's dog is 5.") were learned 98-100% and
kept for ten nights. So each night, before consolidation, a new sentence memory is filed again as one canonical fact
per detail:

  * the teacher lists the details (subject, attribute, value); each is CHECKED, not trusted: the value must be words of
    the sentence, the subject must not contain the value, the attribute is a short label
  * two or more good details: each becomes its own memory (key "<parent key>/<attribute>", same strength and sources),
    and the sentence stays in the store for recall at wake but is never trained (never_consolidate)
  * a sentence that changes (a correction supersedes it): its new details supersede the old ones key by key, and an
    old detail the new sentence no longer has is retired with it, so the stale-beliefs gate checks none is still said
  * 2026-12-08 (the proof run: changed details learned 0-25%): a new version of a sentence that was split is always
    filed as details, even with only one (the moved garage key came back as one detail, was trained whole, and the
    old "under the loose tile" stayed active beside it); and an old detail is kept when the new sentence still says
    its value (the uncle moved; his name "Fave" was in the new sentence but not listed, and was wrongly retired)
"""
from __future__ import annotations

import re

from ..lookup import _words, graded_by_coverage, is_lookup
from ..memory.store import Memory
from ..phrasings import parse

SPLIT_TAG = "split"            # on the sentence, once filed as details
DETAIL_TAG = "detail"          # on each detail memory


def _norm(text: str) -> str:
    return " ".join(_words(text))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def candidates(store) -> list[Memory]:
    """New sentence memories with details to file: active, not yet trained or split, not a lesson, list or how-to,
    and not already one canonical fact."""
    out = []
    for m in store.all("active"):
        if (m.consolidated_in or m.never_consolidate or SPLIT_TAG in (m.tags or []) or DETAIL_TAG in (m.tags or [])
                or str(m.key).startswith("lesson/") or is_lookup(m) or parse(m) or not graded_by_coverage(m)):
            continue
        out.append(m)
    return out


def checked(memory, details) -> list[tuple[str, str, str]]:
    """The teacher's details that hold up against the sentence itself."""
    text = _norm(memory.value)
    seen, out = set(), []
    for subject, attr, value in details:
        v, s, a = _norm(value), _norm(subject), _norm(attr)
        if (not v or not s or not a or len(a.split()) > 4 or len(v.split()) > 8
                or f" {v} " not in f" {text} " or f" {v} " in f" {s} " or a in seen):
            continue
        seen.add(a)
        out.append((subject.strip().rstrip("."), attr.strip().rstrip(".").lower(), value.strip().rstrip(".")))
    return out


def split_details(system, day: int = 0) -> dict:
    """File each new sentence memory as one memory per detail. Returns counts for the night's report."""
    store, teacher = system.store, system.teacher
    if not hasattr(teacher, "split_details"):
        return {"split": 0, "details": 0, "retired": 0}
    split = made = retired = 0
    for m in candidates(store):
        try:
            details = checked(m, teacher.split_details(m))
        except Exception:                       # one sentence failing must not stop a sleep
            details = []
        replaces_split = _replaces_split(store, m)
        if len(details) < (1 if replaces_split else 2):
            if replaces_split:                   # nothing usable: the new sentence is trained whole, the old details go
                retired += _retire_children(store, m, set(), keep_said=True)
            continue
        fresh = set()
        for subject, attr, value in details:
            key = f"{m.key}/{_slug(attr)}"
            fresh.add(key)
            child = Memory(key=key, type="fact", summary=f"The {attr} of {subject} is {value}.", value=value,
                           strength=m.strength, sources=list(m.sources or []) + [f"split:{m.id}"],
                           tags=list(m.tags or []) + [DETAIL_TAG], created_day=m.created_day or day,
                           last_verified_day=m.last_verified_day or day)
            old = store.active_by_key(key)
            if old is None:
                store.insert(child)
            elif _norm(old.value) != _norm(value):
                store.supersede(old.id, child)
            else:
                continue
            made += 1
        retired += _retire_children(store, m, fresh, keep_said=True)
        store.update_fields(m.id, never_consolidate=True)
        store.set_tags(m.id, list(m.tags or []) + [SPLIT_TAG])
        split += 1
    return {"split": split, "details": made, "retired": retired}


def _replaces_split(store, m) -> bool:
    """m is a new version of a sentence that was filed as details."""
    old = store.get(m.supersedes) if getattr(m, "supersedes", None) else None
    return old is not None and SPLIT_TAG in (old.tags or [])


def _retire_children(store, m, fresh: set, keep_said: bool) -> int:
    """Details of an earlier version of this sentence that the new one no longer has. With keep_said, a detail whose
    value the new sentence still says is kept (it was only left out of the list)."""
    text = f" {_norm(m.value)} "
    n = 0
    for old in store.all("active"):
        if not (old.key.startswith(f"{m.key}/") and DETAIL_TAG in (old.tags or []) and old.key not in fresh):
            continue
        if keep_said and f" {_norm(old.value)} " in text:
            continue
        store.update_fields(old.id, status="superseded", superseded_by=m.id)
        n += 1
    return n
