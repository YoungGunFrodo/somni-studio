"""A sleep stage after memory formation: each new memory is checked before it is trained.

Formation's own rules (Somni's models/llm.py) drop what is plainly not an answer. This stage looks
at each new memory next to what Somni already knows, and retires it when it is:
  - an error message, not a fact ("The entity response ... is Entity not found.")
  - the assistant talking about itself, unconfirmed by the user (Somni's own description is kept
    by the studio: somni/ identity memories)
  - a repeat of something Somni already knows under another name ("the-user/preferred-name: sir"
    next to the profile's "user/preferred-name"), or of another memory formed the same night

Rules, not the teacher: measured 2026-11-22 on 14 memories, the 4B teacher asked KEEP/DROP/SAME
kept the error message and the assistant's self-description and dropped five real facts the user
gave (the new bulb's name and room: "the user did not confirm it"). Its one right call was a
duplicate, which the rule below finds too. A stronger model (the PC's, later) could judge meaning.

Retired memories keep their row and the reason (status "retired"): never recalled or trained, and
brought back with restore(). Each check is logged in <home>/studio_memory_check.json.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

RETIRED = "retired"
# How things were at one moment is not a fact to keep: a light's colour, a schedule, a request, when someone
# arrived. Tools read the real state live; kept as memories, these went stale and misled answers (2026-11-27:
# "scheduled-state: on for ten minutes" and nine more like it were active, recalled for schedule questions). The
# model reads the meaning (no list of state words); the measured accuracy is in the docstring of moment_check.
MOMENT_TOKENS = 12
MOMENT_PROMPT = """A home assistant is about to keep this as a lasting memory:
{key}: {value}
({summary})

LASTING: a name, a preference, a relationship, where someone lives, what a device is called or which room it is \
in, how to do something.
MOMENT: what Somni's tools read live, or how things were once: a device's state, colour or brightness; a \
schedule, timer, reminder or request; when something happened; what someone was wearing.
Which is it? Answer with one word: LASTING or MOMENT."""
FILE = "studio_memory_check.json"
ERROR = re.compile(r"\b(not found|error|errors|failed|failure|unreachable|unavailable|timed out|time ?out|"
                   r"no response|could not|couldn'?t|cannot|can'?t)\b", re.I)
SELF = {"somni", "assistant", "qwen", "you", "your", "yourself", "ai", "model"}
STRONG = ("user-confirmed", "verified")
IGNORE = {"the", "user", "users", "s", "of", "a", "an", "is", "in", "on", "to", "and", "for", "my", "your"}


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _fold(text))) - IGNORE


def _formed(m) -> bool:
    return any(str(s).startswith("episode:") for s in m.sources)


def _parts(m) -> tuple[set[str], set[str]]:
    subject, _, attribute = m.key.partition("/")
    return _words(subject.replace("-", " ")), _words(attribute.replace("-", " "))


def _says(m, value: str) -> bool:
    v = _fold(value).strip(" .")
    if not v:
        return False
    text = _fold(f"{m.value} {m.summary}")
    return re.search(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])", text) is not None


def why_retire(m, known: list) -> str:
    """The reason to retire memory `m`, or "" to keep it. `known`: memories that count as already
    known (older ones, and the ones kept earlier tonight)."""
    subject, attribute = _parts(m)
    if ERROR.search(str(m.value)):
        return "an error message, not a fact"
    if subject & SELF and m.strength not in STRONG:
        return "the assistant talking about itself (Somni's own description is kept by the studio)"
    for other in known:
        if other.id == m.id or not _says(other, str(m.value)):
            continue
        o_subject, o_attribute = _parts(other)
        if attribute & (o_attribute | o_subject) or (attribute <= o_subject | o_attribute and subject & o_subject):
            return f"already known: {other.key}"
    return ""


def moment_check(m, ask) -> str:
    """The model reads whether `m` is how things were at one moment ("" to keep it). `ask(messages) -> text`.
    Measured 2026-11-27 on 43 labelled memories from the real store (the live 4B, greedy): 24 of 29 momentary ones
    caught, none of the 14 lasting ones lost; the misses keep a stale memory, never drop a real one. How-tos
    (how/..., written by Studio itself) are never asked about."""
    if ask is None or m.key.startswith("how/"):
        return ""
    try:
        answer = ask([{"role": "user", "content": MOMENT_PROMPT.format(key=m.key, value=str(m.value)[:200],
                                                                      summary=str(m.summary)[:300])}])
    except Exception:                            # a failed question keeps the memory
        return ""
    first = re.search(r"\b(LASTING|MOMENT)\b", str(answer or "").upper())
    return "how things were at one moment, which tools read live" if first and first.group(1) == "MOMENT" else ""


def check(store, created: list[str], home: Path | None = None, log=print, ask=None) -> dict:
    """Check the memories formation just made (ids in `created`, in order). `ask(messages) -> text`: the
    teacher, for the one question rules cannot answer (moment_check); without it, the rules alone.
    Returns {"kept": [...ids], "retired": [{"id","key","summary","why"}]}."""
    new = [m for m in (store.get(mid) for mid in created) if m is not None and m.status == "active" and _formed(m)]
    tonight = {m.id for m in new}
    known = [m for m in store.all("active") if m.id not in tonight]
    kept, retired = [], []
    for m in new:
        why = why_retire(m, known) or moment_check(m, ask)
        if not why:
            kept.append(m.id)
            known.append(m)
            continue
        store.update_fields(m.id, status=RETIRED, rejection_reason=f"sleep check: {why}")
        retired.append({"id": m.id, "key": m.key, "summary": m.summary, "why": why})
        log(f"[check] retired {m.key}: {why}")
    out = {"time": time.strftime("%Y-%m-%d %H:%M"), "kept": kept, "retired": retired}
    if home is not None:
        try:
            path = Path(home) / FILE
            history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            history = (history if isinstance(history, list) else [])[-19:] + [out]
            path.write_text(json.dumps(history, indent=1, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError):
            pass
    return out


def retire(store, memory_id: str, why: str) -> None:
    store.update_fields(memory_id, status=RETIRED, rejection_reason=why)


def restore(store, memory_id: str) -> None:
    """Undo a check: the memory is active again (fails if another active memory now has its key)."""
    store.update_fields(memory_id, status="active", rejection_reason="")
