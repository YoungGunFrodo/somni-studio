"""Plain copies of recorded lesson turns: no butler manner, no retired identity notes (2026-12-04).

k7's recorded lessons (data/sim/practice/turns-teach-*.json) were made when every prompt carried the seeded
identity notes (somni/style: "an AI butler ... addresses the user as sir", what it is, its model, its memory, its
connections) and the user's preferred-name note, and every reply said "sir". The notes are retired (Somni finds
those things out itself) and the lesson sources are plain (7c9b138), but these recordings, which training reads,
still teach the manner. This writes a copy of each with:
  - the retired notes and the preferred-name note taken out of every prompt (the live prompt no longer has the
    former; the latter is recalled only when it fits, and a reply that follows it is then its own choice);
  - "sir" taken out of everything the assistant says (replies, lesson steps), and of the checks and extra
    examples that quote its replies.
Nothing else changes (steps, tool calls, misses to repeat), so a retrain on the copies differs from k7 only in
manner.

    python scripts/plain_turns.py teach-k4 teach-lights2 teach-reminders     -> turns-teach-k4-plain.json, ...
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
PRACTICE = STUDIO / "data" / "sim" / "practice"
DROP_NOTES = re.compile(r"^[ \t]*- \[[^\]]*\] (?:somni/(?:what-it-is|base-model|connections|style|memory)"
                        r"|user/preferred-name):[^\n]*\n?", re.M)


def plain_words(text: str) -> str:
    text = re.sub(r",\s*sir\b", "", text)
    text = re.sub(r"\bSir,\s*(\w)", lambda m: m.group(1).upper(), text)
    return re.sub(r"\bsir\b\s*", "", text)


def plain_message(m: dict, quoted: bool = False) -> dict:
    """quoted: the check and extra-example prompts quote the assistant's reply inside their user turn."""
    if not isinstance(m, dict) or not isinstance(m.get("content"), str):
        return m
    content = DROP_NOTES.sub("", m["content"])
    if quoted or m.get("role") == "assistant":
        content = plain_words(content)
    return {**m, "content": content}


def plain_turn(t: dict) -> dict:
    t = dict(t)
    t["reply"] = plain_words(t.get("reply") or "")
    for key in ("prefix", "lesson"):
        t[key] = [plain_message(m) for m in t.get(key) or []]
    t["checks"] = [{**c, "prompt": [plain_message(m, True) for m in c.get("prompt") or []]} if isinstance(c, dict) else c
                   for c in t.get("checks") or []]
    t["extra_examples"] = [{**e, "messages": [plain_message(m, True) for m in e.get("messages") or []]}
                           if isinstance(e, dict) else e for e in t.get("extra_examples") or []]
    return t


def count(obj, pattern) -> int:
    return len(re.findall(pattern, json.dumps(obj), re.I))


def main(names: list[str]) -> int:
    for name in names:
        src = PRACTICE / f"turns-{name}.json"
        turns = json.loads(src.read_text(encoding="utf-8"))
        out = [plain_turn(t) for t in turns]
        dst = PRACTICE / f"turns-{name}-plain.json"
        dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
        sir = r"\bsir\b"
        print(f"[plain] {name}: {len(out)} turns; 'sir' {count(turns, sir)} -> {count(out, sir)}, "
              f"butler note {count(turns, 'somni/style')} -> {count(out, 'somni/style')} -> {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
