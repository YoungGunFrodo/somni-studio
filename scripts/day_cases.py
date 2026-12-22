"""The day's failures as cases to practise at night (the skills loop, docs/skills-loop.md).

Live Somni logs every tool turn (engine/lessons.py, <home>/tool_lessons.jsonl): the request, the steps, the outcome
read back where it can be, the corrections the in-loop checker made (each with the draft it corrected), and the
user's own corrections (rows of kind "correction", `of` = the turn they correct). A turn is a failure when it was
corrected, when its action read back wrong, or when the user said it was wrong.

Each failure becomes a case in the problem format (exam.cases_of), with a check of what success is:
  evidence  the action reads back as asked (the house goal "states"), or the reply rests on a tool that ran
  checker   the turn was only corrected by the in-loop checker (it stopped short, said nothing): success is
            reaching the end without a correction (reward_dataset.score: a win that needed one counts half)
  teacher   no check can be made from the log (the user said it was wrong and why is in their words): listed
            for the teacher or the user, never practised on a guess

    python scripts/day_cases.py [--home data/home] [--since 2026-12-01] --out cases.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The in-loop checker's corrections (engine/agent.py _correct), by what success then needs.
NEEDS_TOOL = {"answered without using a tool", "said what no tool result shows", "claimed more than it could do",
              "said it worked after every action failed"}
NEEDS_FINISH = {"stopped before finishing", "stopped before the goal was reached",
                "still not done when the checks ran out", "said nothing"}
WANT = {"turn_on": "on", "turn_off": "off", "set": "on"}


def load(home: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """The tool turns, and the user's corrections of each (by the turn's id)."""
    rows = [json.loads(x) for x in (home / "tool_lessons.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    turns = [r for r in rows if "request" in r and "steps" in r]
    for i, r in enumerate(turns):
        r.setdefault("id", f"n{i}")                    # the first turns were logged before turns had ids
    said: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("kind") == "correction" and r.get("of"):
            said.setdefault(r["of"], []).append(r)
    return turns, said


def calls_of(turn: dict) -> list[dict]:
    """The calls the turn made, with their arguments (as dicts)."""
    out = []
    for m in turn.get("steps") or []:
        for c in m.get("tool_calls") or []:
            args = c["function"].get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            out.append({"name": c["function"]["name"], "args": args or {}})
    return out


def wanted_states(turn: dict) -> dict[str, str]:
    """For a house action that failed: what each device should read back as (from the call's own arguments)."""
    want = {}
    for c in calls_of(turn):
        if c["name"] == "home_control":
            ent, act = c["args"].get("entity_id") or c["args"].get("entity"), c["args"].get("action")
            if isinstance(ent, str) and act in WANT:
                want[ent] = WANT[act]
    return want


def case_of(turn: dict, user_said: list[dict]) -> dict | None:
    """The case for one failed turn, or None when the turn did not fail."""
    kinds = {c.get("kind") for c in turn.get("corrected") or [] if isinstance(c, dict)}
    failed_action = turn.get("outcome") in ("failed", "partly done")
    if not kinds and not failed_action and not user_said:
        return None
    base = {"id": f"day-{turn['id']}", "asks": [turn["request"]], "from": turn["id"], "time": turn.get("time", ""),
            "day": int(turn.get("day") or 0),
            "history": [{"role": m["role"], "content": m["content"]} for m in turn.get("before") or []
                        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)],
            "why": sorted(kinds) + (["action read back wrong"] if failed_action else []) +
            [f"user: {u.get('said', '')[:200]}" for u in user_said]}
    want = wanted_states(turn) if failed_action else {}
    if want:
        return {**base, "check": "evidence", "goal": {"states": want}}
    if user_said:
        return {**base, "check": "teacher"}            # the user's words say what was wrong; no check from the log
    if kinds & NEEDS_TOOL:
        return {**base, "check": "evidence", "goal": {"tool_used": True}}
    if kinds & NEEDS_FINISH:
        return {**base, "check": "checker", "goal": {"tool_used": True}}
    return {**base, "check": "teacher"}


MAX_FILE_CHARS = 20000


def pc_copy(home: Path) -> dict:
    """The practice PC for the day's own requests (scripts/sandbox.py): a copy of Somni's folder (text files), its
    active memories to search (never changed: what it remembers in practice stays in the copy), the real web (read
    only), and take_on kept in the copy."""
    import sqlite3
    files = {}
    root = Path(home) / "workspace"
    for f in sorted(root.rglob("*")) if root.exists() else []:
        if f.is_file():
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue                               # not text: left out of the copy
            files[f.relative_to(root).as_posix()] = text[:MAX_FILE_CHARS]
    memories = []
    db_path = Path(home) / "memory.db"
    if db_path.exists():
        db = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            memories = [{"key": k, "summary": s} for k, s in
                        db.execute("SELECT key, summary FROM memories WHERE status = 'active'")]
        finally:
            db.close()
    return {"workspace": files, "memories": memories, "real_web": True, "take_on": True}


def failures(home: Path, since_day: int = 0, since: str = "") -> list[dict]:
    """The failures from this day (a date ordinal, as live lessons count days) or date (YYYY-MM-DD) on."""
    turns, said = load(Path(home))
    out = []
    for t in turns:
        if (since and str(t.get("time", "")) < since) or int(t.get("day") or 0) < since_day:
            continue
        c = case_of(t, said.get(t["id"], []))
        if c:
            out.append(c)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=str(ROOT / "data" / "home"))
    p.add_argument("--since", default="", help="only turns from this date on (YYYY-MM-DD)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    turns, _said = load(Path(a.home))
    cases = failures(Path(a.home), since=a.since)
    Path(a.out).write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    n = Counter(c["check"] for c in cases)
    print(f"{len(turns)} tool turns, {len(cases)} failures: {dict(n)}")
    print("why:", dict(Counter(w.split(':')[0] for c in cases for w in c["why"]).most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
