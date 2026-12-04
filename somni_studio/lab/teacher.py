"""The day's review for the teacher (Claude, headless, no tools) and the lessons it writes."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .paths import CLAUDE, PRACTICE, STUDIO, TEACH

MAX_TURNS = 40

NEW_LESSONS = 12

def state() -> dict:
    f = TEACH / "state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

def save_state(s: dict) -> None:
    TEACH.mkdir(parents=True, exist_ok=True)
    (TEACH / "state.json").write_text(json.dumps(s, indent=1), encoding="utf-8")

# ------------------------------------------------------------------------------------------------ 1. the review
def day_turns(home: Path, since: str) -> list[dict]:
    """The real requests since `since` (a time stamp), each with what was done and what the user said next."""
    from somni_studio.engine import lessons
    every = lessons._rows(home)
    rows = [r for r in every if not r.get("kind") and str(r.get("time", "")) > since]
    # What the house showed after each turn (engine/feedback.py): a device switched back, a reminder pushed back.
    world: dict[str, list[str]] = {}
    for w in every:
        if w.get("kind") == "world" and w.get("of"):
            world.setdefault(w["of"], []).append(str(w.get("detail", ""))[:200])
    out = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        out.append({"time": r.get("time"), "request": r.get("request"),
                    "before": [f"{m['role']}: {str(m.get('content') or '')[:160]}" for m in (r.get("before") or [])
                               if m.get("role") in ("user", "assistant")][-4:],
                    "did": lessons._calls(r), "answer": str(r.get("answer") or "")[:300],
                    "user_next": nxt.get("request") if nxt else None,
                    **({"house_after": world[r["id"]]} if r.get("id") in world else {})})
    return out[-MAX_TURNS:]

def house_and_tools() -> str:
    import teach

    from somni_studio.tools.catalog import TOOLS
    houses = []
    for name in ("teach", *teach.HOUSES):
        house = teach.make_house({"house": name})
        rows = "\n".join(f"- {e}: {s['attributes'].get('friendly_name')} ({house.rooms.get(e)}), "
                         f"{s['state']} at the start" for e, s in house.states.items())
        houses.append(f'HOUSE "{name}"\n{rows}')
    tools = "\n".join(f"- {t.name}({', '.join(t.schema()['function']['parameters'].get('properties', {}))}): "
                      f"{t.schema()['function']['description'][:160]}" for t in TOOLS)
    presets = ", ".join(f"{k} = {v}" for k, v in teach.JOB_PRESETS.items())
    return ("THE TEACHER'S HOUSES (a lesson's \"house\"; default \"teach\")\n" + "\n\n".join(houses)
            + f"\n\nJOB PRESETS (for \"jobs\", house \"teach\" only)\n{presets}\n\nTOOLS\n{tools}")

def review(home: Path, s: dict) -> str:
    import teach
    turns = day_turns(home, s.get("since", ""))
    have = sorted({c["ask"] for c in teach.LESSONS} | {c["ask"] for f in sorted(TEACH.glob("lessons-*.json"))
                                                         for c in teach.lessons_from(f)})
    history = s.get("nights", [])[-5:]
    tried = sorted(PRACTICE.glob("tries-teach-*.txt"), key=lambda f: f.stat().st_mtime)
    weak = tried[-1].read_text(encoding="utf-8")[:6000] if tried else "(not measured yet)"
    spec = (STUDIO / "docs" / "teaching.md").read_text(encoding="utf-8")
    return "\n\n".join([
        spec,
        house_and_tools(),
        "THE LAST NIGHTS (what was trained, what each measure said, and whether it was adopted)\n"
        + (json.dumps(history, indent=1) if history else "(none yet)"),
        "WHERE IT IS WEAK (the last lessons, each tried by the model itself first: the steps it made as the teacher "
        "would, weakest first)\n" + weak,
        f"LESSONS IT ALREADY HAS ({len(have)} requests)\n" + "\n".join(f"- {a}" for a in have),
        f"TODAY'S REAL REQUESTS ({len(turns)})\n" + (json.dumps(turns, indent=1) if turns else "(none today)"),
        f"Write up to {NEW_LESSONS} new lessons as one JSON list, in a ```json block, and nothing else."])

# ------------------------------------------------------------------------------------------------ 2. the teacher
def ask_claude(text: str) -> list[dict]:
    """Claude, headless and with no tools: the review in, lesson JSON out."""
    r = subprocess.run([str(CLAUDE), "-p", "--output-format", "text", "--disallowedTools",
                        "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,NotebookEdit,Agent,Task"],
                       input=text, capture_output=True, text=True, encoding="utf-8", timeout=1800, check=False)
    m = re.search(r"```json\s*(.*?)```", r.stdout, re.S)
    if r.returncode != 0 or not m:
        raise RuntimeError(f"the teacher gave no lessons (exit {r.returncode}): {(r.stderr or r.stdout)[:300]}")
    rows = json.loads(m.group(1))
    if not isinstance(rows, list):
        raise RuntimeError("the teacher's answer is not a list of lessons")
    return rows[:NEW_LESSONS]
