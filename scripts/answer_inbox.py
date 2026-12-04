"""The teacher answers the inbox, unattended (2026-12-02; the user: put Claude in the automatic loop "until somni learns
how to do it itself").

Self-practice (scripts/self_practice.py) files every variation of a taught lesson that Somni could not solve alone in
data/home/teach/inbox/<date>-<skill>.json. Until now the teacher answered those by hand
(scripts/lessons/skills/answer_*_inbox.py): read each variation, decide whether it still asks what the lesson asks
(then teach the lesson again with it) or changed the request (then not). Here that one judgement is the teacher's
(Claude, headless, no tools: the items in, a JSON list of decisions out), and code does the rest exactly as before: each
lesson with taught variations is written again with the same steps and goal and those asks (plus the original), run
by scripts/teach.py and added to the skill pool (scripts/teach_inbox.py); every item is marked answered or not taught,
with the teacher's reason.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/answer_inbox.py [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

INBOX = STUDIO / "data" / "home" / "teach" / "inbox"
SKILLS = STUDIO / "scripts" / "lessons" / "skills"
OUT = STUDIO / "data" / "home" / "teach" / "lessons"
MAX_ITEMS = 60

PROMPT = """You are the teacher of Somni, a small home-assistant model. Somni practised each lesson below in other words
(its own rewordings) and could not do these. For each item decide one thing: does the reworded request still ask
exactly what the lesson's request asks (same action, same devices or plural, same question or command, nothing
dropped or added)? Then it is taught again with that wording ("teach": true). If the rewording changed the request
(a command for a question, one device for two, a correction without "no, I meant", a different time or thing, a
garbled sentence), it is not ("teach": false).

Reply with a JSON list only, one object per item, in order:
[{{"item": <number>, "teach": true or false, "why": "<a few words>"}}]

{items}"""


def open_items() -> list[tuple[Path, int, dict]]:
    out = []
    for f in sorted(INBOX.glob("20*-*.json")):
        try:
            rows = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out += [(f, i, r) for i, r in enumerate(rows) if isinstance(r, dict) and r.get("status") == "open"]
    return out[:MAX_ITEMS]


def lessons_of(skill: str) -> dict:
    found = {}
    for f in sorted(SKILLS.glob(f"{skill}*.json")):
        try:
            rows = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found.update({r["id"]: r for r in rows if isinstance(r, dict) and "id" in r and not r["id"].endswith("-again")})
    return found


def describe(n: int, item: dict, lesson: dict) -> str:
    tried = item.get("tried") or [{}]
    return (f"Item {n}: lesson {item['lesson']}\n  lesson's request: {item.get('original', '')}\n"
            f"  what the lesson does: {json.dumps(lesson.get('steps'), ensure_ascii=False)[:400]}\n"
            f"  reworded request: {item.get('ask', '')}\n"
            f"  Somni did: {', '.join(tried[0].get('calls') or []) or 'no tool'}; said: {tried[0].get('reply', '')[:160]}")


def decide(items: list[tuple[Path, int, dict]], lessons: dict, ask) -> list[dict]:
    text = PROMPT.format(items="\n\n".join(describe(n, it, lessons.get(it["lesson"], {}))
                                           for n, (_f, _i, it) in enumerate(items, 1)))
    reply = ask(text)
    m = re.search(r"\[.*\]", reply or "", re.S)
    got = json.loads(m.group(0)) if m else []
    by = {int(d["item"]): d for d in got if isinstance(d, dict) and str(d.get("item", "")).isdigit()}
    return [by.get(n, {"teach": False, "why": "no decision from the teacher"}) for n in range(1, len(items) + 1)]


def build(items, decisions, lessons) -> list[dict]:
    """Each lesson with taught variations, written again: same steps and goal, those asks and the original."""
    asks: dict[str, list[str]] = {}
    for (_f, _i, item), d in zip(items, decisions):
        if d.get("teach") and item["lesson"] in lessons:
            asks.setdefault(item["lesson"], []).append(item["ask"])
    out = []
    for lid, more in asks.items():
        again = dict(lessons[lid])
        again["id"] = f"{lid}-again"
        again["asks"] = list(dict.fromkeys(more + [str(lessons[lid]["asks"][0])]))
        out.append(again)
    return out


def ask_claude(text: str) -> str:
    from somni_studio.lab.paths import CLAUDE
    r = subprocess.run([str(CLAUDE), "-p", "--output-format", "text", "--disallowedTools",
                        "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,NotebookEdit,Agent,Task"],
                       input=text, capture_output=True, text=True, encoding="utf-8", timeout=1200, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"the teacher did not answer (exit {r.returncode}): {(r.stderr or r.stdout)[:300]}")
    return r.stdout


def main(argv=None, ask=ask_claude, teach_run=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="decide and write the lessons, teach nothing")
    args = p.parse_args(argv)
    items = open_items()
    if not items:
        print("[inbox] nothing open", flush=True)
        return 0
    by_skill: dict[str, list] = {}
    for x in items:
        by_skill.setdefault(x[2].get("skill", "lights"), []).append(x)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.date.today().strftime("%Y%m%d")
    for skill, group in by_skill.items():
        lessons = lessons_of(skill)
        decisions = decide(group, lessons, ask)
        rows = build(group, decisions, lessons)
        taught = sum(1 for d in decisions if d.get("teach"))
        print(f"[inbox] {skill}: {taught}/{len(group)} variations taught again as {len(rows)} lessons", flush=True)
        name = f"{skill}-inbox-{stamp}"
        lesson_file = OUT / f"{name}.json"
        if rows:
            lesson_file.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if rows and not args.dry_run:
            run = teach_run or (lambda n, f: subprocess.run([sys.executable, "-u", str(STUDIO / "scripts" /
                                                                                   "teach_inbox.py"),
                                                             "--name", n, "--lessons", str(f)], cwd=str(STUDIO)))
            run(name, lesson_file)
        for (f, i, _item), d in zip(group, decisions):            # each answer recorded in its inbox file
            data = json.loads(f.read_text(encoding="utf-8"))
            data[i]["status"] = "answered" if d.get("teach") else "not taught: " + str(d.get("why", ""))[:120]
            if d.get("teach"):
                data[i]["answer"] = str(lesson_file.relative_to(STUDIO))
            f.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
