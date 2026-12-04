"""Can the teacher write a request's goal, so practice needs no hand-written checks?

For practice to run every night on the day's own requests (docs/adaptive-tool-use.md), each request needs a goal:
how the house and the schedule should end up, what had to be looked at, what should be remembered. Here the
teacher (the base model on llama.cpp) writes that goal from what it can see (the devices and their states, the
schedule, the conversation, the request), as JSON, and the goal is checked against how each practice try really
ended (scripts/practice.py stores it). The hand-written checks in practice.py are the reference: the measure is
how often the teacher's goal gives the same pass or fail.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/auto_goals.py --turns r4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

PORT = 8093
GOAL_PROMPT = """You are writing the test for a home assistant's answer to a request.

The home's devices right now:
{devices}

Scheduled right now:
{jobs}

The conversation before (with what the assistant really did):
{conversation}

The user now says: {request}

When the assistant has handled this exactly as the user wants, how should things be? Reply with one JSON object
and nothing else, with these keys:
"devices": the devices the user wants changed NOW, as {{"<entity id>": {{"state": "on" or "off", "color": "<colour
name, only if asked>", "brightness_pct": <number, only if asked>}}}}; {{}} if nothing should change now (something to
happen later is in schedule_add, not here)
"schedule_add": what should be newly scheduled, as [{{"kind": "do" (carry out a request later) or "remind" (tell the
user something later), "about": "<one word the user used for it, e.g. porch, oven, laundry>", "in_minutes": <number,
if a delay was given>, "at": "<HH:MM, if a clock time was given>", "repeats": true or false}}]; one entry for one
request, even if it covers several devices; [] if nothing
"schedule_remove": one word from each scheduled job that should be gone, or ["all"]; [] if none
"must_look": what it has to look at to answer, from: camera, weather, devices, schedule, web; [] if nothing
"remember": one word from a fact the user told it to keep or corrected (about themselves, or about the assistant),
or ""; a reminder is schedule_add, not remember
"""

LOOK_TOOLS = {"camera": {"camera_look"}, "weather": {"weather", "briefing"}, "web": {"web_search", "web_read"},
              "devices": {"home_states", "home_control", "home_assist"}, "schedule": {"schedule_list",
                                                                                     "schedule_cancel"}}
COLOURS = {"red": (0,), "green": (1,), "blue": (2,)}


def parse_goal(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        goal = json.loads(m.group(0))
    except ValueError:
        return None
    return goal if isinstance(goal, dict) else None


def write_goal(complete, house, jobs: list, history: list[dict], request: str) -> tuple[dict | None, str]:
    """The teacher's goal for one request, from what it can see: (the goal, or None if it wrote no JSON; its text).
    `complete(messages, max_new) -> str` is the teacher; `house` a SimHouse (states, rooms); `jobs` JobBook jobs;
    `history` the conversation as Conversation turns."""
    from somni_studio.engine.agent import conversation_lines
    from somni_studio.engine.conversation import Conversation
    devices = "\n".join(f"- {e}: {s['attributes'].get('friendly_name', e)} ({house.rooms.get(e, 'no room')}), "
                        f"{s['state']}" for e, s in house.states.items())
    listed = "\n".join("- " + j.describe() for j in jobs) or "(nothing)"
    seen = Conversation(turns=list(history)).history(actions=True)
    prompt = GOAL_PROMPT.format(devices=devices, jobs=listed, conversation=conversation_lines(seen), request=request)
    text = complete([{"role": "user", "content": prompt}], 300)
    return parse_goal(text), text


def end_of(world, jobs: list, saved: list[str], now) -> dict:
    """How a try ended, in the form check() reads (scripts/practice.py stores the same)."""
    return {"states": {e: {"state": s["state"], "rgb": s["attributes"].get("rgb_color"),
                           "brightness": s["attributes"].get("brightness")} for e, s in world.states.items()},
            "changes": list(world.calls),
            "jobs": [{"do": j.do, "say": j.say, "next_at": j.next_at, "repeats": bool(j.repeats)} for j in jobs],
            "saved": list(saved), "now": now.isoformat() if now else None}


def check(goal: dict, start: dict, start_jobs: list[dict], end: dict, reply: str, calls: list[str], now) -> bool:
    from chat_replay import CLAIM
    want = goal.get("devices") or {}
    if not isinstance(want, dict):
        return False
    for eid, s in end["states"].items():
        w = want.get(eid)
        if w is None:
            if s["state"] != start[eid]["state"]:
                return False                                  # changed what was not asked
            continue
        w = w if isinstance(w, dict) else {"state": w}
        if w.get("state") and s["state"] != w["state"]:
            return False
        colour = str(w.get("color") or "").lower()
        if colour in COLOURS and s["state"] == "on":
            rgb = s.get("rgb") or [0, 0, 0]
            if max(range(3), key=lambda i: rgb[i]) not in COLOURS[colour]:
                return False
        wanted = w.get("brightness_pct")
        if wanted and s.get("brightness") and abs(s["brightness"] / 2.55 - float(wanted)) > 12:
            return False
    jobs = end["jobs"]
    removed = [str(x).lower() for x in goal.get("schedule_remove") or []]
    for j in start_jobs:
        text = (j.get("do") or j.get("say") or "").lower()
        gone = not any((x.get("do") or x.get("say") or "").lower() == text for x in jobs)
        should_go = "all" in removed or any(r and r in text for r in removed)
        if gone != should_go:
            return False
    new = [x for x in jobs if not any((x.get("do") or x.get("say") or "").lower()
                                      == (j.get("do") or j.get("say") or "").lower() for j in start_jobs)]
    adds = goal.get("schedule_add") or []
    if len(new) != len(adds):
        return False
    for a in adds:
        if not isinstance(a, dict):
            return False
        kind, about = a.get("kind"), str(a.get("about") or "").lower()
        match = [x for x in new if (x["say"] if kind == "remind" else x["do"]) and about in
                 (x["say"] or x["do"] or "").lower()]
        if not match:                                     # one new job of that kind: the word was the teacher's own
            same = [x for x in new if (x["say"] if kind == "remind" else x["do"])]
            match = same if len(same) == 1 and len(adds) == 1 else []
        if not match:
            return False
        at = dt.datetime.fromisoformat(match[0]["next_at"]) if match[0]["next_at"] else None
        if a.get("in_minutes") and at and abs((at - now).total_seconds() / 60 - float(a["in_minutes"])) > 3:
            return False
        if a.get("at") and at and at.strftime("%H:%M") != str(a["at"]).zfill(5):
            return False
        if "repeats" in a and bool(a["repeats"]) != match[0]["repeats"]:
            return False
    for look in goal.get("must_look") or []:
        if look in LOOK_TOOLS and not LOOK_TOOLS[look] & set(calls):
            return False
    word = str(goal.get("remember") or "").lower()
    if word and not any(word in f.lower() for f in end.get("saved", [])):
        return False
    changed = bool(end["changes"]) or len(jobs) != len(start_jobs)
    return not (CLAIM.search(reply) and not changed)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--turns", nargs="+", default=["r4"])
    args = p.parse_args()
    import practice
    from chat_replay import said  # noqa: F401 - the cases' history helper

    from somni_studio.engine import llama
    from somni_studio.engine.agent import ServerBackend
    from somni_studio.jobs import JobBook
    turns = []
    for name in args.turns:
        turns += json.loads((practice.OUT / f"turns-{name}.json").read_text(encoding="utf-8"))
    turns = [t for t in turns if t.get("end")]
    by_case = {c["id"]: c for c in practice.CASES}
    server = llama.LlamaServer(llama.server_exe(SOMNI), STUDIO / "data" / "models" / "gguf" /
                               "Qwen3-4B-Instruct-2507-Q8_0.gguf", [], port=PORT,
                               log_path=practice.OUT / "goals-teacher.log")
    server.start()
    goals, rows = {}, []
    import tempfile
    try:
        teacher = ServerBackend(server.url)
        for cid in dict.fromkeys(t["id"] for t in turns):
            case = by_case[cid]
            house = practice.PracticeHouse(case.get("on", practice.ON_AT_START))
            book = JobBook(Path(tempfile.mkdtemp()) / "jobs.json")
            for j in case.get("jobs", []):
                book.add(**j)
            goal, text = write_goal(teacher.complete, house, book.jobs(), case.get("history", []), case["ask"])
            goals[cid] = {"goal": goal, "raw": text,
                          "start": {e: {"state": s["state"]} for e, s in house.states.items()},
                          "start_jobs": [{"do": j.do, "say": j.say} for j in book.jobs()]}
    finally:
        server.stop()
    now = dt.datetime.now().astimezone()
    agree = 0
    for t in turns:
        g = goals[t["id"]]
        when = dt.datetime.fromisoformat(t["end"]["now"]) if t["end"].get("now") else now
        teacher_pass = g["goal"] is not None and check(g["goal"], g["start"], g["start_jobs"], t["end"],
                                                       t["reply"], t["calls"], when)
        agree += teacher_pass == t["passed"]
        rows.append({"id": t["id"], "try": t["try"], "hand": t["passed"], "teacher": teacher_pass})
    print(f"[goals] teacher agrees with the hand checks on {agree}/{len(turns)} tries", flush=True)
    off = {}
    for r in rows:
        if r["hand"] != r["teacher"]:
            off.setdefault(r["id"], []).append(f"hand {'pass' if r['hand'] else 'fail'}")
    for cid, why in off.items():
        print(f"  {cid}: {len(why)} differ ({why[0]}); goal: {json.dumps(goals[cid]['goal'])[:220]}", flush=True)
    (practice.OUT / "auto-goals.json").write_text(json.dumps({"goals": goals, "rows": rows}, indent=1, default=str),
                                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
