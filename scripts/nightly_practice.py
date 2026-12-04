"""Practice the day's real requests in a copy of the house, before a sleep (docs/adaptive-tool-use.md).

1. The copy: the real house's devices, states and rooms, read from Home Assistant (read only: nothing is changed),
   with the schedule as it is now. Every try runs against the copy, never the house.
2. The requests: the day's tool turns (tool_lessons.jsonl), each with the conversation it was asked in.
3. The goal of each: written by the teacher (scripts/auto_goals.py), since nobody hand-writes checks for the day's
   requests. Requests it writes no goal for are left out.
4. Tries: the real assistant, several times each (greedy and sampled), as in scripts/practice.py.
5. What the wins teach, as training examples: <home>/practice/night-<day>.json. The sleep adds them (and earlier
   nights', as rehearsal) to the night's training (somni/hooks.py StudioHooks.extra_examples), when somni.practice_nights is
   on; the gates and the morning review judge the result like any night.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/nightly_practice.py --home data/home
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

TEACHER_PORT = 8093
MAX_REQUESTS = 30                 # a night's practice at most (about 4 tries x 20 s each)
MAX_DEVICES = 60
KEEP = ("light", "switch", "fan", "media_player", "climate", "scene", "input_boolean", "lock", "cover", "sensor")
GONE = ("unavailable", "unknown")


def snapshot(config: dict) -> tuple[dict, dict]:
    """The real house as it is now: {entity: raw state}, {entity: room}. Read only (GET states, the rooms
    template)."""
    from somni_studio.integrations import ha_features
    from somni_studio.integrations.home_assistant import _get, token_for
    states = {}
    for s in _get(config["url"], token_for(config), "/api/states") or []:
        eid = str(s.get("entity_id", ""))
        domain = eid.split(".", 1)[0]
        if domain not in KEEP or s.get("state") in GONE:
            continue
        if domain == "sensor" and (s.get("attributes") or {}).get("device_class") not in ("temperature", "humidity"):
            continue
        states[eid] = s
    states = dict(list(states.items())[:MAX_DEVICES])
    try:
        rooms = {e: r for e, r in ha_features.rooms(config).items() if e in states}
    except Exception:                               # no rooms: the copy has none either
        rooms = {}
    return states, rooms


def twin_class():
    import chat_replay

    class TwinHouse(chat_replay.SimHouse):
        """A copy of the real house: its devices and rooms, starting as they are now."""

        def __init__(self, states: dict, rooms: dict) -> None:
            super().__init__()
            self.states = json.loads(json.dumps(states))
            self.rooms = dict(rooms)
            for s in self.states.values():
                s.setdefault("attributes", {}).setdefault("friendly_name", s["entity_id"])
    return TwinHouse


def requests_of(home: Path, since_day: int) -> list[dict]:
    """The day's tool turns as practice cases: {id, ask, history}, each request once."""
    from somni_studio.engine import lessons
    seen, out = set(), []
    for row in lessons._rows(home):
        ask = str(row.get("request") or "").strip()
        if not ask or row.get("kind") or int(row.get("day") or 0) < since_day or ask.lower() in seen:
            continue
        seen.add(ask.lower())
        history = [{"role": m["role"], "content": m.get("content") or ""} for m in row.get("before") or []
                   if m.get("role") in ("user", "assistant") and not m.get("tool_calls")]
        out.append({"id": f"night-{row.get('id')}", "ask": ask, "history": history})
    return out[-MAX_REQUESTS:]


def job_kwargs(job) -> dict:
    """A real job as JobBook.add's arguments (for the copy of the schedule)."""
    when = job.time or job.at
    days = ",".join(job.days) if job.days else ("every day" if job.time else "")
    return {"name": job.name, "do": job.do, "say": job.say, "when": when, "days": days,
            "every_minutes": job.every_minutes}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=str(STUDIO / "data" / "home"))
    p.add_argument("--days", type=int, default=1, help="practise the requests of this many days back")
    p.add_argument("--tries", type=int, default=4)
    p.add_argument("--per-case", type=int, default=2)
    args = p.parse_args(argv)
    home = Path(args.home)

    from somni_studio.somni.runtime import ensure_sleepai
    ensure_sleepai(FRAMEWORK)
    from somni_studio.integrations.service import ConnectionStore
    from somni_studio.jobs import JobBook
    from somni_studio.tools.catalog import HOME

    today = dt.date.today().toordinal()            # a real home counts days as date ordinals (lessons too)
    cases = requests_of(home, today - args.days + 1)
    print(f"[practice] {len(cases)} requests from the last {args.days} day(s)", flush=True)
    if not cases:
        return 0
    config = ConnectionStore(STUDIO / "data" / "connections.json").get(HOME.id)
    if not config.get("url"):
        print("[practice] no Home Assistant: nothing to copy, no practice tonight", flush=True)
        return 0
    try:
        states, rooms = snapshot(config)
    except Exception as exc:
        print(f"[practice] could not read the house ({type(exc).__name__}: {exc}): no practice tonight", flush=True)
        return 0
    real_jobs = JobBook(STUDIO / "data" / "jobs.json").jobs()
    jobs = []
    for j in real_jobs:
        try:
            jobs.append(job_kwargs(j))
        except Exception as exc:            # a job the copy cannot hold is left out of it
            print(f"[practice] left out of the copy: {j.describe()} ({exc})", flush=True)
    print(f"[practice] the copy: {len(states)} devices, {len(rooms)} with rooms, {len(jobs)} scheduled", flush=True)
    TwinHouse = twin_class()

    # 3. the goals, from the teacher (the base model on its own port)
    import auto_goals
    import practice

    from somni_studio.engine import llama
    from somni_studio.engine.agent import ServerBackend
    teacher_server = llama.LlamaServer(llama.server_exe(SOMNI), STUDIO / "data" / "models" / "gguf" /
                                       "Qwen3-4B-Instruct-2507-Q8_0.gguf", [], port=TEACHER_PORT,
                                       log_path=home / "practice-teacher.log")
    teacher_server.start()
    tmp = Path(tempfile.mkdtemp(prefix="nightly-practice-"))
    try:
        teacher = ServerBackend(teacher_server.url)
        for c in cases:
            book = JobBook(tmp / f"goal-{c['id']}.json")
            for j in jobs:
                book.add(**j)
            goal, _text = auto_goals.write_goal(teacher.complete, TwinHouse(states, rooms), book.jobs(),
                                                c["history"], c["ask"])
            c["teacher_goal"] = goal
    finally:
        teacher_server.stop()
    cases = [c for c in cases if c.get("teacher_goal") is not None]
    print(f"[practice] the teacher wrote goals for {len(cases)}", flush=True)
    if not cases:
        return 0
    start = {e: {"state": s["state"]} for e, s in states.items()}
    start_jobs = [{"do": j["do"], "say": j["say"]} for j in jobs]

    def goal_of(case):
        def goal(world, end_jobs, text, calls, now):
            end = auto_goals.end_of(world, end_jobs, practice.SAVED, now)
            return auto_goals.check(case["teacher_goal"], start, start_jobs, end, text, calls, now), "teacher's goal"
        return goal
    for c in cases:
        c["goal"], c["jobs"] = goal_of(c), jobs

    # 4. the tries
    tries = [dict(c, try_no=i, temp=practice.TEMPS[i % len(practice.TEMPS)]) for c in cases
             for i in range(args.tries)]
    run_args = argparse.Namespace(label="nightly-practice", coach=True, extra_lora=[], only=[])
    t0 = time.time()
    turns, summary = practice.collect_cases(run_args, tries, lambda c: TwinHouse(states, rooms))
    print(f"[practice] {summary['passed']}/{summary['total']} tries reached the teacher's goal in "
          f"{time.time() - t0:.0f} s", flush=True)

    # 5. what the wins teach

    from somni_studio.somni.home import HomePaths, base_model
    from somni_studio.engine.llama import tokenizer
    tok = tokenizer(base_model(HomePaths(home)))
    examples, kinds = practice.practice_examples(turns, tok, args.per_case)
    out = home / "practice"
    out.mkdir(parents=True, exist_ok=True)
    name = dt.date.today().isoformat()
    (out / f"night-{name}.json").write_text(json.dumps({"day": today, "examples": examples, "kinds": kinds,
                                                        "tries": summary["total"], "passed": summary["passed"]},
                                                       indent=1), encoding="utf-8")
    (out / f"turns-{name}.json").write_text(json.dumps(turns, indent=1, default=str), encoding="utf-8")
    print(f"[practice] {len(examples)} examples for tonight's training {kinds}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
