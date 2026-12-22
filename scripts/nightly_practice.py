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
            self.real: tuple[dict, set] | None = None   # (Home Assistant config, office lights) on the real office

        def _apply(self, eid: str, action: str, data: dict) -> None:
            super()._apply(eid, action, data)
            if self.real is not None and eid in self.real[1]:  # the office lights change for real too
                real_call(self.real[0], "POST", f"/api/services/{eid.split('.', 1)[0]}/{action}",
                                  {"entity_id": eid, **dict(data or {})})
    return TwinHouse


REAL = {"call": None}     # Home Assistant's real ha_features._call, kept before the practice runner replaces it


def real_call(config: dict, method: str, path: str, body: dict | None = None):
    if REAL["call"] is None:
        from somni_studio.integrations import ha_features
        REAL["call"] = ha_features._call
    return REAL["call"](config, method, path, body)


def office_lights(rooms: dict, room: str) -> set[str]:
    """The lights in the room practice may use for real (somni.practice_real_room)."""
    return {e for e, r in rooms.items() if e.startswith("light.") and str(r).strip().lower() == room.strip().lower()}


def is_office_case(goal: dict | None, office: set[str]) -> bool:
    """A request practised on the real office: everything its goal touches is an office light (the camera may be
    used by any of them; it changes nothing)."""
    if not office or not isinstance(goal, dict):
        return False
    devices = goal.get("devices") or {}
    return isinstance(devices, dict) and all(e in office for e in devices)


def restore(config: dict, saved: dict) -> None:
    """Put the office lights back as they were before practice: on or off, brightness and colour."""
    for eid, s in saved.items():
        a = s.get("attributes") or {}
        try:
            if s.get("state") != "on":
                real_call(config, "POST", "/api/services/light/turn_off", {"entity_id": eid})
                continue
            data = {"entity_id": eid}
            if a.get("brightness") is not None:
                data["brightness"] = a["brightness"]
            if a.get("color_mode") in ("color_temp",) and a.get("color_temp_kelvin"):
                data["color_temp_kelvin"] = a["color_temp_kelvin"]
            elif a.get("rgb_color"):
                data["rgb_color"] = a["rgb_color"]
            real_call(config, "POST", "/api/services/light/turn_on", data)
        except Exception as exc:                    # one light that does not answer: the others are still put back
            print(f"[practice] could not put {eid} back: {exc}", flush=True)


def studio_look() -> tuple[bool, str]:
    """A look through the real camera, by Studio (which holds the webcam; a script never opens it)."""
    import urllib.request
    try:
        req = urllib.request.Request("http://127.0.0.1:8765/api/mind/look", b"{}", {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - local Studio
            out = json.loads(r.read())
        return bool(out.get("ok")), str(out.get("seen") or "")
    except Exception as exc:
        return False, f"the camera could not be asked ({type(exc).__name__})"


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
    # What Somni itself chose to try (somni/wishes.py) goes first; the day's requests fill the rest of the night.
    from somni_studio.somni import wishes
    own = [{"id": w["id"], "ask": w["request"], "history": [], "wish": True} for w in wishes.pending(home)
           if w["request"].lower() not in seen]
    return own + out[-max(0, MAX_REQUESTS - len(own)):]


def tell_wishes(home: Path, results: dict) -> None:
    """How Somni's own wishes went: kept on each wish and written in its journal as an experience."""
    if not results:
        return
    from somni_studio.mind.journal import Journal
    from somni_studio.somni import wishes
    wishes.record(home, results, Journal(home / "mind" / "journal.db"))


def job_kwargs(job) -> dict:
    """A real job as JobBook.add's arguments (for the copy of the schedule)."""
    when = job.time or job.at
    days = ",".join(job.days) if job.days else ("every day" if job.time else "")
    return {"name": job.name, "do": job.do, "say": job.say, "when": when, "days": days,
            "every_minutes": job.every_minutes}


def opposite_start(house, goal: dict) -> None:
    """A failed house action is practised from the state it had to change (a light that must end off starts on):
    otherwise the copy, taken hours later, may already be as asked and pass with nothing done."""
    for eid, want in (goal.get("states") or {}).items():
        s = house.states.get(eid)
        if s is not None and want in ("on", "off"):
            s["state"] = "off" if want == "on" else "on"


def write_variants(home: Path, cases: list[dict], pc: dict, states: dict, rooms: dict, jobs: list,
                   TwinHouse, seen: set[str] | None = None, easier: set[str] = frozenset(),
                   tag: str = "v") -> list[dict]:
    """Variations of the day's failures, written by the model Somni runs and kept only if their checks work
    (scripts/variants.py). Each is practised like a failure of the day."""
    import copy
    import datetime as _dt
    import sandbox
    import teach
    import variants
    from somni_studio.engine import llama
    from somni_studio.engine.agent import ServerBackend
    from somni_studio.jobs import JobBook
    from somni_studio.somni.home import HomePaths, base_model

    tmp = Path(tempfile.mkdtemp(prefix="variants-"))

    def fails(spec: dict, reply: str, calls: list) -> bool:
        """True if this reply, with these calls and the home untouched, does NOT meet the check."""
        house = TwinHouse(copy.deepcopy(states), rooms)   # a copy: the night's own house copy stays as it is
        opposite_start(house, spec)
        book = JobBook(tmp / "jobs.json")
        for j in jobs:
            book.add(**j)
        old = sandbox.SANDBOX["now"]
        sandbox.SANDBOX["now"] = sandbox.Sandbox(pc)
        try:
            return not all(ok for _k, ok in teach.goal_parts(spec, house, book.jobs(), reply, calls, _dt.datetime.now()))
        except Exception:          # noqa: BLE001 - a check that cannot even be run on doing nothing is not kept
            return False
        finally:
            sandbox.SANDBOX["now"].close()
            sandbox.SANDBOX["now"] = old

    model = llama.base_gguf(Path(base_model(HomePaths(home))), STUDIO / "data" / "models" / "gguf", SOMNI)
    server = llama.LlamaServer(llama.server_exe(SOMNI), model, [], port=TEACHER_PORT,
                               log_path=home / "practice-variants.log")
    server.start()
    try:
        seeds = [{"id": c["id"], "ask": c["ask"], "spec": c["goal"].spec} for c in cases]
        kept, left = variants.variants_of(ServerBackend(server.url).complete, seeds, pc, states,
                                          teach.GOAL_KEYS, fails, seen=seen, easier=easier, tag=tag)
    finally:
        server.stop()
    print(f"[practice] variations: {len(kept)} kept for {len(cases)} failures; left out: {left}", flush=True)
    by_id = {c["id"]: c for c in cases}
    return [{**by_id[v["variant_of"]], "id": v["id"], "ask": v["ask"], "history": [],
             "goal": teach.goal_of(v["spec"]), "variant_of": v["variant_of"]} for v in kept]


# Keep practising (2026-12-16, the user's design): a skill trains only on wins over enough DIFFERENT problems
# (sim_days.MIN_COVERAGE; 3 of 12 taught narrow habits and made multi-step worse, 7 of 12 trained). So while a day's
# failure and its variations have wins on fewer than half, the model writes more variations of that failure, a step
# easier when it solved none (a graded curriculum, STaR); new problems, never more tries of the same few (more tries
# of 3 solved problems give copies of the same 3 wins). What it still cannot do goes to the teacher or the user.
TOP_UP_ROUNDS = 3                 # my own numbers: about an hour of a night at most
TOP_UP_MINUTES = 60
MIN_FAMILY_COVERAGE = 0.5         # = sim_days.MIN_COVERAGE


def family(c: dict) -> str:
    return c.get("variant_of") or c["id"]


def short_families(cases: list[dict], turns: list[dict]) -> dict[str, int]:
    """Failures whose family (the failure and its variations) has wins on fewer than half its problems:
    {failure id: distinct problems solved}."""
    solved = {t["id"] for t in turns if t.get("kept")}
    fams: dict[str, list[str]] = {}
    for c in cases:
        fams.setdefault(family(c), []).append(c["id"])
    return {f: sum(i in solved for i in ids) for f, ids in fams.items()
            if sum(i in solved for i in ids) < MIN_FAMILY_COVERAGE * len(ids)}


def top_up(cases: list[dict], turns: list[dict], practise, write, t0: float,
           rounds: int = TOP_UP_ROUNDS, minutes: float = TOP_UP_MINUTES) -> None:
    """Write and practise more variations of the failures that are short of wins (cases and turns grow in place)."""
    for r in range(1, rounds + 1):
        if time.time() - t0 > minutes * 60:
            print("[practice] keep practising: out of time", flush=True)
            return
        short = short_families(cases, turns)
        if not short:
            return
        seeds = [c for c in cases if c["id"] in short]
        easier = {f for f, won in short.items() if won == 0}
        new = write(seeds, {c["ask"].strip().lower() for c in cases}, easier, f"t{r}v")
        print(f"[practice] keep practising, round {r}: {len(short)} failures short of wins "
              f"({len(easier)} made easier), {len(new)} new variations", flush=True)
        if not new:
            return
        cases += new
        practise(new)


def failure_night(args, home: Path, found: list[dict], states: dict, rooms: dict, jobs: list, TwinHouse) -> int:
    """The skills loop's night (docs/skills-loop.md): the day's failures, each with the check its log gives
    (scripts/day_cases.py), tried in the copy of the house and of Somni's own folder and memories until one way works:
    sampled tries, then one with its own note on what went wrong (own_practice.feedback_note, left out of what is
    trained). Every try, won or lost, goes into reward-weighted examples (scripts/reward_dataset.py) for the Vulkan
    trainer; failures no check can be made for are listed for the teacher or the user."""
    import chat_replay
    import day_cases
    import own_practice
    import practice
    import reward_dataset
    import sandbox
    import teach
    from somni_studio.tools.diagnose import SimMachine

    for_teacher = [c for c in found if c["check"] == "teacher"]
    found = [c for c in found if c["check"] != "teacher"][-MAX_REQUESTS:]
    print(f"[practice] {len(found)} failures to practise, {len(for_teacher)} for the teacher", flush=True)
    if not found:
        return 0
    pc = day_cases.pc_copy(home)
    cases = [{"id": c["id"], "ask": c["asks"][0], "history": c["history"], "goal": teach.goal_of(c["goal"]),
              "jobs": jobs, "pc": pc, "check": c["check"]} for c in found]
    sandbox.install()
    own_practice.install_notes()
    from somni_studio.settings import load_settings, settings_path
    if load_settings(settings_path()).somni.practice_variants:
        cases += write_variants(home, cases, pc, states, rooms, jobs, TwinHouse)

    def make_house(c):
        own_practice.CURRENT["id"] = c["id"]
        if sandbox.SANDBOX["now"] is not None:
            sandbox.SANDBOX["now"].close()
        sandbox.SANDBOX["now"] = sandbox.Sandbox(c["pc"])
        chat_replay.MACHINE["now"] = SimMachine({})    # never the real PC
        chat_replay.LOOK["now"] = None                 # never the real camera
        house = TwinHouse(states, rooms)
        opposite_start(house, c["goal"].spec)
        return house

    run_args = argparse.Namespace(label="nightly-failures", coach=False, extra_lora=[], only=[])
    temps = [0.0] + [0.7] * max(0, args.tries - 1)
    turns: list[dict] = []
    t0 = time.time()

    def practise(cases: list[dict]) -> None:
        for n, temp in enumerate(temps + ["feedback"]):
            solved = {t["id"] for t in turns if t.get("kept")}
            todo = [c for c in cases if c["id"] not in solved]
            own_practice.NOTES.clear()
            if temp == "feedback":
                for c in todo:
                    parts = next((t["failed_parts"] for t in turns if t["id"] == c["id"] and t.get("failed_parts")), None)
                    if parts:
                        own_practice.NOTES[c["id"]] = own_practice.feedback_note(parts)
                todo = [c for c in todo if c["id"] in own_practice.NOTES]
            if not todo:
                continue
            got, _summary = practice.collect_cases(run_args, [dict(c, try_no=n, temp=0.7 if temp == "feedback"
                                                                   else temp) for c in todo], make_house)
            for t in got:
                if temp == "feedback":
                    t["note"] = "feedback"
                t["kept"], why = own_practice.keep(t)
                if t["passed"] and not t["kept"]:
                    t["dropped"] = why
            turns.extend(got)
            print(f"[practice] round {n + 1} ({temp}): {sum(t['kept'] for t in got)}/{len(got)} solved", flush=True)
    practise(cases)
    if load_settings(settings_path()).somni.practice_variants:
        top_up(cases, turns, practise, lambda seeds, seen, easier, tag: write_variants(
            home, seeds, pc, states, rooms, jobs, TwinHouse, seen=seen, easier=easier, tag=tag), t0)
    own_practice.NOTES.clear()
    if sandbox.SANDBOX["now"] is not None:
        sandbox.SANDBOX["now"].close()
        sandbox.SANDBOX["now"] = None
    solved = {t["id"] for t in turns if t.get("kept")}
    print(f"[practice] solved {len(solved)}/{len(cases)} of the day's failures in {time.time() - t0:.0f} s",
          flush=True)

    from somni_studio.engine.llama import tokenizer
    from somni_studio.somni.home import HomePaths, base_model
    tok = tokenizer(base_model(HomePaths(home)))
    practice.TRAIN_FORMAT["now"] = "auto"
    by: dict[str, list] = {}
    for t in turns:
        by.setdefault(t["id"], []).append(t)
    rows, why = reward_dataset.build(
        by, lambda t: [(q, a + tok.eos_token) for q, a, _kind in practice.lesson_steps(t, tok)])
    out = home / "practice"
    out.mkdir(parents=True, exist_ok=True)
    name = dt.date.today().isoformat()
    (out / f"skills-{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    (out / f"skills-turns-{name}.json").write_text(json.dumps(turns, indent=1, default=str), encoding="utf-8")
    (out / f"skills-unsolved-{name}.json").write_text(json.dumps(
        {"unsolved": [{"id": c["id"], "ask": c["ask"]} for c in cases if c["id"] not in solved],
         "for_teacher": [{"id": c["id"], "ask": c["asks"][0], "why": c["why"]} for c in for_teacher]},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[practice] {len(rows)} weighted examples for the night ({dict(why)})", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", default=str(STUDIO / "data" / "home"))
    p.add_argument("--days", type=int, default=1, help="practise the requests of this many days back")
    p.add_argument("--tries", type=int, default=4)
    p.add_argument("--per-case", type=int, default=2)
    p.add_argument("--wishes-only", action="store_true", help="only what Somni chose to try (somni/wishes.py)")
    p.add_argument("--failures", action="store_true",
                   help="the skills loop (docs/skills-loop.md): only the day's failures, checked from the log "
                        "(scripts/day_cases.py), tried until one way works, written as reward-weighted examples")
    args = p.parse_args(argv)
    home = Path(args.home)

    from somni_studio.somni.runtime import ensure_sleepai
    ensure_sleepai(FRAMEWORK)
    from somni_studio.integrations import ha_features as _ha
    REAL["call"] = _ha._call                         # before the practice runner replaces it with the copy
    from somni_studio.integrations.service import ConnectionStore
    from somni_studio.jobs import JobBook
    from somni_studio.tools.catalog import HOME

    today = dt.date.today().toordinal()            # a real home counts days as date ordinals (lessons too)
    cases = requests_of(home, today - args.days + 1) if not args.failures else []
    if args.failures:
        import day_cases
        cases = day_cases.failures(home, since_day=today - args.days + 1)
    if args.wishes_only:
        cases = [c for c in cases if c.get("wish")]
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
    if args.failures:
        return failure_night(args, home, cases, states, rooms, jobs, TwinHouse)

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
    no_goal = [c for c in cases if c.get("wish") and c.get("teacher_goal") is None]
    if no_goal:
        tell_wishes(home, {c["id"]: {"passed": None, "note": "no goal could be written for it in this house, so it "
                                     "was not tried (maybe the house has nothing it needs)"} for c in no_goal})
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
    from somni_studio.settings import load_settings, settings_path
    somni = load_settings(settings_path()).somni
    office = office_lights(rooms, somni.practice_real_room) if somni.practice_real_office else set()
    saved = {e: json.loads(json.dumps(states[e])) for e in office}
    real_cases = {c["id"] for c in cases if is_office_case(c.get("teacher_goal"), office)}
    if somni.practice_real_office:
        print(f"[practice] the real office ({somni.practice_real_room}): {len(office)} light(s), "
              f"{len(real_cases)} request(s) practised there; the rest in the copy", flush=True)
    import chat_replay

    def make_house(c):
        house = TwinHouse(states, rooms)
        if c["id"] in real_cases:
            restore(config, saved)                   # every try starts from the office as it was
            house.real = (config, office)
            chat_replay.LOOK["now"] = studio_look
        else:
            chat_replay.LOOK["now"] = None
        return house
    t0 = time.time()
    try:
        turns, summary = practice.collect_cases(run_args, tries, make_house)
    finally:
        chat_replay.LOOK["now"] = None
        if real_cases:
            restore(config, saved)                   # the office as it was before practice
    print(f"[practice] {summary['passed']}/{summary['total']} tries reached the teacher's goal in "
          f"{time.time() - t0:.0f} s", flush=True)
    results = {}
    for c in (c for c in cases if c.get("wish")):
        mine = [tr for tr in turns if tr.get("id") == c["id"]]
        results[c["id"]] = {"passed": sum(bool(tr.get("passed")) for tr in mine), "tries": len(mine),
                            "said": str(mine[0].get("reply") or "") if mine else ""}
    tell_wishes(home, results)
    if args.wishes_only:
        # Practice nights are off: what was tried is kept to look at, never trained (the sleep trains night-*.json).
        out = home / "practice"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"wishes-{dt.date.today().isoformat()}.json").write_text(json.dumps(turns, indent=1, default=str),
                                                                       encoding="utf-8")
        return 0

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
