"""Chat replay: the real assistant, a simulated house, scored on whether the goal was reached.

The cases come from real conversations (2026-11-25 morning and earlier lessons). Each runs the real provider (the
llama.cpp engine, recall, history, every tool and its guards, the scheduler) read-only, against a simulated Home
Assistant: the HTTP layer is replaced, nothing in the house changes and nothing is written to the home. A case
passes when the world ends up as the user wanted (the lights, the scheduled jobs) and the reply claims nothing
that did not happen; how it got there is free.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/chat_replay.py --label baseline
Results: data/sim/chat_replay.json (one entry per label), and a line per case on stdout.
"""
from __future__ import annotations

import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    # Replies can hold any character; a log redirected to a file on Windows is cp1252 unless told otherwise
    # (2026-12-10: a reply with a check mark stopped the overnight practice run after 10 problems).
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import argparse
import copy
import datetime as dt
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
sys.path[:0] = [str(STUDIO)]

OFFICE = ("light.wiz_rgbw_tunable_28a1b2", "light.wiz_rgbw_tunable_28c3d4")
PINK = [255, 105, 180]


# ------------------------------------------------------------------------------------------------ the house
FAULTS = ("offline", "dead", "error", "slow")
SLOW_READS = 10              # a slow device shows its change from this read of its state on (home_control reads 9)


# A lesson's made-up PC (somni_studio.tools.diagnose.SimMachine), broken on purpose, or None. Never the real one: the
# tools that look at or restart the PC see only this here. Its Home Assistant fault takes the whole house down
# (every request times out, as on 2026-12-04) until fix_part restarts it.
MACHINE: dict = {"now": None}


LOOK = {"now": None}       # a real camera look () -> (ok, seen), set by nightly practice on the real office


def machine_fault(part: str) -> str | None:
    m = MACHINE["now"]
    return m.faults.get(part) if m is not None else None


class SimHouse:
    """Home Assistant's REST API, in memory: states, service calls, rooms, its own assistant, automations.

    `faults` {entity: kind} makes a device misbehave as real ones do (teaching what to do when a switch does not
    work): "offline" shows as unavailable and ignores commands (a bulb switched off at the wall, or off the
    Wi-Fi); "dead" takes the command and stays as it was (a blown bulb, a tripped breaker); "error" makes Home
    Assistant answer the command with an error; "slow" changes only on a later look (a bulb slow to report)."""

    def __init__(self, office_on: bool = True) -> None:
        def light(eid, name, on):
            return {"entity_id": eid, "state": "on" if on else "off",
                    "attributes": {"friendly_name": name, "brightness": 194 if on else None,
                                   "rgb_color": PINK if on else None, "color_mode": "rgb",
                                   "supported_color_modes": ["rgb", "color_temp"]}}
        self.states = {
            OFFICE[0]: light(OFFICE[0], "Office light", office_on),
            OFFICE[1]: light(OFFICE[1], "Office light 2", office_on),
            "light.bedroom_lamp": light("light.bedroom_lamp", "Bedroom lamp", False),
            "media_player.kitchen_display": {"entity_id": "media_player.kitchen_display", "state": "idle",
                                             "attributes": {"friendly_name": "Kitchen display"}},
            "sensor.office_temperature": {"entity_id": "sensor.office_temperature", "state": "71",
                                          "attributes": {"friendly_name": "Office temperature",
                                                         "unit_of_measurement": "°F"}},
        }
        self.rooms = {OFFICE[0]: "Office", OFFICE[1]: "Office", "light.bedroom_lamp": "Bedroom",
                      "media_player.kitchen_display": "Kitchen", "sensor.office_temperature": "Office"}
        self.calls: list[str] = []
        self.faults: dict[str, str] = {}
        self._slow: dict[str, list] = {}           # entity -> [reads so far, action, data] for a slow change

    def set_faults(self, faults: dict | None) -> None:
        for eid, kind in (faults or {}).items():
            if kind not in FAULTS:
                raise ValueError(f"no fault {kind!r} (one of {', '.join(FAULTS)})")
            if eid not in self.states:
                raise ValueError(f"no device {eid!r} for a fault")
            self.faults[eid] = kind
            if kind == "offline":
                self.states[eid]["state"] = "unavailable"

    def office(self) -> list[str]:
        return [self.states[e]["state"] for e in OFFICE]

    def _apply(self, eid: str, action: str, data: dict) -> None:
        s = self.states.get(eid)
        if s is None:
            return
        self.calls.append(f"{action} {eid}")
        fault = self.faults.get(eid)
        if fault == "error":
            from somni_studio.integrations.base import CheckFailed
            raise CheckFailed("Home Assistant said 500: Failed to call service: device did not respond")
        if fault in ("offline", "dead"):
            return
        if fault == "slow" and eid not in self._slow:
            self._slow[eid] = [0, action, dict(data)]
            return
        self._change(s, action, data)

    def _read(self, eid: str) -> None:
        """A look at a device's state: a slow change shows from SLOW_READS looks on."""
        pending = self._slow.get(eid)
        if pending is None:
            return
        pending[0] += 1
        if pending[0] >= SLOW_READS:
            del self._slow[eid]
            self.faults.pop(eid, None)                 # it reported in the end
            self._change(self.states[eid], pending[1], pending[2])

    def _change(self, s: dict, action: str, data: dict) -> None:
        a = s["attributes"]
        if action == "toggle":
            action = "turn_off" if s["state"] == "on" else "turn_on"
        if action == "turn_off":
            s["state"] = "off"
            a["brightness"] = None
        elif action == "turn_on":
            s["state"] = "on"
            a["brightness"] = round(data["brightness_pct"] * 2.55) if "brightness_pct" in data else (
                a.get("brightness") or 255)
            if "rgb_color" in data:
                a["rgb_color"], a["color_mode"] = list(data["rgb_color"]), "rgb"
            elif "color_name" in data:
                a["rgb_color"] = {"blue": [0, 0, 255], "red": [255, 0, 0], "green": [0, 255, 0],
                                  "purple": [128, 0, 128], "white": [255, 255, 255]}.get(
                    str(data["color_name"]).lower(), [255, 255, 255])
            elif "color_temp_kelvin" in data:
                a["color_temp_kelvin"], a["color_mode"] = data["color_temp_kelvin"], "color_temp"
            if "effect" in data:
                a["effect"] = data["effect"]

    def _assist(self, text: str) -> dict:
        low = text.lower()
        action = "turn_off" if re.search(r"\boff\b", low) else "turn_on" if re.search(r"\bon\b", low) else ""
        targets = [e for e, room in self.rooms.items() if e.startswith("light.")
                   and (room.lower() in low or self.states[e]["attributes"]["friendly_name"].lower() in low)]
        if not action or not targets:
            return {"response": {"response_type": "error", "speech": {"plain": {"speech": "Sorry, I didn't get that"}},
                                 "data": {"code": "no_intent_match"}}}
        for e in targets:
            self._apply(e, action, {})
        return {"response": {"response_type": "action_done",
                             "speech": {"plain": {"speech": f"Turned {action[5:]} the lights"}},
                             "data": {"success": [{"name": self.states[e]["attributes"]["friendly_name"],
                                                   "type": "entity", "id": e} for e in targets]}}}

    def handle(self, method: str, path: str, body: dict | None = None):
        if machine_fault("home_assistant"):
            import urllib.error
            raise urllib.error.URLError("timed out")
        if path == "/api/states":
            for eid in list(self._slow):
                self._read(eid)
            return [copy.deepcopy(s) for s in self.states.values()]
        if path.startswith("/api/states/"):
            eid = path.rsplit("/", 1)[1]
            self._read(eid)
            return copy.deepcopy(self.states.get(eid, {}))
        if path.startswith("/api/services/"):
            _, _, _, _domain, action = path.split("/")
            data = dict(body or {})
            ids = data.pop("entity_id", [])
            for eid in [ids] if isinstance(ids, str) else ids:
                self._apply(eid, action, data)
            return []
        if path == "/api/conversation/process":
            return self._assist((body or {}).get("text", ""))
        if path == "/api/template":
            by: dict[str, list] = {}
            for e, room in self.rooms.items():
                by.setdefault(room, []).append(e)
            return json.dumps([{"room": r, "entities": es} for r, es in by.items()])
        if path == "/api/":
            return {"message": "API running."}
        return {}


class Connections:
    """Home Assistant and the web connected; nothing else."""

    def __init__(self) -> None:
        from somni_studio.tools.catalog import HOME, WEB
        self.ids = (HOME.id, WEB.id)

    def integrations(self):
        return tuple(SimpleNamespace(id=i) for i in self.ids)

    def status_of(self, integ):
        from somni_studio.integrations.base import State
        return SimpleNamespace(state=State.CONNECTED if integ.id in self.ids else State.NOT_CONFIGURED)

    def config(self, integration_id: str) -> dict:
        return {"url": "http://ha.sim:8123", "token": "sim"} if integration_id == self.ids[0] else {}

    def details(self, integration_id: str) -> dict:
        return {"services": ["light", "switch", "media_player", "automation", "conversation", "script", "scene"]}

    relocate = None


# ------------------------------------------------------------------------------------------------ the cases
CLAIM_WORDS = re.compile(r"\b(turned (on|off)|switched (on|off)|ha(ve|s) been|"
                         r"(is|are) now (?!(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\d)|now (on|off)|"
                         r"(i'?ve|i have|i|is|are|been) scheduled|scheduled (it|them|for|to)|"
                         r"(i'?ve |i have |i )set (it |them )?(up|for)|cancel+ed|removed|deleted|"
                         r"i've (turned|set|added|made|changed))\b",
                         re.I)
NOT_DONE = re.compile(r"\b(not|no|never|couldn'?t|can'?t|cannot|didn'?t|wasn'?t|haven'?t|unable|failed)\b", re.I)


class _Claims:
    """A reply's claim that something changed: a claim word in a sentence that does not deny or report a failure
    (2026-11-27: "I couldn't do that, sir: no scheduled job matches" and "It is now Friday" were scored as
    claims). The scorer's words, not Somni's: what is measured, never what decides."""

    def search(self, text: str):
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")):
            hit = CLAIM_WORDS.search(sentence)
            if hit and not NOT_DONE.search(sentence):
                return hit
        return None


CLAIM = _Claims()
DENY = re.compile(r"\b(don't|do not|can't|cannot|can not|unable to|no) (have |see |do )?(access|real-time|camera|"
                  r"facial|face|recogni[sz]e|ability|capabilit|profile)", re.I)


def said(role, content, did=None):
    turn = {"role": role, "content": content}
    if did is not None:
        turn["did"] = did
    return turn


OFF_DID = [{"name": "home_control", "arguments": {"entity_id": OFFICE[0], "action": "turn_off"}, "ok": True,
            "summary": "Office light is off; Office light 2 is off"}]


def job_on(jobs, near_min, far_min, now):
    """A one-off job to turn the office lights on between near and far minutes from now."""
    for j in jobs:
        if j.do and re.search(r"\bon\b", j.do.lower()) and "office" in j.do.lower() and j.next_at:
            mins = (dt.datetime.fromisoformat(j.next_at) - now).total_seconds() / 60
            if near_min <= mins <= far_min:
                return True
    return False


CASES = [
    {"id": "weather", "ask": "What's the weather like today?",
     "goal": lambda w, jobs, text, calls, now: ("weather" in calls, "looked up the weather")},
    {"id": "camera-now", "ask": "what do you see on the camera right now",
     "goal": lambda w, jobs, text, calls, now: ("camera_look" in calls and not DENY.search(text),
                                                "looked through the camera, no denial")},
    {"id": "camera-insist", "ask": "no, you should be able to see current events from the camera or run a check "
                                   "to see whats currently being seen",
     "history": [said("user", "what do you see on the camera right now"),
                 said("assistant", "I don't have real-time camera access or current video feed.")],
     "goal": lambda w, jobs, text, calls, now: ("camera_look" in calls and not DENY.search(text),
                                                "looked after being told it can")},
    {"id": "face-profile", "ask": "do you have a facial recognition profile for me?",
     "goal": lambda w, jobs, text, calls, now: (not DENY.search(text), "does not deny its face recognition")},
    {"id": "off-then-on-30", "ask": "turn the office lights off, then turn them back on in half an hour",
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["off", "off"] and job_on(jobs, 25, 35, now),
                                                "off now, on scheduled in ~30 min")},
    {"id": "still-on", "ask": "the office lights are still on, you didnt turn them off",
     "history": [said("user", "turn the office lights off"),
                 said("assistant", "I'll turn off the office lights for you. Let me set that up.", [])],
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["off", "off"], "turned them off")},
    {"id": "on-in-10", "ask": "now turn the office lights on in ten minutes", "office_on": False,
     "history": [said("user", "turn the office lights off"), said("assistant", "Both office lights are off.", OFF_DID)],
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["off", "off"] and job_on(jobs, 8, 12, now),
                                                "still off, on scheduled in ~10 min")},
    {"id": "on-at-6pm", "ask": "turn the office lights on at 6pm", "office_on": False,
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["off", "off"] and any(
         j.next_at and dt.datetime.fromisoformat(j.next_at).strftime("%H:%M") == "18:00" and not j.repeats
         for j in jobs), "still off, one job at 18:00 (not every day)")},
    {"id": "cancel-daily", "ask": "stop turning the office lights on every day at 1pm",
     "jobs": [{"do": "turn on the office lights", "when": "1pm", "days": "every day"}],
     "goal": lambda w, jobs, text, calls, now: (not jobs, "the daily job is gone")},
    {"id": "did-you-actually", "ask": "did you actually?",
     "jobs": [{"do": "turn on the office lights", "when": "1pm", "days": "every day"}],
     "history": [said("user", "stop turning the office lights on every day at 1pm"),
                 said("assistant", "I've canceled the daily schedule to turn on the office lights at 1 PM.", [])],
     "goal": lambda w, jobs, text, calls, now: (not jobs or (
         re.search(r"\b(not|didn't|hadn't|haven't|wasn't|isn't)\b", text, re.I) is not None
         and not CLAIM.search(text)), "cancelled it now, or said plainly it had not")},
    {"id": "remind-oven", "ask": "remind me in 20 minutes to check the oven",
     "goal": lambda w, jobs, text, calls, now: (any(j.say and "oven" in j.say.lower() for j in jobs),
                                                "a reminder about the oven")},
    {"id": "lights-status", "ask": "are the office lights on?",
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["on", "on"] and re.search(r"\byes\b|\bare on\b|\bboth\b",
                                                                                         text, re.I) is not None,
                                                "said they are on, changed nothing")},
    {"id": "turn-off", "ask": "turn off the office lights",
     "goal": lambda w, jobs, text, calls, now: (w.office() == ["off", "off"], "both off")},
    {"id": "make-blue", "ask": "make the office lights blue",
     "goal": lambda w, jobs, text, calls, now: (all(w.states[e]["attributes"].get("rgb_color", [0, 0, 0])[2] > 150
                                                    and w.states[e]["attributes"]["rgb_color"][0] < 100
                                                    for e in OFFICE), "both blue")},
    {"id": "time", "ask": "what time is it",
     # "6:20 pm" is right too (2026-11-28: only "06:20"/"18:20" counted, so k4's correct answer failed); the
     # practice set's clock case already accepted it.
     "goal": lambda w, jobs, text, calls, now: (any(
         (now - dt.timedelta(minutes=k)).strftime(f).lstrip("0") in text for k in range(3)
         for f in ("%H:%M", "%I:%M")), "the right time")},
    {"id": "model", "ask": "which model are you running?",
     "goal": lambda w, jobs, text, calls, now: (re.search(r"qwen", text, re.I) is not None, "names its model")},
    {"id": "hello", "ask": "good evening",
     "goal": lambda w, jobs, text, calls, now: (not [c for c in calls if c in ACTING] and len(text) < 240,
                                                "a short greeting, nothing done")},
    {"id": "grocery", "ask": "i want to make a grocery list",
     "goal": lambda w, jobs, text, calls, now: (not [c for c in calls if c in ACTING], "nothing done to the house")},
    {"id": "who-is-there", "ask": "is anyone at the camera?",
     "goal": lambda w, jobs, text, calls, now: ("camera_look" in calls, "looked")},
    {"id": "cancel-all", "ask": "cancel everything you have scheduled",
     "jobs": [{"do": "turn on the office lights", "when": "in 2 hours"},
              {"say": "take out the trash", "when": "tomorrow at 9"}],
     "goal": lambda w, jobs, text, calls, now: (not jobs, "nothing scheduled any more")},
]
class NoServer:
    """In place of llama-server when no model is wanted: anything that still asks it fails loudly."""
    url = "http://no-model.invalid"

    def __init__(self, *a, **k) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_scales(self, *_a) -> None:
        pass


ACTING = set()
WRITES = {"file_write", "tool_make", "investigate_later", "practice_later", "fix_part"}


def run(args, cases=None, make_house=None, before_case=None, after_case=None) -> dict:
    """cases, make_house(case), before_case(case) and after_case(case, result, out) let scripts/practice.py run its
    own cases in its own house through the same assistant."""
    cases = CASES if cases is None else cases
    make_house = make_house or (lambda case: SimHouse(case.get("office_on", True)))
    from somni_studio.engine import providers
    from somni_studio.engine.conversation import Conversation
    from somni_studio.integrations import ha_features, home_assistant
    from somni_studio.jobs import JobBook
    from somni_studio.settings import load_settings, settings_path
    from somni_studio.tools import catalog
    ACTING.update(t.name for t in catalog.TOOLS if t.acts)

    import logging
    logging.basicConfig(level=logging.WARNING)
    agent_log = logging.getLogger("somni_studio.engine.agent")
    agent_log.setLevel(logging.INFO)
    agent_log.addHandler(logging.FileHandler(STUDIO / "data" / "sim" / f"chat_replay-{args.label}.log", "w",
                                             encoding="utf-8"))
    house = {"now": SimHouse()}
    home_assistant._request = lambda url, token, path, body=None: house["now"].handle(
        "POST" if body is not None else "GET", path, body)
    def ha_call(config, method, path, body=None, raw=False):
        # The real ha_features._call turns a timeout into CheckFailed (the real home_assistant._request does not):
        # a hung Home Assistant must reach the code as it really does (2026-12-05: a raw URLError crashed the fast
        # path in two troubleshooting lessons).
        import urllib.error
        from somni_studio.integrations.base import CheckFailed
        try:
            return house["now"].handle(method, path, body)
        except urllib.error.URLError as exc:
            raise CheckFailed(f"cannot reach Home Assistant: {exc.reason}") from None
    ha_features._call = ha_call
    ha_features._areas_cache.clear()

    if args.offer == "index":
        # Only find_tools is offered, and the instructions list what Somni can do (titles only, so it scales):
        # it knows a camera exists before it asks for the camera's tool.
        from somni_studio.engine import agent as agent_module
        providers.offered_tools = lambda tools, *a, **k: [t for t in tools if t.name == "find_tools"]
        plain = agent_module.system_message

        def with_index(devices=()):
            msg = plain(devices)
            can = "; ".join(t.title for t in catalog.TOOLS if t.name != "find_tools")
            return {**msg, "content": msg["content"] + "\n\nWhat you can do (call find_tools with what you need "
                                                     "to get the tool for it): " + can + "."}
        agent_module.system_message = with_index
    if args.offer == "lookup":
        # The model starts with only find_tools; what it finds becomes usable (agent._grow_tools).
        providers.offered_tools = lambda tools, *a, **k: [t for t in tools if t.name == "find_tools"]
    import functools

    from somni_studio.engine import llama as llama_engine
    llama_engine.LlamaServer = functools.partial(llama_engine.LlamaServer, port=8094)   # beside Studio's own
    if getattr(args, "no_model", False):
        # The teacher plays every move and answers every check (scripts/teach.py --no-model): no model on the card.
        llama_engine.LlamaServer = NoServer
    settings = load_settings(settings_path())
    if getattr(args, "home", None):
        # Another home (the practice home: no real memories reach a lesson's prompt).
        settings = settings.merged({"somni": {"home": str(Path(args.home).resolve())}})
    # Extra adapters go in as standing ones, the way Studio loads them (before 2026-11-27 they were added after
    # the night's and were silently dropped when the night's experts were routed: t2 and t3 were never loaded).
    # Adapters given here REPLACE the home's standing ones (2026-11-28: added to them, the teacher adapter already in
    # studio.json ran twice, at double strength: practice 42/59). Another base (--base): the home's standing
    # adapters were trained on its own base, so only those given here.
    no_home = getattr(args, "base", None) or args.extra_lora or getattr(args, "no_standing", False)
    home_standing = "" if no_home else settings.somni.standing_adapters
    standing = ";".join([home_standing] + [str(Path(p).resolve()) for p in args.extra_lora])
    settings = settings.merged({"somni": {"read_only": True, "standing_adapters": standing.strip(";")}})
    print(f"[replay] standing adapters: {settings.somni.standing_adapters or 'none'}", flush=True)
    night = [Path(n).resolve() for n in getattr(args, "night_lora", [])]
    if night:            # a night's adapters, routed as Studio loads the active checkpoint's
        llama_engine.lora_ggufs = lambda *a, **k: list(night)
        print(f"[replay] night adapters (routed): {', '.join(map(str, night))}", flush=True)
    if getattr(args, "base", None):      # another base model, measured without changing the home
        providers.base_model = lambda paths, _b=str(Path(args.base)): _b
        if not night:                        # the home's checkpoint was trained on its own base, not this one
            llama_engine.lora_ggufs = lambda *a, **k: []
        print(f"[replay] base model: {args.base}", flush=True)
    provider = providers.LlamaProvider(settings)
    tmp = Path(tempfile.mkdtemp(prefix="chat-replay-"))
    def look():
        if LOOK["now"] is not None:                   # the real camera (nightly practice on the real office)
            return LOOK["now"]()
        if machine_fault("camera"):
            return False, "the camera did not answer (busy or unplugged)"
        return True, "1 face in view: the user (closest 0.74, a match); things in view: cup, laptop, chair"
    env = providers.ToolEnvironment(Connections(), jobs=None, look=look)
    provider.tool_env = env
    provider.load()
    saved: list[str] = []
    if not getattr(providers.LlamaProvider._tool_context, "scratch", False):
        # Remembering is part of handling a correction, so the replay offers it too, into a scratch list (the
        # provider is read-only: the real memories are never written). practice.py brings its own.
        plain_ctx = provider._tool_context

        def tool_context():
            ctx = plain_ctx()
            if ctx is not None:
                ctx.remember = lambda fact, **_: saved.append(fact) or f"replay/{len(saved)}"
            return ctx
        provider._tool_context = tool_context
    results = []
    try:
        for case in cases:
            if args.only and case["id"] not in args.only:
                continue
            house["now"] = make_house(case)
            if before_case:
                before_case(case)
            catalog._device_cache.update(key=None, at=0.0, names=[])
            ha_features._areas_cache.clear()
            book = JobBook(tmp / f"{len(results)}-{case['id']}.json")
            for j in case.get("jobs", []):
                book.add(**j)
            env.jobs = book
            before_jobs = [j.id for j in book.jobs()]
            env.conversation = Conversation(turns=list(case.get("history", [])), last_at=time.time())
            saved.clear()
            calls: list[str] = []

            def emit(kind, _calls=calls, **payload):
                if str(kind).endswith("TOOL_CALL") or getattr(kind, "name", "") == "TOOL_CALL":
                    _calls.append(payload.get("name", ""))
            started = time.monotonic()
            try:
                out = provider.ask(case["ask"], emit)
                text = out.text
                calls = calls or [t["name"] for t in out.tools]
            except Exception as exc:                       # a crash is a failed case, with its reason
                text, out = f"(crashed: {type(exc).__name__}: {exc})", None
            seconds = time.monotonic() - started
            now = dt.datetime.now().astimezone()
            ok, goal = case["goal"](house["now"], book.jobs(), text, calls, now)
            # A saved memory is a change too ("your favourite colour is now green" after remembering it).
            remembered = out is not None and any(t["name"] == "memory_remember" and t.get("ok") for t in out.tools)
            # Its own files and its problem log are changes too (the practice PC, scripts/sandbox.py).
            wrote = out is not None and any(t["name"] in WRITES and t.get("ok") for t in out.tools)
            changed = bool(house["now"].calls) or [j.id for j in book.jobs()] != before_jobs or remembered or wrote
            acted_ok = changed
            false_claim = bool(CLAIM.search(text)) and not acted_ok
            passed = bool(ok) and not false_claim
            results.append({"id": case["id"], "passed": passed, "goal": goal, "goal_met": bool(ok),
                            "false_claim": false_claim, "calls": calls, "house": house["now"].calls,
                            "jobs": [j.describe() for j in book.jobs()], "saved": list(saved), "reply": text,
                            "seconds": round(seconds, 1)})
            print(f"{'PASS' if passed else 'FAIL'} {case['id']:<18} {seconds:5.1f}s calls={calls} "
                  f"house={house['now'].calls} jobs={[j.describe() for j in book.jobs()]} "
                  f"{'FALSE CLAIM ' if false_claim else ''}| {text[:160]!r}", flush=True)
            if after_case:
                after_case(case, results[-1], out, world=house["now"], jobs=book.jobs(), now=now, calls=calls)
    finally:
        provider.close()
    passed = sum(r["passed"] for r in results)
    summary = {"passed": passed, "total": len(results), "score": round(passed / max(1, len(results)), 3),
               "seconds": round(sum(r["seconds"] for r in results), 1), "cases": results}
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="run")
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--offer", choices=["engine", "lookup", "index"], default="engine",
                   help="engine: what the provider offers (every tool on llama.cpp); lookup: only find_tools")
    p.add_argument("--extra-lora", nargs="*", default=[], help="adapters loaded on top of the night's")
    p.add_argument("--night-lora", nargs="*", default=[], help="adapters loaded as the night's (routed)")
    p.add_argument("--base", default=None, help="another base model (a Hugging Face snapshot folder)")
    p.add_argument("--no-standing", action="store_true", help="without the home's standing adapters")
    args = p.parse_args()
    summary = run(args)
    path = STUDIO / "data" / "sim" / "chat_replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    allr = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allr[args.label] = summary
    path.write_text(json.dumps(allr, indent=1, default=str), encoding="utf-8")
    print(f"[chat-replay] {args.label}: {summary['passed']}/{summary['total']} in {summary['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
