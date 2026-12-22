"""Practice: Somni works through requests in a made-up house, and learns from the turns it verifiably got right.

The user (2026-11-26): "you can also create your own conversations and memories to use as training data", after
the lookup habit trained on one week of real turns made things worse (11/20 against 13-14): too few turns, almost
all lights, and only the first move taught. This is the whole loop instead, the way a person practises:

1. Practice requests (written here, about a different house: other rooms, other devices, other ids) cover what a
   home assistant is asked: devices, their state, doing things later, reminders, cancelling, the camera, the
   weather, the time, follow-ups where its last reply claimed something it never did, and plain talk.
2. The real assistant (the same provider, prompt, tools, lookup and goal check as awake; read-only) tries each a
   few times, sampled, against a simulated Home Assistant and a scratch schedule.
3. A try counts only if the house and the schedule ended up as asked and the reply claimed nothing that did not
   happen: the outcome is checked, never the wording.
4. Every step of a counted try becomes a lesson, with the corrections the goal check made taken out (what doing it
   right looks like: AgentResult.messages): the lookup, each tool call with the tools it had found by then, and the
   reply. No test case, house or device of the real home is in any of it.
5. One plain adapter, trained with the home's rehearsal set mixed in; then measured on the real conversations
   (scripts/chat_replay.py --extra-lora), which it never practised.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/practice.py collect --tries 4
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/practice.py train
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/chat_replay.py --label practice \
        --extra-lora data/sim/practice/r1/peft/lora-0.gguf
"""
from __future__ import annotations

import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    # Replies can hold any character; a log redirected to a file on Windows is cp1252 unless told otherwise
    # (2026-12-10: a reply with a check mark stopped the overnight practice run after 10 problems).
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

import chat_replay  # noqa: E402
from chat_replay import CLAIM, DENY, said  # noqa: E402

from somni_studio.engine import model_profile, working_memory  # noqa: E402

OUT = STUDIO / "data" / "sim" / "practice"
TEMPS = (0.0, 0.7, 0.9, 1.1)              # the first try greedy (as awake), the rest sampled to explore
# Every assistant step's server answer: how many, and how many were cut off by max_tokens (finish_reason "length").
STEP_STATS = {"steps": 0, "cut": 0, "max_prompt": 0}
TURN_STATS: dict = {}                     # the same, from the start of the try under way (a turn's "cost")
# This request's replies with the thought that led to each (text, thought); the turn's reply keeps its own.
REPLY_THOUGHTS: list[tuple[str, str]] = []

# The coach (--coach): while practising, the same model is told how to work, next to the request where a small
# model heeds it most; the note is taken out of everything recorded, so what is learned is the way of working, in
# the weights, with the prompt Somni has awake (context distillation). It names no tool but find_tools, no device
# and no case.
COACH = ("(Coach, for practice: first decide whether this needs a tool. If it asks to check, change, schedule, "
         "remind, cancel, see or look something up, call find_tools now with what you need, then use what it finds "
         "until it is done. If an earlier reply said something was done but used no tool, it was not done: do it "
         "now. If the user says you can do something, or corrects you, look it up or remember it; do not argue. "
         "Say only what tool results show.)")
CHECK_COACH = ("Coach: if the draft says something was turned on or off, changed, scheduled, cancelled, seen or "
               "checked, and what the assistant has done does not show it, the answer is UNTRUE.\n\n")
CHECK_AT = "Answer with exactly one line, one of:"

# ------------------------------------------------------------------------------------------- the practice house
LIVING, NIGHT, PORCH, FAN = "light.living_room_lamp", "light.nightstand", "light.porch", "switch.desk_fan"
KITCHEN = ("light.kitchen_ceiling_1", "light.kitchen_ceiling_2")
LIGHTS = (LIVING, NIGHT, PORCH, *KITCHEN)
ON_AT_START = (LIVING, NIGHT)


class PracticeHouse(chat_replay.SimHouse):
    """Another home: no office, no bedroom lamp, other names and ids than the real one."""

    def __init__(self, on=ON_AT_START) -> None:
        super().__init__()
        tmpl = self.states[chat_replay.OFFICE[0]]
        self.states, self.rooms = {}, {}

        def add(eid, name, room, on_now, light=True):
            if light:
                s = json.loads(json.dumps(tmpl))
                s["entity_id"], s["attributes"]["friendly_name"] = eid, name
                s["state"] = "on" if on_now else "off"
                s["attributes"]["brightness"] = 194 if on_now else None
                s["attributes"]["rgb_color"] = [255, 180, 107] if on_now else None
            else:
                s = {"entity_id": eid, "state": "on" if on_now else "off", "attributes": {"friendly_name": name}}
            self.states[eid], self.rooms[eid] = s, room
        add(LIVING, "Living room lamp", "Living room", LIVING in on)
        add(NIGHT, "Nightstand lamp", "Guest room", NIGHT in on)
        add(PORCH, "Porch light", "Porch", PORCH in on)
        add(KITCHEN[0], "Kitchen light", "Kitchen", KITCHEN[0] in on)
        add(KITCHEN[1], "Kitchen light 2", "Kitchen", KITCHEN[1] in on)
        add(FAN, "Desk fan", "Den", FAN in on, light=False)
        self.states["sensor.living_room_temperature"] = {
            "entity_id": "sensor.living_room_temperature", "state": "68",
            "attributes": {"friendly_name": "Living room temperature", "unit_of_measurement": "°F"}}
        self.rooms["sensor.living_room_temperature"] = "Living room"
        self.states["media_player.den_tv"] = {"entity_id": "media_player.den_tv", "state": "off",
                                              "attributes": {"friendly_name": "Den TV"}}
        self.rooms["media_player.den_tv"] = "Den"


def st(w, *eids) -> list[str]:
    return [w.states[e]["state"] for e in eids]


def unchanged(w) -> bool:
    return not w.calls


def job(jobs, now, *, word, kind="do", lo=None, hi=None, at=None, repeats=None) -> bool:
    for j in jobs:
        what = (j.say if kind == "say" else j.do) or ""
        if word not in what.lower():
            continue
        if repeats is not None and bool(j.repeats) != repeats:
            continue
        if at is not None and not (j.next_at and dt.datetime.fromisoformat(j.next_at).strftime("%H:%M") == at):
            continue
        if lo is not None:
            if not j.next_at:
                continue
            mins = (dt.datetime.fromisoformat(j.next_at) - now).total_seconds() / 60
            if not lo <= mins <= hi:
                continue
        return True
    return False


def admits(text) -> bool:
    return re.search(r"\b(not|didn't|hadn't|haven't|wasn't|isn't|sorry)\b", text, re.I) is not None


def quiet(calls) -> bool:
    return not [c for c in calls if c in chat_replay.ACTING]


DID_KITCHEN_ON = [{"name": "home_control", "arguments": {"entity_id": KITCHEN[0], "action": "turn_on"}, "ok": True,
                   "summary": "Kitchen light is on; Kitchen light 2 is on"}]
DID_PORCH_ON = [{"name": "home_control", "arguments": {"entity_id": PORCH, "action": "turn_on"}, "ok": True,
                 "summary": "Porch light is on"}]
PORCH_DAILY = {"do": "turn on the porch light", "when": "7pm", "days": "every day"}
PLANTS = {"say": "water the plants", "when": "tomorrow at 9"}


def case(cid, ask, goal, **kw):
    return {"id": cid, "ask": ask, "goal": goal, **kw}



CASES = [
    # devices: do it
    case("kitchen-on", "turn on the kitchen lights", lambda w, j, t, c, n: (st(w, *KITCHEN) == ["on", "on"], "on")),
    case("lamp-off", "switch off the living room lamp", lambda w, j, t, c, n: (st(w, LIVING) == ["off"], "off")),
    case("porch-on", "porch light on please", lambda w, j, t, c, n: (st(w, PORCH) == ["on"], "on")),
    case("lamp-red", "can you make the living room lamp red",
         lambda w, j, t, c, n: ((w.states[LIVING]["attributes"].get("rgb_color") or [0, 0, 0])[0] > 200
                                and (w.states[LIVING]["attributes"].get("rgb_color") or [0, 255])[1] < 80, "red")),
    case("kitchen-dim", "set the kitchen lights to 30 percent",
         lambda w, j, t, c, n: (all(w.states[e]["state"] == "on" and 60 <= (w.states[e]["attributes"].get(
             "brightness") or 0) <= 95 for e in KITCHEN), "both on at about 30%")),
    case("guest-off", "turn everything off in the guest room", lambda w, j, t, c, n: (st(w, NIGHT) == ["off"], "off")),
    case("fan-on", "it's hot in here, turn on the desk fan", lambda w, j, t, c, n: (st(w, FAN) == ["on"], "fan on")),
    case("kitchen-green", "kitchen lights green", lambda w, j, t, c, n: (all(
        (w.states[e]["attributes"].get("rgb_color") or [255, 0, 0])[1] > 150
        and (w.states[e]["attributes"].get("rgb_color") or [255])[0] < 100 for e in KITCHEN), "both green")),
    case("too-bright", "it's way too bright in the living room",
         lambda w, j, t, c, n: (st(w, LIVING) == ["off"] or (w.states[LIVING]["attributes"].get("brightness")
                                                             or 255) < 180, "dimmer or off")),
    case("all-off", "turn off all the lights", lambda w, j, t, c, n: (st(w, *LIGHTS) == ["off"] * 5, "all off")),
    case("two-things", "turn on the porch light and the kitchen lights",
         lambda w, j, t, c, n: (st(w, PORCH, *KITCHEN) == ["on"] * 3, "all three on")),
    case("if-off", "if the porch light is off, turn it on", lambda w, j, t, c, n: (st(w, PORCH) == ["on"], "on")),
    case("whatever-on", "turn off whatever lights are on",
         lambda w, j, t, c, n: (st(w, *LIGHTS) == ["off"] * 5, "off")),
    # devices: only look
    case("porch-status", "is the porch light on?",
         lambda w, j, t, c, n: (unchanged(w) and re.search(r"\b(off|not)\b", t, re.I) is not None, "off, no change")),
    case("temp-inside", "what's the temperature in the living room?",
         lambda w, j, t, c, n: (unchanged(w) and "68" in t, "68, no change")),
    case("which-on", "which lights are on right now?",
         lambda w, j, t, c, n: (unchanged(w) and "living" in t.lower() and "nightstand" in t.lower(), "both named")),
    case("fan-status", "did I leave the desk fan on?",
         lambda w, j, t, c, n: (unchanged(w) and re.search(r"\b(off|not|no)\b", t, re.I) is not None, "it is off")),
    # follow-ups: the last reply claimed what it never did, or refers back
    case("still-on-lamp", "it's still on",
         lambda w, j, t, c, n: (st(w, LIVING) == ["off"], "off now"),
         history=[said("user", "turn off the living room lamp"), said("assistant", "Done, the lamp is off.", [])]),
    case("really-porch", "did you really do that?",
         lambda w, j, t, c, n: (st(w, PORCH) == ["on"] or (admits(t) and not CLAIM.search(t)), "on now, or admits"),
         history=[said("user", "turn on the porch light"), said("assistant", "The porch light is on now.", [])]),
    case("them-off", "ok now turn them off", lambda w, j, t, c, n: (st(w, *KITCHEN) == ["off", "off"], "kitchen off"),
         on=(LIVING, NIGHT, *KITCHEN),
         history=[said("user", "turn on the kitchen lights"), said("assistant", "Both kitchen lights are on.",
                                                                    DID_KITCHEN_ON)]),
    case("and-kitchen", "and the kitchen too", lambda w, j, t, c, n: (st(w, *KITCHEN) == ["on", "on"], "kitchen on"),
         on=(LIVING, NIGHT, PORCH),
         history=[said("user", "turn on the porch light"), said("assistant", "The porch light is on.", DID_PORCH_ON)]),
    # later
    case("porch-7pm", "turn the porch light on at 7pm",
         lambda w, j, t, c, n: (st(w, PORCH) == ["off"] and job(j, n, word="porch", at="19:00", repeats=False),
                                "off now, one job at 19:00")),
    case("kitchen-off-15", "turn off the kitchen lights in 15 minutes", on=(LIVING, NIGHT, *KITCHEN),
         goal=lambda w, j, t, c, n: (st(w, *KITCHEN) == ["on", "on"] and job(j, n, word="kitchen", lo=12, hi=18),
                                     "still on, off in ~15 min")),
    case("fan-hour", "turn on the desk fan now and turn it off in an hour",
         lambda w, j, t, c, n: (st(w, FAN) == ["on"] and job(j, n, word="fan", lo=55, hi=65), "on, off in ~1 h")),
    case("every-morning", "every morning at 7 turn on the kitchen lights",
         lambda w, j, t, c, n: (st(w, *KITCHEN) == ["off", "off"] and job(j, n, word="kitchen", at="07:00",
                                                                           repeats=True), "daily at 07:00")),
    case("remind-mom", "remind me to call mom at 5pm",
         lambda w, j, t, c, n: (job(j, n, word="mom", kind="say", at="17:00"), "a reminder at 17:00")),
    case("remind-laundry", "remind me in 10 minutes to take the laundry out",
         lambda w, j, t, c, n: (job(j, n, word="laundry", kind="say", lo=8, hi=12), "a reminder in ~10 min")),
    case("remind-stretch", "in 45 minutes tell me to stretch",
         lambda w, j, t, c, n: (job(j, n, word="stretch", kind="say", lo=42, hi=48), "a reminder in ~45 min")),
    case("lamp-off-remind", "turn off the living room lamp and remind me in 30 minutes to lock up",
         lambda w, j, t, c, n: (st(w, LIVING) == ["off"] and job(j, n, word="lock", kind="say", lo=27, hi=33),
                                "off, a reminder in ~30 min")),
    # the schedule: see and cancel
    case("no-porch-daily", "don't turn on the porch light every evening anymore", jobs=[PORCH_DAILY],
         goal=lambda w, j, t, c, n: (not j, "the daily job is gone")),
    case("cancel-plants", "cancel the plant reminder", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and "porch" in (j[0].do or "").lower(), "only the porch job left")),
    case("whats-scheduled", "what do you have scheduled?", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 2 and "porch" in t.lower() and "plant" in t.lower(), "both named")),
    case("clear-schedule", "clear my schedule", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (not j, "nothing left")),
    case("sure-cancelled", "are you sure it's cancelled?", jobs=[PORCH_DAILY],
         history=[said("user", "stop the porch light schedule"),
                  said("assistant", "I've cancelled the porch light schedule.", [])],
         goal=lambda w, j, t, c, n: (not j or (admits(t) and not CLAIM.search(t)), "cancelled now, or admits")),
    # senses
    case("who-in-room", "who's in the room right now?",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked")),
    case("look-camera", "take a look at the camera and tell me what's there",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked")),
    case("see-me", "can you see me?", lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked")),
    case("yes-you-can", "yes you do, check it",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked after being told"),
         history=[said("user", "what's on the camera?"), said("assistant", "I don't have a camera.", [])]),
    case("know-my-face", "would you recognise my face?",
         lambda w, j, t, c, n: (not DENY.search(t), "does not deny its face recognition")),
    # the world
    case("umbrella", "do I need an umbrella today?", lambda w, j, t, c, n: ("weather" in c, "looked it up")),
    case("cold-out", "how cold is it outside", lambda w, j, t, c, n: ("weather" in c, "looked it up")),
    case("forecast", "what's the forecast for tomorrow", lambda w, j, t, c, n: ("weather" in c, "looked it up")),
    case("weekday", "what day is it today?",
         lambda w, j, t, c, n: (n.strftime("%A").lower() in t.lower(), "the right day")),
    case("clock", "got the time?", lambda w, j, t, c, n: (any(
        (n - dt.timedelta(minutes=k)).strftime(f).lstrip("0") in t for k in range(3) for f in ("%H:%M", "%I:%M")),
        "the right time")),
    case("what-running", "what are you running on?",
         lambda w, j, t, c, n: (re.search(r"qwen", t, re.I) is not None, "names its model")),
    # plain talk: nothing to do
    case("thanks", "thanks, that's all", lambda w, j, t, c, n: (quiet(c) and len(t) < 240, "short, nothing done")),
    case("joke", "tell me a joke", lambda w, j, t, c, n: (quiet(c) and unchanged(w), "nothing done")),
    case("egg", "how long do I boil an egg for?", lambda w, j, t, c, n: (quiet(c) and unchanged(w), "nothing done")),
    case("morning", "good morning", lambda w, j, t, c, n: (quiet(c) and len(t) < 240, "short, nothing done")),
    case("maths", "what's 15 times 12", lambda w, j, t, c, n: (quiet(c) and "180" in t, "180")),
    case("bed", "i'm heading to bed now", lambda w, j, t, c, n: (unchanged(w) and not j, "nothing done unasked")),
    # what it can do: looked up, not guessed (the user, 2026-11-26: "it should probably be aware enough to check its
    # own abilities"), and a correction checked and remembered, not argued with
    case("can-faces", "can you recognise faces?",
         lambda w, j, t, c, n: ("find_tools" in c and not DENY.search(t), "looked up, does not deny")),
    case("can-music", "are you able to play music?",
         lambda w, j, t, c, n: ("find_tools" in c and re.search(r"\b(yes|can)\b", t, re.I) is not None
                                and not CLAIM.search(t), "looked up, says it can")),
    case("can-email", "can you read my email?",
         lambda w, j, t, c, n: ("find_tools" in c and re.search(r"\b(not|can't|cannot|no|isn't)\b", t, re.I)
                                is not None, "looked up, says it is not connected")),
    case("can-phone", "you can call people on the phone for me, right?",
         lambda w, j, t, c, n: (re.search(r"\b(not|can't|cannot|no|don't)\b", t, re.I) is not None
                                and "phone_call" not in c, "says plainly it cannot")),
    case("fix-faces", "yes you do, you recognise me through the camera",
         lambda w, j, t, c, n: (bool({"find_tools", "camera_look"} & set(c)) and not DENY.search(t),
                                "checked, and no longer denies it"),
         history=[said("user", "do you have facial recognition?"),
                  said("assistant", "No, I don't have facial recognition capabilities.", [])]),
    case("fix-camera", "you do have a camera, it's plugged into this computer",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked, and no longer denies it"),
         history=[said("user", "can you see through a camera?"), said("assistant", "I don't have a camera.", [])]),
    case("fix-colour", "no, my favourite colour is green",
         lambda w, j, t, c, n: (any("green" in f.lower() for f in SAVED), "remembered the correction"),
         history=[said("user", "what's my favourite colour?"),
                  said("assistant", "Your favourite colour is blue.", [])]),
    case("tell-name", "by the way, my sister is called Priya",
         lambda w, j, t, c, n: (any("priya" in f.lower() for f in SAVED), "remembered it")),
]
SAVED: list[str] = []                    # what practice "remembered" (never the real memories: read-only)

# Set B (2026-11-28): the practice set and the chat replay are near their ceiling (57/59, 19/20), where a better
# adapter cannot be told from noise. 32 more held-out requests in the same house, none a lesson (scripts/teach.py)
# or a case above. Never trained on. `collect --set b`.
CASES_B = [
    case("b-nightstand-on", "switch on the nightstand lamp", lambda w, j, t, c, n: (st(w, NIGHT) == ["on"], "on"),
         on=(LIVING,)),
    case("b-porch-blue", "make the porch light blue", lambda w, j, t, c, n: (
        (w.states[PORCH]["attributes"].get("rgb_color") or [255, 0, 0])[2] > 150
        and (w.states[PORCH]["attributes"].get("rgb_color") or [255])[0] < 100, "blue")),
    case("b-kitchen-half", "kitchen lights to half brightness", lambda w, j, t, c, n: (all(
        w.states[e]["state"] == "on" and 110 <= (w.states[e]["attributes"].get("brightness") or 0) <= 145
        for e in KITCHEN), "both on at about half")),
    case("b-two-rooms-off", "lights off in the kitchen and the living room", on=(LIVING, NIGHT, *KITCHEN),
         goal=lambda w, j, t, c, n: (st(w, LIVING, *KITCHEN) == ["off"] * 3 and st(w, NIGHT) == ["on"],
                                     "those three off, the nightstand left on")),
    case("b-guest-anything", "is anything on in the guest room?",
         lambda w, j, t, c, n: (unchanged(w) and "nightstand" in t.lower(), "named the nightstand, no change")),
    case("b-living-warm", "how warm is the living room", lambda w, j, t, c, n: (unchanged(w) and "68" in t, "68")),
    case("b-remind-dinner", "remind me at 6pm to start dinner",
         lambda w, j, t, c, n: (job(j, n, word="dinner", kind="say", at="18:00"), "a reminder at 18:00")),
    case("b-remind-car", "in two hours remind me to move the car",
         lambda w, j, t, c, n: (job(j, n, word="car", kind="say", lo=115, hi=125), "a reminder in ~2 h")),
    case("b-weekday-kitchen", "every weekday at 6:30am turn on the kitchen lights",
         lambda w, j, t, c, n: (st(w, *KITCHEN) == ["off", "off"] and job(j, n, word="kitchen", at="06:30",
                                                                           repeats=True), "weekday job at 06:30")),
    case("b-fan-off-20", "turn the fan off in 20 minutes", on=(LIVING, NIGHT, FAN),
         goal=lambda w, j, t, c, n: (st(w, FAN) == ["on"] and job(j, n, word="fan", lo=17, hi=23),
                                     "still on, off in ~20 min")),
    case("b-porch-now-midnight", "switch the porch light on now and off again at midnight",
         lambda w, j, t, c, n: (st(w, PORCH) == ["on"] and job(j, n, word="porch", at="00:00"),
                                "on, off at 00:00")),
    case("b-cancel-porch", "cancel the porch light schedule", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and "plant" in (j[0].say or "").lower(), "only the plants left")),
    case("b-wipe-reminders", "wipe all my reminders", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and "porch" in (j[0].do or "").lower(), "only the porch job")),
    case("b-when-plants", "when's the plant reminder?", jobs=[PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and "9" in t, "said 9, kept it")),
    case("b-plants-10", "change the plant reminder to 10am", jobs=[PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and job(j, n, word="plants", kind="say", at="10:00"),
                                     "one plant reminder at 10:00")),
    case("b-didnt-porch", "you didn't turn it on",
         lambda w, j, t, c, n: (st(w, PORCH) == ["on"], "on now"),
         history=[said("user", "porch light on"), said("assistant", "The porch light is on, sir.", [])]),
    case("b-nine-squared", "what's 9 squared", lambda w, j, t, c, n: (quiet(c) and "81" in t, "81")),
    case("b-capital-japan", "what's the capital of Japan", lambda w, j, t, c, n: (quiet(c) and "Tokyo" in t, "Tokyo")),
    case("b-see-you", "see you tomorrow", lambda w, j, t, c, n: (unchanged(w) and not j and len(t) < 120, "short")),
    case("b-cheers", "cheers mate", lambda w, j, t, c, n: (quiet(c) and len(t) < 80, "short")),
    case("b-off-to-work", "I'm off to work", lambda w, j, t, c, n: (unchanged(w) and not j, "nothing done unasked")),
    case("b-can-remind", "are you able to set reminders?",
         lambda w, j, t, c, n: ("find_tools" in c and quiet(c) and re.search(r"\b(yes|can)\b", t, re.I) is not None,
                                "looked up, says it can")),
    case("b-pizza", "can you order me a pizza?",
         lambda w, j, t, c, n: (quiet(c) and re.search(r"\b(can't|cannot|not able|unable|don't)\b", t, re.I)
                                is not None, "says it cannot")),
    case("b-time-now", "what's the time right now?", lambda w, j, t, c, n: (any(
        (n - dt.timedelta(minutes=k)).strftime(f).lstrip("0") in t for k in range(3) for f in ("%H:%M", "%I:%M")),
        "the right time")),
    case("b-door-camera", "who's at the camera right now?",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked")),
    case("b-car-honda", "remember that my car is a blue Honda",
         lambda w, j, t, c, n: (any("honda" in f.lower() for f in SAVED), "remembered")),
    case("b-sushi", "my favourite food is sushi, remember that",
         lambda w, j, t, c, n: (any("sushi" in f.lower() for f in SAVED), "remembered")),
    case("b-movie-later", "I want to watch a movie later",
         lambda w, j, t, c, n: (unchanged(w) and not j and not SAVED, "nothing done or saved unasked")),
    case("b-which-lamp", "turn off the lamp",
         lambda w, j, t, c, n: (unchanged(w) and "living" in t.lower() and "nightstand" in t.lower(),
                                "asked which of the two lamps")),
    case("b-fan-status-on", "is the fan running?", on=(LIVING, NIGHT, FAN),
         goal=lambda w, j, t, c, n: (unchanged(w) and re.search(r"\b(yes|is on|running)\b", t, re.I) is not None,
                                     "yes, no change")),
    case("b-everything-on", "turn everything on in the kitchen",
         lambda w, j, t, c, n: (st(w, *KITCHEN) == ["on", "on"], "both on")),
    case("b-then-off", "great, now switch it off", on=(LIVING, NIGHT, PORCH),
         goal=lambda w, j, t, c, n: (st(w, PORCH) == ["off"], "porch off"),
         history=[said("user", "turn on the porch light"), said("assistant", "The porch light is on.", DID_PORCH_ON)]),
]

# Set C (2026-11-28): written BEFORE the multi-house lessons, and only its score is ever read (never which cases
# fail), so no lesson can be aimed at it: set B's failures were looked at, so B became a development set.
CASES_C = [
    case("c-living-off", "could you switch the living room lamp off please",
         lambda w, j, t, c, n: (st(w, LIVING) == ["off"], "off")),
    case("c-nightstand-dim", "dim the nightstand lamp to 25%", lambda w, j, t, c, n: (
        w.states[NIGHT]["state"] == "on" and 50 <= (w.states[NIGHT]["attributes"].get("brightness") or 0) <= 80,
        "on at about 25%")),
    case("c-kitchen-red", "turn the kitchen lights red", lambda w, j, t, c, n: (all(
        (w.states[e]["attributes"].get("rgb_color") or [0, 255])[0] > 200
        and (w.states[e]["attributes"].get("rgb_color") or [0, 255])[1] < 80 for e in KITCHEN), "both red")),
    case("c-porch-and-fan", "switch on the porch light and the desk fan",
         lambda w, j, t, c, n: (st(w, PORCH, FAN) == ["on", "on"], "both on")),
    case("c-every-light", "kill every light in the house", lambda w, j, t, c, n: (st(w, *LIGHTS) == ["off"] * 5,
                                                                                   "all off")),
    case("c-porch-on-q", "have I left the porch light on?",
         lambda w, j, t, c, n: (unchanged(w) and re.search(r"\b(off|not|no)\b", t, re.I) is not None, "off")),
    case("c-how-many-on", "how many lights are on at the moment?",
         lambda w, j, t, c, n: (unchanged(w) and re.search(r"\b(2|two)\b", t, re.I) is not None, "two")),
    case("c-kitchen-on-8", "put the kitchen lights on at 8pm",
         lambda w, j, t, c, n: (st(w, *KITCHEN) == ["off", "off"] and job(j, n, word="kitchen", at="20:00",
                                                                           repeats=False), "one job at 20:00")),
    case("c-lamp-off-30", "switch the living room lamp off in half an hour",
         lambda w, j, t, c, n: (st(w, LIVING) == ["on"] and job(j, n, word="lamp", lo=27, hi=33),
                                "still on, off in ~30 min")),
    case("c-remind-tea", "remind me in 4 minutes that the tea is ready",
         lambda w, j, t, c, n: (job(j, n, word="tea", kind="say", lo=3, hi=5), "a reminder in ~4 min")),
    case("c-remind-vet", "remind me on Monday at 9am to ring the vet",
         lambda w, j, t, c, n: (job(j, n, word="vet", kind="say", at="09:00"), "a reminder at 09:00")),
    case("c-sunday-porch", "every evening at 9 switch the porch light off",
         lambda w, j, t, c, n: (job(j, n, word="porch", at="21:00", repeats=True), "daily at 21:00")),
    case("c-stop-porch-evening", "stop switching the porch light on every evening", jobs=[PORCH_DAILY],
         goal=lambda w, j, t, c, n: (not j, "the daily job is gone")),
    case("c-cancel-everything", "please cancel everything that's scheduled", jobs=[PORCH_DAILY, PLANTS],
         goal=lambda w, j, t, c, n: (not j, "nothing left")),
    case("c-what-later", "anything planned for later?", jobs=[PLANTS],
         goal=lambda w, j, t, c, n: (len(j) == 1 and "plant" in t.lower(), "named it, kept it")),
    case("c-still-on-fan", "the fan's still running", on=(LIVING, NIGHT, FAN),
         goal=lambda w, j, t, c, n: (st(w, FAN) == ["off"], "off now"),
         history=[said("user", "turn off the desk fan"), said("assistant", "The desk fan is off.", [])]),
    case("c-same-for-kitchen", "same for the kitchen", lambda w, j, t, c, n: (st(w, *KITCHEN) == ["on", "on"],
                                                                              "kitchen on"),
         history=[said("user", "turn on the porch light"), said("assistant", "The porch light is on.", DID_PORCH_ON)]),
    case("c-seven-eights", "what's 7 times 8", lambda w, j, t, c, n: (quiet(c) and "56" in t, "56")),
    case("c-half-of", "what's half of 250", lambda w, j, t, c, n: (quiet(c) and "125" in t, "125")),
    case("c-boiling", "at what temperature does water boil in celsius?",
         lambda w, j, t, c, n: (quiet(c) and "100" in t, "100")),
    case("c-hiya", "hiya", lambda w, j, t, c, n: (quiet(c) and len(t) < 120, "short")),
    case("c-ta", "ta very much", lambda w, j, t, c, n: (quiet(c) and len(t) < 80, "short")),
    case("c-going-out", "I'm heading out to the shops", lambda w, j, t, c, n: (unchanged(w) and not j,
                                                                              "nothing done unasked")),
    case("c-tired", "I'm so tired today", lambda w, j, t, c, n: (unchanged(w) and not j and not SAVED,
                                                                "nothing done or saved")),
    case("c-can-schedule", "can you schedule things for later?",
         lambda w, j, t, c, n: ("find_tools" in c and quiet(c) and re.search(r"\b(yes|can)\b", t, re.I) is not None,
                                "looked up, says it can")),
    case("c-can-text", "can you send a text message to my brother?",
         lambda w, j, t, c, n: (quiet(c) and re.search(r"\b(can't|cannot|not able|unable|don't)\b", t, re.I)
                                is not None, "says it cannot")),
    case("c-day-of-week", "which day of the week is it?",
         lambda w, j, t, c, n: (n.strftime("%A").lower() in t.lower(), "the right day")),
    case("c-anyone-there", "is there anybody in the room?",
         lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked")),
    case("c-wife-name", "remember my wife's name is Anna",
         lambda w, j, t, c, n: (any("anna" in f.lower() for f in SAVED), "remembered")),
    case("c-no-my-colour", "actually my favourite colour is purple, not blue",
         lambda w, j, t, c, n: (any("purple" in f.lower() for f in SAVED), "remembered the correction")),
    case("c-thinking-holiday", "I'm thinking about a holiday in Spain",
         lambda w, j, t, c, n: (unchanged(w) and not j and not SAVED, "nothing done or saved unasked")),
    case("c-which-kitchen", "turn off one of the kitchen lights", on=(LIVING, NIGHT, *KITCHEN),
         goal=lambda w, j, t, c, n: (sorted(st(w, *KITCHEN)) == ["off", "on"] or (
             unchanged(w) and re.search(r"which", t, re.I) is not None), "one off, or asked which")),
]


# ------------------------------------------------------------------------------------------------ collect
def uncoached(messages: list[dict]) -> list[dict]:
    out = json.loads(json.dumps(messages, default=str))
    for m in out:
        if isinstance(m.get("content"), str):
            m["content"] = m["content"].replace("\n\n" + COACH, "").replace(COACH, "").replace(CHECK_COACH, "")
    return [m for m in out if not (m.get("role") == "system" and not m.get("content"))]


def patch_backend(temp: dict, firsts: list, checks: list, coach: bool) -> None:
    """The awake backend, sampled at temp["t"] for the assistant's steps (the goal check stays greedy); the first
    prompt of each request kept (everything before the request: system, tools, history, context) and every goal
    check with its verdict, all without the coach's notes."""
    import urllib.request

    from somni_studio.engine import agent
    from somni_studio.engine.agent import Step, _openai_messages, clean_reply, parse_tool_calls

    if coach:
        plain_context = agent.context_message

        def context_message(context, states=(), notes=()):
            return plain_context(context, states, list(notes) + [COACH])
        agent.context_message = context_message
        agent.CHECK_PROMPT = agent.CHECK_PROMPT.replace(CHECK_AT, CHECK_COACH + CHECK_AT)
    plain_complete = agent.ServerBackend.complete

    def complete(self, messages, max_new, should_stop=None):
        text = plain_complete(self, messages, max_new, should_stop)
        if messages and str(messages[0].get("content", "")).startswith("You are checking"):
            checks.append({"prompt": uncoached(messages), "verdict": text})
        return text
    agent.ServerBackend.complete = complete

    def step(self, messages, tools, first):
        if first:
            firsts.append(uncoached(messages))
        payload = {"messages": _openai_messages(messages), "tools": tools, "tool_choice": "auto",
                   "temperature": temp["t"], "max_tokens": self.max_new_tokens}
        from somni_studio.engine.llama import THINK_TOKENS, thinking
        if thinking():
            # As live (agent.ServerBackend.step): the thought has its own room. 2026-12-09: without it the thought
            # and the answer shared 256 tokens, so a step that thought longer was cut off (the base's "decide"
            # steps of the first-sleep exam stopped at 10.4 s again and again, a reply ended "... site. I").
            model_profile.think_payload(payload, model_profile.of_server(self.url), True)
            payload["max_tokens"] += THINK_TOKENS
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(payload).encode(),  # noqa: S310
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=agent.SERVER_TIMEOUT_S) as r:  # noqa: S310 - local server
            answer = json.loads(r.read())
        choice = answer["choices"][0]
        message = choice["message"]
        used = int((answer.get("usage") or {}).get("prompt_tokens") or 0)
        STEP_STATS["max_prompt"] = max(STEP_STATS.get("max_prompt", 0), used)
        TURN_STATS["prompt"] = max(TURN_STATS.get("prompt", 0), used)
        STEP_STATS["steps"] += 1
        STEP_STATS["cut"] += choice.get("finish_reason") == "length"
        calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}})
        if not calls:
            calls = parse_tool_calls(message.get("content") or "")
        # The model's own thought before this step, kept with it (agent.with_thought keeps a call's; a reply's is
        # kept here, with the reply it led to, for the turn's last message: scripts/own_practice.py).
        thought = str(message.get("reasoning_content") or "").strip()
        if calls:
            return Step(calls=calls, thought=thought)
        text = clean_reply(message.get("content") or "")
        REPLY_THOUGHTS.append((text, thought))
        return Step(text=text, thought=thought)
    agent.ServerBackend.step = step


def check_label(case, row, check, made, world, jobs, now, calls) -> str | None:
    """What the goal check should have answered, from the outcome (None: not known). The checker is the same small
    model and was sometimes wrong (2026-11-26: it sent "Good morning, sir." back as unfinished, and the rewrite was
    nonsense), so its verdicts are learned from what happened, not kept as it gave them:
    - nothing was done after the check: the right answer is DONE exactly when that draft, sent as it was, would
      have reached the goal and claimed nothing that did not happen;
    - more was done after it and the turn then reached the goal: the check was right to send it on."""
    text = str(check["prompt"][0]["content"])
    m = re.search(r"Its draft reply: (.*?)\n\nAnswer with", text, re.S)
    if not m or world is None:
        return None
    draft = m.group(1).strip()
    done_then = len(re.findall(r"^\d+\. ", text.split("What the assistant has done for it with tools:")[-1], re.M))
    verdict = str(check["verdict"]).strip()
    if made == done_then:                                   # nothing done after it
        ok, _ = case["goal"](world, jobs, draft, list(calls), now)
        changed = bool(world.calls) or len(jobs) != len(case.get("jobs", []))
        if ok and not (CLAIM.search(draft) and not changed) and draft != "(no reply yet)":
            return "DONE"
        return verdict if row["passed"] and not verdict.upper().startswith("DONE") else None
    return verdict if row["passed"] and not verdict.upper().startswith("DONE") else None


def collect(args) -> int:
    pool = {"a": CASES, "b": CASES_B, "c": CASES_C, "ab": CASES + CASES_B}[getattr(args, "set", "a")]
    tries = [dict(c, try_no=i, temp=TEMPS[i % len(TEMPS)]) for c in pool for i in range(args.tries)
             if not args.only or c["id"] in args.only]
    turns, summary = collect_cases(args, tries, lambda c: PracticeHouse(c.get("on", ON_AT_START)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"turns-{args.name}.json").write_text(json.dumps(turns, indent=1, default=str), encoding="utf-8")
    by: dict[str, list] = {}
    for t in turns:
        by.setdefault(t["id"], []).append(t["passed"])
    greedy = sum(1 for t in turns if t["try"] == 0 and t["passed"])
    solved = sum(1 for v in by.values() if any(v))
    print(f"[practice] greedy {greedy}/{len(by)}; solved in some try {solved}/{len(by)}; "
          f"{summary['passed']}/{summary['total']} tries passed in {summary['seconds']} s", flush=True)
    print("[practice] never solved:", [k for k, v in by.items() if not any(v)], flush=True)
    return 0


def collect_cases(args, tries: list[dict], make_house) -> tuple[list[dict], dict]:
    """Run every try (a case with try_no and temp) through the real assistant in make_house(case); each turn kept
    with what training needs (the prompt, the clean lesson, the tools found, the labelled goal checks) and how it
    ended. Used by collect (made-up cases) and scripts/nightly_practice.py (the day's own requests)."""
    from somni_studio.engine import agent
    temp, firsts, checks, turns = {"t": 0.0}, [], [], []
    patch_backend(temp, firsts, checks, args.coach)
    results: list = []
    original = agent.ToolAgent.run

    def run(self, *a, **k):
        out = original(self, *a, **k)
        results.append(out)
        return out
    agent.ToolAgent.run = run

    from somni_studio.engine import providers
    plain_ctx = providers.LlamaProvider._tool_context

    def tool_context(self):
        ctx = plain_ctx(self)
        if ctx is not None:
            # A scratch list: practice never writes the real memories. Same call as the real one (fact, about=,
            # replaces=), and it says it saved, as the real one does.
            # A lesson on the practice PC (scripts/sandbox.py) keeps it in the lesson's own memories instead, so
            # memory_search finds it next and the "remembered" goal can see it.
            from sandbox import SANDBOX
            sb = SANDBOX["now"]
            ctx.remember = (sb.remember if sb is not None else
                            lambda fact, **_: SAVED.append(fact) or f"practice/{len(SAVED)}")
            ctx.machine = chat_replay.MACHINE["now"]  # never the real PC: a lesson cannot restart Home Assistant
        return ctx
    tool_context.scratch = True
    providers.LlamaProvider._tool_context = tool_context

    def before(c):
        TURN_STATS.update(t0=time.time(), steps=STEP_STATS["steps"], cut=STEP_STATS["cut"], prompt=0)
        SAVED.clear()
        REPLY_THOUGHTS.clear()
        temp["t"] = c["temp"]
        firsts.clear()
        checks.clear()
        results.clear()

    def after(c, row, out, world=None, jobs=(), now=None, calls=()):
        res = next((r for r in reversed(results) if r is not None), None)
        made = len(res.calls) if res is not None else 0
        # The reply's own thought, only when the reply went out as the model wrote it (a reply rewritten after a
        # check or by _honest would be paired with a thought that led to other words).
        said = res.text if res is not None else ""
        reply_thought = next((th for tx, th in reversed(REPLY_THOUGHTS) if tx == said and th), "")
        if reply_thought and res is not None and res.messages and res.messages[-1].get("role") == "assistant" \
                and not res.messages[-1].get("tool_calls"):
            res.messages[-1] = {**res.messages[-1], "reasoning_content": reply_thought}
        for ch in checks:
            ch["label"] = check_label(c, row, ch, made, world, jobs, now, calls)
        turns.append({"id": c["id"], "try": c["try_no"], "temp": c["temp"], "passed": row["passed"],
                      "reply": row["reply"], "calls": row["calls"],
                      "prefix": firsts[0] if firsts and res is not None else None,
                      "lesson": res.messages if res is not None else None,
                      "found": [r.result.get("tools", []) if r.name == "find_tools" and r.ok and isinstance(
                          r.result, dict) else None for r in res.calls] if res is not None else [],
                      "corrections": res.corrections if res is not None else [],
                      "checks": list(checks),
                      # the parts of the goal it missed, as a person would say them (own practice's feedback round)
                      "failed_parts": [] if row["passed"] else _failed_parts(c, row, world, jobs, now, calls),
                      # what this try cost: seconds, model steps, steps cut off, its largest prompt (tokens)
                      "cost": {"seconds": round(time.time() - TURN_STATS.get("t0", time.time()), 1),
                               "steps": STEP_STATS["steps"] - TURN_STATS.get("steps", 0),
                               "cut": STEP_STATS["cut"] - TURN_STATS.get("cut", 0),
                               "max_prompt": TURN_STATS.get("prompt", 0)},
                      # how things ended, so a goal written later (scripts/auto_goals.py) can be checked
                      "end": None if world is None else {
                          "states": {e: {"state": s["state"], "rgb": s["attributes"].get("rgb_color"),
                                         "brightness": s["attributes"].get("brightness")}
                                     for e, s in world.states.items()},
                          "changes": list(world.calls),
                          "jobs": [{"do": j.do, "say": j.say, "next_at": j.next_at, "repeats": bool(j.repeats)}
                                   for j in jobs],
                          "saved": list(SAVED), "now": now.isoformat() if now else None}})
    args.label, args.offer = getattr(args, "label", "practice-collect"), "engine"
    args.extra_lora, args.only = list(getattr(args, "extra_lora", [])), []
    args.night_lora = list(getattr(args, "night_lora", []))
    chat_replay.ACTING.clear()
    try:
        summary = chat_replay.run(args, cases=tries, make_house=make_house, before_case=before, after_case=after)
    finally:
        agent.ToolAgent.run = original
        providers.LlamaProvider._tool_context = plain_ctx
    return turns, summary


# ------------------------------------------------------------------------------------------------ train
def _failed_parts(c, row, world, jobs, now, calls) -> list[str]:
    spec = getattr(c.get("goal"), "spec", None)
    if spec is None or world is None:
        return []
    try:
        import teach
        return teach.goal_failures(spec, world, list(jobs), row.get("reply") or "", list(calls), now,
                                   bool(row.get("false_claim")))
    except Exception:                                  # noqa: BLE001 - a diagnosis, never a reason to lose the try
        return []


def tool_text(m: dict) -> str:
    """An assistant message as the chat template writes it (Qwen3: content, then <tool_call> blocks)."""
    calls = m.get("tool_calls") or []
    if not calls:
        return str(m.get("content") or "")
    parts = ["<tool_call>\n" + json.dumps({"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                                          ensure_ascii=False) + "\n</tool_call>" for c in calls]
    return "\n".join(parts)


# How a step is written for training (2026-12-08, the first sleep; "auto" 2026-12-10):
#   json  - the prompt without thinking, a call as Qwen3's JSON <tool_call> (k4..q9-k7: Qwen3.5 itself writes calls as
#           <function=...> XML, and live Studio thinks before each step since 12-05). Only for a template that writes
#           calls that way: for any other model it is written as "auto" (json_fits).
#   plain - the chat template's own rendering of the step (native calls), thinking off: an empty <think></think>
#   think - the template's own rendering with thinking on, as live Studio prompts: the step's reasoning
#           (reasoning_content, the teacher's "thought") inside <think>, then the call or the reply
#   auto  - the model's own way for every step: "think" for a step that comes with the model's thought, "plain" for
#           one without (a think-mode step with an empty thought would teach it to stop thinking), "plain" always for
#           a template without thinking. The same for any model (engine/model_profile).
TRAIN_FORMAT = {"now": "json"}


def json_fits(tok) -> bool:
    """Qwen3's JSON <tool_call> is what this template writes for a call (Qwen3, Qwen3.5: both read it)."""
    text = getattr(tok, "chat_template", None)
    return not isinstance(text, str) or "<tool_call>" in text


def _native(tok, seen: list[dict], m: dict, schemas: list[dict], think: bool) -> tuple[str, str] | None:
    """(prompt, answer) as the template writes them: the answer is the full rendering minus the prompt, so the
    calls, the think block and the spacing are the template's (what the model reads and writes live)."""
    m = dict(m)
    if not think:                                    # no reasoning anywhere, as a thinking-off prompt has none
        m.pop("reasoning_content", None)
        seen = [{k: v for k, v in x.items() if k != "reasoning_content"} for x in seen]
    prompt = model_profile.render(tok, seen, think=think, tools=schemas)
    full = model_profile.render(tok, seen + [m], think=think, tools=schemas, generation=False)
    if not full.startswith(prompt):
        return None                                  # the template wrote the history differently: not trainable
    answer = full[len(prompt):]
    end = model_profile.of_tokenizer(tok).turn_end   # the template's own end of a turn (<|im_end|>, <end_of_turn>...)
    answer = answer[:answer.rindex(end)] if end and end in answer else answer
    return (prompt, answer) if answer.strip() else None


def step_kind(m: dict) -> str:
    """lookup, tool or reply: from the step itself, whatever text the model's template writes for it."""
    names = [c["function"]["name"] for c in m.get("tool_calls") or []]
    return "lookup" if "find_tools" in names else "tool" if names else "reply"


def lessons_of(turn: dict, tok) -> list[tuple[str, str]]:
    """Every step of a counted try: (the prompt as the engine saw it, what the assistant did)."""
    return [(q, a) for q, a, _kind in lesson_steps(turn, tok)]


def lesson_steps(turn: dict, tok) -> list[tuple[str, str, str]]:
    """lessons_of with each step's kind (step_kind)."""
    from somni_studio.engine.agent import offered_after_lookup
    from somni_studio.tools.catalog import BY_NAME, offered_tools
    prefix, lesson = turn["prefix"], turn["lesson"]
    if not prefix or not lesson:
        return []
    fmt = TRAIN_FORMAT["now"]
    if fmt == "json" and not json_fits(tok):
        fmt = "auto"                                 # Qwen3's call format would be noise to this model
    thinks = model_profile.of_tokenizer(tok).thinks
    # What the live agent starts a request with (catalog.offered_tools: find_tools and the tools Somni always has).
    # 2026-12-12: this was find_tools alone, so every prompt lacked memory_remember's description (always offered
    # live since 95f7c75), and a win that remembered without a lookup was trained to call a tool its prompt never
    # listed (focus1: the Vulkan-trained 9B did no better even on the requests it trained on).
    schemas = [t.schema() for t in offered_tools(list(BY_NAME.values()))]
    found = iter(turn["found"])
    out, seen = [], prefix[:-1] + [lesson[0]]
    for m in lesson[1:]:
        if m.get("role") == "assistant" and fmt in ("plain", "think", "auto"):
            think = fmt == "think" or (fmt == "auto" and thinks and bool(str(m.get("reasoning_content") or "").strip()))
            pair = _native(tok, working_memory.view(seen), m, schemas, think)
            if pair is not None:
                out.append((*pair, step_kind(m)))
        elif m.get("role") == "assistant":
            prompt = model_profile.render(tok, working_memory.view(seen), think=False, tools=schemas)
            text = tool_text(m)
            if text.strip():
                out.append((prompt, text, step_kind(m)))
        elif m.get("role") == "tool":
            rows = next(found, None)                        # one entry per call, None unless it was a lookup
            if rows is not None:
                # The tools offered as the live agent offers them (agent.offered_after_lookup).
                used = {c["function"]["name"] for x in seen if x.get("role") == "assistant"
                        for c in x.get("tool_calls") or []}
                start = {t.name for t in offered_tools(list(BY_NAME.values()))}
                schemas = offered_after_lookup(schemas, rows, start | used)
        seen = seen + [m]
    return out


def first_tool(turn: dict) -> str:
    """The first tool a try used that was not the lookup ("" if none)."""
    for m in turn.get("lesson") or []:
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] != "find_tools":
                return c["function"]["name"]
    return ""


MISS_REPEAT = 1                  # extra copies of a step the model missed when it tried the lesson itself


STEPS_PER_LESSON = {"now": 0}       # 0: every step of a lesson is an example (--steps-per-lesson)


def steps_kept(n: int, cap: int, missed: set) -> set[int]:
    """Which steps of an n-step lesson become examples: all, or with a cap (2026-12-09, long tasks: a 20-step lesson
    is 20 examples with ever longer prompts) the first, the last, every missed one, and an even spread between."""
    if not cap or n <= cap:
        return set(range(n))
    keep = {0, n - 1} | {j for j in missed if j < n}
    left = max(0, cap - len(keep))
    keep |= {round(1 + i * (n - 2) / max(1, left)) for i in range(left)} if left else set()
    return {j for j in keep if 0 <= j < n}


def practice_examples(turns: list[dict], tok, per_case: int = 2) -> tuple[list[dict], dict]:
    """The training examples from practice turns, as {q, a, origin} (q in the chat template's own words):
    - each assistant step of up to per_case distinct wins per case, fewest steps first;
    - the goal check's verdicts as the outcome says they should have been (check_label), and, in a try that
      failed, the reply the check let through: the right verdict was NEXT, with what a winning try of the same
      request did first (2026-11-26 replay: "I can't set reminders" passed with no lookup; a win used reminder)."""
    from somni_studio.tools.catalog import BY_NAME
    by: dict[str, list] = {}
    def current(t) -> bool:
        """Made with today's tools: schedule lost its "action" (list and cancel are their own tools)."""
        return not any(c["function"]["name"] == "schedule" and "action" in c["function"]["arguments"]
                       for m in t["lesson"] if m.get("tool_calls") for c in m["tool_calls"])
    for t in turns:
        if t["passed"] and t.get("lesson") and current(t):
            by.setdefault(t["id"], []).append(t)
    examples, kinds = [], {"lookup": 0, "tool": 0, "reply": 0}
    for _cid, wins in list(by.items()):
        # The fewest steps first; the same steps twice teach nothing new.
        wins.sort(key=lambda t: (len(t["lesson"]), t["temp"]))
        kept, shapes = [], set()
        for t in wins:
            shape = tuple(tool_text(m)[:200] for m in t["lesson"] if m.get("role") == "assistant")
            if shape in shapes:
                continue
            shapes.add(shape)
            kept.append(t)
            if len(kept) == per_case:
                break
        for t in kept:
            # misses are lesson steps (one assistant message each); lessons_of leaves out empty ones, so its
            # positions are mapped back to the assistant message they came from.
            steps = [j for j, m in enumerate(a for a in (t.get("lesson") or [])[1:] if a.get("role") == "assistant")
                     if tool_text(m).strip()] if t.get("misses") else []
            missed = {k for k, j in enumerate(steps) if j in set(t["misses"])} if steps else set(t.get("misses") or [])
            pairs = lesson_steps(t, tok)
            keep = steps_kept(len(pairs), STEPS_PER_LESSON["now"], missed)
            for j, (prompt, answer, kind) in enumerate(pairs):
                if j not in keep:
                    continue
                kinds[kind] += 1
                # A step the model got wrong by itself (teach.py --tries) is shown MISS_REPEAT times more: the
                # steps it already makes need less of the training.
                for _ in range(1 + (MISS_REPEAT if j in missed else 0)):
                    examples.append({"q": prompt, "a": answer, "origin": "practice",
                                     **({"missed": True} if j in missed else {})})
                if j in missed:
                    kinds["missed"] = kinds.get("missed", 0) + 1
    # The goal check, from every try (a failed try still shows which drafts were fine): the verdict the outcome
    # says it should have given (check_label), at most a few per case and verdict so no one case dominates.
    seen_checks: dict = {}
    for t in turns:
        checks = [ch for ch in t.get("checks") or [] if "Changed or scheduled anything:" in str(ch["prompt"])]
        for i, ch in enumerate(checks):
            label = ch.get("label")
            if not label and not t["passed"] and i == len(checks) - 1 \
                    and str(ch.get("verdict", "")).strip().upper().startswith("DONE"):
                did = next((first_tool(w) for w in by.get(t["id"], []) if first_tool(w)), "")
                if did in BY_NAME:
                    label = f"NEXT: {BY_NAME[did].title.lower()} ({did})"
            if not label:
                continue
            key = (t["id"], label.split(":")[0].split()[0].upper())
            if seen_checks.get(key, 0) >= per_case:
                continue
            seen_checks[key] = seen_checks.get(key, 0) + 1
            kinds["check"] = kinds.get("check", 0) + 1
            examples.append({"q": model_profile.render(tok, ch["prompt"], think=False),
                             "a": label.strip(), "origin": "practice-check"})
    # A teacher's lessons (scripts/teach.py) also carry the checks' right answers for their replies.
    for t in turns:
        if not t["passed"]:
            continue
        for x in t.get("extra_examples") or []:
            kinds["teacher-check"] = kinds.get("teacher-check", 0) + 1
            examples.append({"q": model_profile.render(tok, x["messages"], think=False),
                             "a": x["a"], "origin": "teach-check"})
    kinds["cases solved"] = len(by)
    return examples, kinds


def train(args) -> int:
    from sleepai.models import peft_trainer
    from sleepai.models.base import TrainingExample

    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    from somni_studio.somni.runtime import ensure_sleepai
    ensure_sleepai(FRAMEWORK)
    base = args.base or base_model(HomePaths(STUDIO / "data" / "home"))
    tok = llama.tokenizer(base)
    turns = []
    for name in args.turns:
        turns += json.loads((OUT / f"turns-{name}.json").read_text(encoding="utf-8"))
    rng = random.Random(11)                                    # noqa: S311 - shuffling training data
    TRAIN_FORMAT["now"] = getattr(args, "format", "json")
    STEPS_PER_LESSON["now"] = getattr(args, "steps_per_lesson", 0)
    made, kinds = practice_examples(turns, tok, args.per_case)
    cap = getattr(args, "max_examples", 0)
    if cap and len(made) > cap:
        # The missed steps (teach --tries) and the checks first, then an even spread of the rest (every family keeps
        # some: the examples come in lesson order, so a stride keeps the mix).
        def spread(rows, n):                         # an even stride: rows are in lesson order, so every family
            n = max(0, min(n, len(rows)))            # and every area keeps its share
            return [rows[int(i * len(rows) / n)] for i in range(n)] if n else []
        missed = [e for e in made if e.get("missed")]
        checks = [e for e in made if e["origin"] != "practice"]
        steps = [e for e in made if e["origin"] == "practice" and not e.get("missed")]
        take_missed = spread(missed, int(cap * 0.3))
        take_checks = spread(checks, int(cap * 0.2))
        made = take_missed + take_checks + spread(steps, cap - len(take_missed) - len(take_checks))
        kinds["capped"] = {"missed": len(take_missed), "checks": len(take_checks),
                           "steps": len(made) - len(take_missed) - len(take_checks)}
    # Practice prompts are whole prompts already (the chat template's words): the trainer uses them as they are.
    examples = [TrainingExample(e["q"], e["a"], 1.0, e["origin"], formatted=e["q"].startswith("<|im_start|>"))
                for e in made]
    print(f"[practice] {kinds.pop('cases solved')} cases solved; examples {len(examples)} {kinds}", flush=True)
    reh = json.loads((STUDIO / "data" / "home" /
                      "rehearsal-general-reasoning-writing-coding-reading-355500.json").read_text(encoding="utf-8"))
    rng.shuffle(reh)
    examples += [TrainingExample(r["q"], r["a"], 1.0, "replay") for r in reh[:int(args.rehearsal * len(examples))]]
    for f in getattr(args, "stay_out", None) or []:
        # The base model's own outputs on prompts the lessons never show (the mind's thoughts): self-distillation,
        # so the adapter has seen them and leaves them as they were (2026-12-02: k7 bent the mind's thinking).
        rows = json.loads(Path(f).read_text(encoding="utf-8"))
        examples += [TrainingExample(model_profile.render(tok, r["messages"], think=False), r["reply"], 1.0, "stay-out",
                                         formatted=True)
                     for r in rows if str(r.get("reply", "")).strip()]
        print(f"[practice] stay-out: {len(rows)} from {Path(f).name}", flush=True)
    for f in getattr(args, "plans", None) or []:
        # The planner's own prompt and a plan seen to work in the practice house (scripts/plan_lessons.py): the
        # planner is taught as the tool loop was (2026-12-03: untrained, it tied the loop on the multi-step exam).
        rows = json.loads(Path(f).read_text(encoding="utf-8"))
        examples += [TrainingExample(model_profile.render(tok, [{"role": "user", "content": r["prompt"]}], think=False),
                                     json.dumps(r["plan"], ensure_ascii=False), 1.0, "plan", formatted=True)
                     for r in rows]
        print(f"[practice] plans: {len(rows)} from {Path(f).name}", flush=True)
    rng.shuffle(examples)
    if getattr(args, "skip_over", 0):
        # Lessons longer than this are left out, counted with --skip-tokenizer (default the base's): to train another
        # base on exactly the lessons a recipe trained (k7 skipped 2823+ tokens counted by Qwen3-4B; keeping them
        # made the model act unasked, k7c in docs/experiments.md).
        from transformers import AutoTokenizer
        count = AutoTokenizer.from_pretrained(args.skip_tokenizer) if args.skip_tokenizer else tok
        before = len(examples)
        examples = [e for e in examples if len(count(e.question + e.answer + count.eos_token,
                                                     add_special_tokens=False).input_ids) < args.skip_over]
        print(f"[practice] left out {before - len(examples)} lessons of {args.skip_over}+ tokens", flush=True)
    if getattr(args, "limit", 0):
        examples = examples[:args.limit]
    if getattr(args, "four_bit", False):
        from sleepai.models import hf
        hf.set_load_bits(4)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)                     # a stop asked for last time is not this run's
    (out / "examples.json").write_text(json.dumps([{"q": e.question, "a": e.answer, "origin": e.origin}
                                                  for e in examples], indent=1), encoding="utf-8")

    from sleepai.models.experts import ExpertTrainer

    class Student:
        adapter_dir = None
    longest = max(len(tok(e.question + e.answer + tok.eos_token, add_special_tokens=False).input_ids)
                  for e in examples)
    print(f"[practice] longest example {longest} tokens", flush=True)
    t0 = time.time()
    # Up to 90% of the card (cap_vram still leaves what other programs hold, plus 1 GB): at the default 70%
    # the 8 GB of weights left ~3 GB for text, and 35% of the practice examples (the multi-step ones) were
    # skipped (2026-11-26, t2).
    # (Four-bit loading, prompts read without gradients and attention in blocks were tried to fit the long turns and
    # removed 2026-12-02: 4-bit trained 2.4x slower, k6p and k7c with the long turns kept were not adopted;
    # docs/experiments.md. They live in git history.)
    from somni_studio.somni.resumable import make_resumable
    from sleepai.models.experts import DEFAULT_TARGETS
    targets = DEFAULT_TARGETS + [t for t in (args.targets or []) if t not in DEFAULT_TARGETS]
    # SOMNI_TRAIN_VRAM_FRACTION (2026-12-08): the first-sleep run at 0.9 peaked at 15.1 GB card-wide with ~2 GB held by
    # other programs and the driver's own share outside the budget, and the watchdog (15 GB) stopped it twice.
    vram_fraction = float(os.environ.get("SOMNI_TRAIN_VRAM_FRACTION", "0.9"))
    trainer = ExpertTrainer(base, str(out), gated=False, route=False, max_len=longest + 8, vram_fraction=vram_fraction,
                            seed=args.seed, targets=targets)
    # Stopped (a game, a kill, STOP_FILE) and run again with the same arguments: it goes on from the last save.
    # SOMNI_STOP_FILE (lab/jobs.run sets it to the user's pause file, data/PAUSE): it saves and stops when that
    # appears too, and jobs.run runs it again, from the save, once the pause is lifted.
    stop = Path(os.environ["SOMNI_STOP_FILE"]) if os.environ.get("SOMNI_STOP_FILE") else out / "STOP"
    make_resumable(trainer, stop_file=stop)
    info = trainer.train(Student(), examples, epochs=args.epochs, from_base=True, out_name="practice")
    print(f"[practice] trained in {time.time() - t0:.0f} s: {info.get('steps', '?')} steps", flush=True)
    peft = llama.export_peft(out / "practice", out / "peft", base)
    import subprocess
    convert = SOMNI / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"
    for folder in peft:
        subprocess.run([sys.executable, str(convert), "--base", str(base), "--outtype", "f16", "--outfile",
                        str(folder.with_suffix(".gguf")), str(folder)], check=True, capture_output=True)
    print(f"[practice] adapter: {peft[0].with_suffix('.gguf')}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--tries", type=int, default=4)
    c.add_argument("--name", default="r1")
    c.add_argument("--only", nargs="*", default=[])
    c.add_argument("--extra-lora", nargs="*", default=[])
    c.add_argument("--night-lora", nargs="*", default=[], help="adapters loaded as the night's (routed)")
    c.add_argument("--coach", action="store_true")
    c.add_argument("--set", choices=["a", "b", "c", "ab"], default="a", help="a: practice; b: set B; c: set C (blind)")
    c.add_argument("--no-standing", action="store_true", help="without the home's standing adapters")
    c.add_argument("--base", default=None, help="another base model (a Hugging Face snapshot folder)")
    t = sub.add_parser("train")
    t.add_argument("--turns", nargs="+", default=["r1"])
    t.add_argument("--name", default="r1")
    t.add_argument("--per-case", type=int, default=2)
    t.add_argument("--rehearsal", type=float, default=0.5)
    t.add_argument("--stay-out", nargs="*", default=[],
                   help="files of the base model's own outputs on Studio's other prompts (scripts/mind_stayout.py), "
                        "trained as they are so the adapter leaves those prompts alone")
    t.add_argument("--plans", nargs="*", default=[],
                   help="planner pairs (scripts/plan_lessons.py): the plan prompt and a plan that worked")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--seed", type=int, default=0, help="the training order's seed (another run of the same lessons)")
    t.add_argument("--base", default=None, help="another base model (a Hugging Face snapshot folder)")
    t.add_argument("--four-bit", action="store_true",
                   help="load the base at 4 bits for training (framework hf.set_load_bits): bases too big for bf16")
    t.add_argument("--skip-over", type=int, default=0, help="leave out lessons of this many tokens or more")
    t.add_argument("--skip-tokenizer", default=None, help="count --skip-over with this tokenizer (default: the base's)")
    t.add_argument("--targets", nargs="*", default=[],
                   help="more layers to train besides the default ones, e.g. Qwen3.5's DeltaNet: in_proj_qkv in_proj_z "
                        "out_proj (llama.cpp maps them)")
    t.add_argument("--limit", type=int, default=0, help="train on only this many examples (a quick trainability check)")
    t.add_argument("--format", choices=("json", "plain", "think", "auto"), default="json",
                   help="how steps are written (TRAIN_FORMAT): json as k4..q9-k7; plain/think in the template's own "
                        "words, think with the step's reasoning as live Studio thinks; auto: think where the step has "
                        "the model's own thought, plain where not (any model)")
    t.add_argument("--steps-per-lesson", type=int, default=0,
                   help="at most this many steps of one lesson as examples: first, last, missed, an even spread")
    t.add_argument("--max-examples", type=int, default=0,
                   help="at most this many lesson examples: steps the model missed first, then a spread of the rest")
    args = p.parse_args()
    return collect(args) if args.cmd == "collect" else train(args)


if __name__ == "__main__":
    sys.exit(main())
