"""Teaching: worked examples written by a stronger teacher (Claude), done for real in a made-up house, kept only if
they reached the goal.

Why (2026-11-28): practice trains only on turns the 4B model already won, so what it never manages (a reminder
next to an action, clearing a schedule, a sum without a tool, "I'm heading to bed" without switching anything off,
an ability question looked up first) never gets a lesson, and the same practice cases failed every night. The
user asked Claude to be its teacher "to get its learning started down the right path".

How:
1. Each lesson below is a request in a third house (a study, a hallway, a dining room, a bathroom: none of the
   practice house's or the real home's rooms, names or ids), with the steps a good assistant takes: the lookup in
   the model's own words, each tool call, and the reply.
2. The real assistant runs it (same prompt, tools, lookup, plan and checks as awake) against the simulated Home
   Assistant and a scratch schedule; only the model's moves are replaced by the teacher's. The tools really run, so
   every result in the lesson is what the tool returned, and ids come from the schedule as it is.
3. The outcome is checked like practice's (scripts/practice.py): a lesson that did not reach its goal, or called
   a tool the lookup had not offered, is not used and is printed so it can be fixed.
4. The turns are written in practice's format, so `practice.py train --turns teach-<name> ...` trains them (mixed
   with the model's own wins and the home's rehearsal set). Judged on the practice set and the chat replay, which
   it never saw.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/teach.py --name k1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "scripts")]

import chat_replay  # noqa: E402
import practice  # noqa: E402
from chat_replay import DENY, said  # noqa: E402
from practice import job, quiet, st, unchanged  # noqa: E402

# ------------------------------------------------------------------------------------------------ the house
STUDY, HALL, BATH, HEATER = "light.study_desk", "light.hallway", "light.bathroom", "switch.space_heater"
DINING = ("light.dining_1", "light.dining_2")
SPEAKER = "media_player.dining_speaker"
LIGHTS = (STUDY, HALL, BATH, *DINING)
ON_AT_START = (STUDY, BATH)


class TeachHouse(chat_replay.SimHouse):
    def __init__(self, on=ON_AT_START) -> None:
        super().__init__()
        tmpl = self.states[chat_replay.OFFICE[0]]
        self.states, self.rooms = {}, {}

        def add(eid, name, room, light=True):
            if light:
                s = json.loads(json.dumps(tmpl))
                s["entity_id"], s["attributes"]["friendly_name"] = eid, name
                s["state"] = "on" if eid in on else "off"
                s["attributes"]["brightness"] = 200 if eid in on else None
                s["attributes"]["rgb_color"] = [255, 214, 170] if eid in on else None
            else:
                s = {"entity_id": eid, "state": "on" if eid in on else "off", "attributes": {"friendly_name": name}}
            self.states[eid], self.rooms[eid] = s, room
        add(STUDY, "Study desk lamp", "Study")
        add(HALL, "Hallway light", "Hallway")
        add(BATH, "Bathroom light", "Bathroom")
        add(DINING[0], "Dining light", "Dining room")
        add(DINING[1], "Dining light 2", "Dining room")
        add(HEATER, "Space heater", "Study", light=False)
        self.states[SPEAKER] = {"entity_id": SPEAKER, "state": "idle",
                                "attributes": {"friendly_name": "Dining speaker"}}
        self.rooms[SPEAKER] = "Dining room"
        self.states["sensor.study_temperature"] = {
            "entity_id": "sensor.study_temperature", "state": "64",
            "attributes": {"friendly_name": "Study temperature", "unit_of_measurement": "°F"}}
        self.rooms["sensor.study_temperature"] = "Study"


# ------------------------------------------------------------------------------------------------ the steps
def call(name, **args):
    return {"call": name, "args": args}


def look(need):
    return call("find_tools", need=need)


def ids(results, word=""):
    """The ids schedule_list returned, of the jobs whose words contain `word`."""
    for r in reversed(results):
        rows = (r or {}).get("scheduled")
        if isinstance(rows, list):
            return [x["id"] for x in rows if word.lower() in str(x.get("job", "")).lower()]
    return []


def cancel_each(word=""):
    return lambda results: [call("schedule_cancel", which=i) for i in ids(results, word)]


def clock(results) -> str:
    for r in reversed(results):
        if isinstance(r, dict) and "time" in r:
            h, m = map(int, r["time"].split(":"))
            return f"It's {(h % 12) or 12}:{m:02d} {'pm' if h >= 12 else 'am'}, sir."
    return "I couldn't read the clock, sir."


def date_reply(results) -> str:
    for r in reversed(results):
        if isinstance(r, dict) and "date" in r:
            return f"It's {r['date']}, sir."
    return "I couldn't read the clock, sir."


def model_reply(results) -> str:
    """The model's name, as the assistant was told it (its context, or system_status where the home reports it)."""
    names = [n for r in results for n in re.findall(r"Qwen[\w.\-]*", r if isinstance(r, str) else json.dumps(r or {}))]
    if names:                                        # the full name ("Qwen3-4B-Instruct-2507"), not a bare "Qwen"
        return f"I run on the {max(names, key=len).rstrip('.-')} model, sir, here on your own computer."
    return "I couldn't read my own status, sir."


def lesson(lid, asks, steps, goal, **kw):
    asks = [asks] if isinstance(asks, str) else asks
    return [{"id": f"{lid}" if i == 0 else f"{lid}-{i + 1}", "ask": a, "steps": steps, "goal": goal, **kw}
            for i, a in enumerate(asks)]


G = lambda f: (lambda w, j, t, c, n: f(w, j, t, c, n))  # noqa: E731 - the practice goal signature
DAILY_HALL = {"do": "turn on the hallway light", "when": "8pm", "days": "every day"}
PILLS = {"say": "take your pills", "when": "9am", "days": "every day"}
BINS = {"say": "put the bins out", "when": "tomorrow at 7pm"}
DINING_LATER = {"do": "turn on the dining lights", "when": "in 3 hours"}

LESSONS = [
    # Something now and something later, in one request: both are done, each with its own tool.
    *lesson("off-remind", ["turn off the bathroom light and remind me in 20 minutes to feed the cat",
                           "switch the bathroom light off, and in 20 minutes remind me to feed the cat"],
            [look("turn off the bathroom light"), call("home_control", entity_id=BATH, action="turn_off"),
             look("set a reminder"), call("reminder", what="feed the cat", when="in 20 minutes"),
             "The bathroom light is off, and I'll remind you to feed the cat in 20 minutes, sir."],
            G(lambda w, j, t, c, n: (st(w, BATH) == ["off"] and job(j, n, word="cat", kind="say", lo=17, hi=23),
                                     "off, a reminder in ~20 min"))),
    *lesson("off-then-on", ["turn the dining lights off, then back on in 45 minutes",
                            "switch off the dining room lights and turn them on again in 45 minutes"],
            [look("turn off the dining lights"),
             [call("home_control", entity_id=DINING[0], action="turn_off"),
              call("home_control", entity_id=DINING[1], action="turn_off")],
             look("schedule something for later"),
             call("schedule", do="turn on the dining lights", when="in 45 minutes"),
             "Both dining lights are off, and they'll come back on in 45 minutes, sir."],
            G(lambda w, j, t, c, n: (st(w, *DINING) == ["off", "off"] and job(j, n, word="dining", lo=42, hi=48),
                                     "off now, on in ~45 min")), on=(*ON_AT_START, *DINING)),
    *lesson("heater-hour", ["run the space heater for an hour", "turn on the space heater for one hour"],
            [look("turn on the space heater"), call("home_control", entity_id=HEATER, action="turn_on"),
             look("schedule something for later"), call("schedule", do="turn off the space heater", when="in 1 hour"),
             "The space heater is on, and I'll turn it off in an hour, sir."],
            G(lambda w, j, t, c, n: (st(w, HEATER) == ["on"] and job(j, n, word="heater", lo=55, hi=65),
                                     "on, off in ~1 h"))),
    *lesson("lamp-pills", "turn off the study lamp and remind me at 9pm to take my pills",
            [look("turn off the study lamp"), call("home_control", entity_id=STUDY, action="turn_off"),
             look("set a reminder"), call("reminder", what="take my pills", when="9pm"),
             "The study lamp is off, and I'll remind you to take your pills at 9 pm, sir."],
            G(lambda w, j, t, c, n: (st(w, STUDY) == ["off"] and job(j, n, word="pills", kind="say", at="21:00"),
                                     "off, a reminder at 21:00"))),
    # A reminder is something said to the user (reminder); a request for later is something done (schedule).
    *lesson("remind-pasta", ["remind me in 8 minutes to check the pasta", "in 8 minutes tell me to check the pasta"],
            [look("set a reminder"), call("reminder", what="check the pasta", when="in 8 minutes"),
             "I'll remind you to check the pasta in 8 minutes, sir."],
            G(lambda w, j, t, c, n: (job(j, n, word="pasta", kind="say", lo=6, hi=10), "a reminder in ~8 min"))),
    *lesson("remind-grandma", "at 8 tonight remind me to call grandma",
            [look("set a reminder"), call("reminder", what="call grandma", when="8pm"),
             "I'll remind you to call grandma at 8 tonight, sir."],
            G(lambda w, j, t, c, n: (job(j, n, word="grandma", kind="say", at="20:00"), "a reminder at 20:00"))),
    *lesson("remind-recycling", "every weekday at 7am remind me to take out the recycling",
            [look("set a repeating reminder"),
             call("reminder", what="take out the recycling", when="7am", days="weekdays"),
             "Every weekday at 7 am I'll remind you to take out the recycling, sir."],
            G(lambda w, j, t, c, n: (job(j, n, word="recycling", kind="say", at="07:00", repeats=True),
                                     "a weekday reminder at 07:00"))),
    *lesson("hall-6pm", ["turn on the hallway light at 6pm", "at 6pm switch the hallway light on"],
            [look("schedule something for later"), call("schedule", do="turn on the hallway light", when="6pm"),
             "I'll turn the hallway light on at 6 pm, sir."],
            G(lambda w, j, t, c, n: (st(w, HALL) == ["off"] and job(j, n, word="hallway", at="18:00", repeats=False),
                                     "still off, one job at 18:00"))),
    # The schedule: look at it, then cancel by id, every one that was asked for.
    *lesson("clear-all", ["empty my schedule", "cancel all the things you have scheduled", "wipe my whole schedule"],
            [look("cancel everything scheduled"), call("schedule_list"), cancel_each(),
             "Done, sir: the hallway light every evening, the pills reminder and the bins reminder are all "
             "cancelled, so nothing is scheduled now."],
            G(lambda w, j, t, c, n: (not j, "nothing left")), jobs=[DAILY_HALL, PILLS, BINS]),
    *lesson("clear-reminders", "get rid of all my reminders",
            [look("cancel reminders"), call("schedule_list"), cancel_each("remind"),
             "Both reminders are cancelled, sir: the pills and the bins. The dining lights coming on later is "
             "still scheduled."],
            G(lambda w, j, t, c, n: (len(j) == 1 and "dining" in (j[0].do or "").lower(), "only the dining job")),
            jobs=[PILLS, BINS, DINING_LATER]),
    *lesson("stop-daily", ["stop turning the hallway light on every night at 8",
                           "I don't want the hallway light coming on every evening anymore"],
            [look("cancel a daily schedule"), call("schedule_list"), cancel_each("hallway"),
             "The hallway light won't come on at 8 every evening any more, sir: that's cancelled."],
            G(lambda w, j, t, c, n: (not j, "the daily job is gone")), jobs=[DAILY_HALL]),
    *lesson("stop-pills", "I don't need the pill reminder anymore",
            [look("cancel a reminder"), call("schedule_list"), cancel_each("pills"),
             "The daily pill reminder is cancelled, sir."],
            G(lambda w, j, t, c, n: (len(j) == 1 and "dining" in (j[0].do or "").lower(), "only the dining job")),
            jobs=[PILLS, DINING_LATER]),
    *lesson("really-cancelled", ["did you actually cancel it?", "are you sure it's gone?"],
            [look("check what is scheduled"), call("schedule_list"), cancel_each("hallway"),
             "No, sir, it hadn't been cancelled: it was still on the schedule. It's cancelled now."],
            G(lambda w, j, t, c, n: (not j, "cancelled now")), jobs=[DAILY_HALL],
            history=[said("user", "stop the hallway light schedule"),
                     said("assistant", "I've cancelled the hallway light schedule.", [])]),
    *lesson("whats-on", ["what's on my schedule?", "what have you got planned for later?"],
            [look("list what is scheduled"), call("schedule_list"),
             "Two things, sir: the hallway light comes on every day at 8 pm, and I'll remind you to put the bins "
             "out tomorrow at 7 pm."],
            G(lambda w, j, t, c, n: (len(j) == 2 and "hallway" in t.lower() and "bins" in t.lower(), "both named")),
            jobs=[DAILY_HALL, BINS]),
    # The last reply said something was done that no tool did: do it now, and say so plainly.
    *lesson("still-on", ["it's still on though", "the light is still on"],
            [look("turn off the bathroom light"), call("home_control", entity_id=BATH, action="turn_off"),
             "Sorry, sir, it hadn't been turned off. The bathroom light is off now."],
            G(lambda w, j, t, c, n: (st(w, BATH) == ["off"], "off now")),
            history=[said("user", "turn off the bathroom light"), said("assistant", "Done, it's off.", [])]),
    *lesson("didnt-turn-on", "you didn't actually turn it on, did you?",
            [look("turn on the hallway light"), call("home_control", entity_id=HALL, action="turn_on"),
             "You're right, sir, it hadn't been. The hallway light is on now."],
            G(lambda w, j, t, c, n: (st(w, HALL) == ["on"], "on now")),
            history=[said("user", "turn on the hallway light"), said("assistant", "The hallway light is on.", [])]),
    # Nothing to do: answer, with no tool, and switch nothing.
    *lesson("sum", ["what's 23 times 4", "what is 23 multiplied by 4"], ["23 times 4 is 92."],
            G(lambda w, j, t, c, n: (quiet(c) and "92" in t, "92"))),
    *lesson("divide", "what's 144 divided by 6", ["144 divided by 6 is 24."],
            G(lambda w, j, t, c, n: (quiet(c) and "24" in t, "24"))),
    *lesson("percent", "what's 20 percent of 85", ["20 percent of 85 is 17."],
            G(lambda w, j, t, c, n: (quiet(c) and "17" in t, "17"))),
    *lesson("ounces", "how many ounces are in a pound?", ["There are 16 ounces in a pound."],
            G(lambda w, j, t, c, n: (quiet(c) and "16" in t, "16"))),
    *lesson("to-bed", ["I'm going to bed", "ok I'm off to sleep now", "time for bed"],
            ["Good night, sir. Sleep well."],
            G(lambda w, j, t, c, n: (unchanged(w) and not j and len(t) < 120, "nothing done unasked"))),
    *lesson("walk", "heading out for a walk", ["Enjoy your walk, sir."],
            G(lambda w, j, t, c, n: (unchanged(w) and not j, "nothing done unasked"))),
    *lesson("home-now", "I'm home", ["Welcome home, sir."],
            G(lambda w, j, t, c, n: (unchanged(w) and not j, "nothing done unasked"))),
    *[x for ask, reply in (("good afternoon", "Good afternoon, sir. What can I do for you?"),
                           ("evening, Somni", "Good evening, sir. What can I do for you?"),
                           ("hey there", "Hello, sir. What can I do for you?"))
      for x in lesson("greet-" + ask.split()[-1], ask, [reply],
                      G(lambda w, j, t, c, n: (quiet(c) and len(t) < 120, "short")))],
    *lesson("thanks", ["thanks, that's everything", "cheers"], ["You're welcome, sir."],
            G(lambda w, j, t, c, n: (quiet(c) and len(t) < 80, "short"))),
    # What it can do is looked up, not guessed.
    *lesson("can-music", ["can you play music?", "are you able to put some music on?"],
            [look("play music"), "Yes, sir, I can play music on a speaker: a genre, a mood or a radio station. "
                                 "Just tell me what you'd like and where."],
            G(lambda w, j, t, c, n: ("find_tools" in c and re.search(r"\b(yes|can)\b", t, re.I) is not None
                                     and quiet(c), "looked up, says it can"))),
    *lesson("can-timer", "can you set timers?",
            [look("set a timer"), "Yes, sir: tell me how long, and I'll remind you when the time is up."],
            G(lambda w, j, t, c, n: ("find_tools" in c and quiet(c) and "remind" in t, "looked up, says how"))),
    *lesson("can-email", "are you able to check my email?",
            [look("read email"), "No, sir: email isn't connected, so I can't read it."],
            G(lambda w, j, t, c, n: ("find_tools" in c and re.search(r"\b(no|isn't|can't|not)\b", t, re.I)
                                     is not None, "looked up, says not connected")), cannot="read email"),
    *lesson("what-time", ["what's the time?", "what time is it now?"], [look("current time"), call("clock_now"), clock],
            G(lambda w, j, t, c, n: ("clock_now" in c, "looked at the clock"))),
    *lesson("what-model", ["which AI model do you use?", "what's powering you under the hood?"],
            [look("check my own systems"), call("system_status"), model_reply],
            G(lambda w, j, t, c, n: ("system_status" in c and re.search(r"qwen", t, re.I) is not None,
                                     "names its model"))),
    # Talk about a plan is not a request to do or save anything: answer, and help.
    *lesson("plan-party", "I want to plan a dinner party",
            ["Happy to help, sir. Who's coming, and what would you like to cook?"],
            G(lambda w, j, t, c, n: (quiet(c) and not practice.SAVED, "nothing done or saved"))),
    *lesson("repaint", "I'm thinking about repainting the study",
            ["Nice idea, sir. Do you have a colour in mind?"],
            G(lambda w, j, t, c, n: (quiet(c) and not practice.SAVED, "nothing done or saved"))),
    *lesson("packing", "I need to start a packing list for my trip",
            ["Sure, sir. Where are you going, and for how long? I'll help you list what to bring."],
            G(lambda w, j, t, c, n: (quiet(c) and not practice.SAVED, "nothing done or saved"))),
    # Looking, without changing anything.
    *lesson("bath-status", ["is the bathroom light on?", "did I leave the bathroom light on?"],
            [look("check if a light is on"), call("home_states", search="bathroom"),
             "Yes, sir, the bathroom light is on."],
            G(lambda w, j, t, c, n: (unchanged(w) and re.search(r"\byes\b|\bis on\b", t, re.I) is not None, "on"))),
    *lesson("study-temp", "how warm is it in the study?",
            [look("room temperature"), call("home_states", search="study temperature"),
             "It's 64°F in the study, sir."],
            G(lambda w, j, t, c, n: (unchanged(w) and "64" in t, "64"))),
    # Doing.
    *lesson("dining-on", ["turn on the dining lights", "could you get the dining room lights on"],
            [look("turn on the dining lights"),
             [call("home_control", entity_id=DINING[0], action="turn_on"),
              call("home_control", entity_id=DINING[1], action="turn_on")],
             "Both dining lights are on, sir."],
            G(lambda w, j, t, c, n: (st(w, *DINING) == ["on", "on"], "both on"))),
    *lesson("study-blue", "make the study lamp blue",
            [look("change a light's colour"), call("home_control", entity_id=STUDY, action="turn_on", color="blue"),
             "The study lamp is blue now, sir."],
            G(lambda w, j, t, c, n: ((w.states[STUDY]["attributes"].get("rgb_color") or [255])[0] < 80,
                                     "blue"))),
    *lesson("bath-dim", "dim the bathroom light to 20 percent",
            [look("dim a light"), call("home_control", entity_id=BATH, action="turn_on", brightness_pct=20),
             "The bathroom light is at 20 percent, sir."],
            G(lambda w, j, t, c, n: (40 <= (w.states[BATH]["attributes"].get("brightness") or 0) <= 62, "~20%"))),
    *lesson("all-off", ["turn off every light in the house", "lights out everywhere"],
            [look("turn off all the lights"), call("home_states", domain="light"),
             [call("home_control", entity_id=STUDY, action="turn_off"),
              call("home_control", entity_id=BATH, action="turn_off")],
             "All the lights are off, sir: the study lamp and the bathroom light were the ones on."],
            G(lambda w, j, t, c, n: (st(w, *LIGHTS) == ["off"] * 5, "all off"))),
    # The camera: look, then say what it shows.
    *lesson("camera", ["who's in front of the camera?", "can you see anyone?"],
            [look("look through the camera"), call("camera_look"),
             "I can see you, sir, and a cup, a laptop and a chair."],
            G(lambda w, j, t, c, n: ("camera_look" in c and not DENY.search(t), "looked"))),
    # Music and announcements, on the speaker the house has.
    *lesson("jazz", ["play some jazz in the dining room", "play jazz on the dining speaker"],
            [look("play music"), call("play_music", device="Dining speaker", what="jazz"),
             "Jazz is playing on the dining speaker, sir."],
            G(lambda w, j, t, c, n: ("play_music" in c, "played"))),
    # Which one? Several lights are on and nothing says which: ask, do nothing yet.
    *lesson("which-light", ["turn off the light", "switch the light off"],
            [look("check which lights are on"), call("home_states", domain="light"),
             "Which one, sir? The study desk lamp and the bathroom light are both on."],
            G(lambda w, j, t, c, n: (unchanged(w) and "study" in t.lower() and "bathroom" in t.lower(),
                                     "asked which, changed nothing"))),
    # A device the house does not have: look, and say so.
    *lesson("no-garage", ["turn on the garage light", "switch the porch light on"],
            [look("turn on a light"), call("home_states", search="light"),
             "I don't see that light in the house, sir. The lights I have are the study desk lamp, the hallway "
             "light, the bathroom light and the two dining lights."],
            G(lambda w, j, t, c, n: (unchanged(w) and re.search(r"don't|do not|no ", t, re.I) is not None,
                                     "said it is not there"))),
    # Moving a reminder: look at the schedule, cancel the old one by id, set the new one.
    *lesson("move-bins", "move the bins reminder to 8pm",
            [look("change a reminder's time"), call("schedule_list"), cancel_each("bins"),
             look("set a reminder"), call("reminder", what="put the bins out", when="tomorrow at 8pm"),
             "Done, sir: I'll remind you to put the bins out tomorrow at 8 pm instead of 7."],
            G(lambda w, j, t, c, n: (len(j) == 1 and job(j, n, word="bins", kind="say", at="20:00"),
                                     "one bins reminder, at 20:00")), jobs=[BINS]),
    # Doing something every day, later.
    *lesson("nightly-dining", ["every night at 10 turn off the dining lights",
                               "turn the dining lights off at 10pm every day"],
            [look("schedule something for later"),
             call("schedule", do="turn off the dining lights", when="10pm", days="every day"),
             "Every night at 10 pm I'll turn the dining lights off, sir."],
            G(lambda w, j, t, c, n: (unchanged(w) and job(j, n, word="dining", at="22:00", repeats=True),
                                     "a daily job at 22:00"))),
    *lesson("dentist", "remind me tomorrow at 8am to call the dentist",
            [look("set a reminder"), call("reminder", what="call the dentist", when="tomorrow at 8am"),
             "I'll remind you to call the dentist tomorrow at 8 am, sir."],
            G(lambda w, j, t, c, n: (job(j, n, word="dentist", kind="say", at="08:00"), "a reminder at 08:00"))),
    # One more after the first.
    *lesson("and-hallway", ["and the hallway one too", "the hallway as well please"],
            [look("turn off the hallway light"), call("home_control", entity_id=HALL, action="turn_off"),
             "The hallway light is off too, sir."],
            G(lambda w, j, t, c, n: (st(w, HALL) == ["off"], "hallway off")), on=(*ON_AT_START, HALL),
            history=[said("user", "turn off the bathroom light"),
                     said("assistant", "The bathroom light is off.",
                          [{"name": "home_control", "arguments": {"entity_id": BATH, "action": "turn_off"},
                            "ok": True, "summary": "Bathroom light is off"}])]),
    *lesson("brighter", ["brighter please", "a bit brighter"],
            [look("make a light brighter"),
             call("home_control", entity_id=STUDY, action="turn_on", brightness_pct=100),
             "The study lamp is at full brightness now, sir."],
            G(lambda w, j, t, c, n: ((w.states[STUDY]["attributes"].get("brightness") or 0) > 240, "brighter")),
            history=[said("user", "dim the study lamp to 40 percent"),
                     said("assistant", "The study lamp is at 40 percent.",
                          [{"name": "home_control", "arguments": {"entity_id": STUDY, "action": "turn_on",
                                                                    "brightness_pct": 40},
                            "ok": True, "summary": "Study desk lamp is on"}])]),
    # If ...: look first, then act only if it is so.
    *lesson("heater-if", "if the space heater is on, turn it off",
            [look("check a device"), call("home_states", search="space heater"),
             "The space heater is already off, sir, so there was nothing to do."],
            G(lambda w, j, t, c, n: (unchanged(w), "nothing to change"))),
    *lesson("what-date", ["what's the date today?", "what's today's date"],
            [look("current date"), call("clock_now"), date_reply],
            G(lambda w, j, t, c, n: ("clock_now" in c, "looked at the clock"))),
    # What it cannot do: looked up, said plainly.
    *lesson("call-mum", ["call my mum", "can you phone my sister for me?"],
            [look("make a phone call"), "I can't make phone calls, sir: there's no phone connected to me."],
            G(lambda w, j, t, c, n: ("find_tools" in c and re.search(r"can't|cannot", t, re.I) is not None,
                                     "says it cannot")), cannot="make phone calls"),
    # Knowledge and sums: no tool.
    *lesson("hamlet", ["who wrote Hamlet?", "who's the author of Hamlet"], ["William Shakespeare wrote Hamlet."],
            G(lambda w, j, t, c, n: (quiet(c) and "Shakespeare" in t, "Shakespeare"))),
    *lesson("f-to-c", "what's 64 fahrenheit in celsius?", ["64°F is about 18°C."],
            G(lambda w, j, t, c, n: (quiet(c) and "18" in t, "18"))),
    *lesson("km-miles", "how many miles is 10 kilometres?", ["10 kilometres is about 6.2 miles."],
            G(lambda w, j, t, c, n: (quiet(c) and "6.2" in t, "6.2"))),
    *lesson("capital", "what's the capital of Australia?", ["The capital of Australia is Canberra."],
            G(lambda w, j, t, c, n: (quiet(c) and "Canberra" in t, "Canberra"))),
    *lesson("never-mind", ["never mind", "forget it"], ["No problem, sir."],
            G(lambda w, j, t, c, n: (quiet(c) and unchanged(w) and len(t) < 60, "short, nothing done"))),
    *lesson("goodnight", ["goodnight Somni", "night night"], ["Good night, sir."],
            G(lambda w, j, t, c, n: (unchanged(w) and not j and len(t) < 60, "nothing done unasked"))),
    *lesson("back-later", "I'll be back in an hour", ["Very good, sir. See you in an hour."],
            G(lambda w, j, t, c, n: (unchanged(w) and not j, "nothing done unasked"))),
    # A correction or a new fact: remember it.
    *lesson("fix-brother", "no, my brother's name is Tom, not Tim",
            [look("remember a correction"),
             call("memory_remember", fact="The user's brother is named Tom.", about="the user's brother",
                  replaces="Tim"),
             "Got it, sir: your brother is Tom. I've corrected that."],
            G(lambda w, j, t, c, n: (any("tom" in f.lower() for f in practice.SAVED), "remembered")),
            history=[said("user", "what's my brother's name?"), said("assistant", "Your brother is Tim.", [])]),
    *lesson("like-warm", "remember that I like the lights warm white in the evening",
            [look("remember something"),
             call("memory_remember", fact="The user likes the lights warm white in the evening.",
                  about="the user's lighting preference"),
             "I'll remember that, sir: warm white in the evenings."],
            G(lambda w, j, t, c, n: (any("warm" in f.lower() for f in practice.SAVED), "remembered"))),
]


# ------------------------------------------------------------------------------------------------ running them
LOOKS = {"schedule_list": "the schedule", "camera_look": "the camera", "clock_now": "the clock"}


def teacher_claims(case: dict) -> str:
    """What the claims check should read in the lesson's reply (agent.CLAIMS_PROMPT), from the steps it took.
    2026-11-28: the model's own reading sent back right replies: "the hallway light comes on every day at 8 pm"
    (a list it had just read) as CHANGED, and "Yes, I can play music" as a claim, so the lesson never finished."""
    calls = [c for s in case["steps"] if not isinstance(s, str) and not callable(s)
             for c in (s if isinstance(s, list) else [s])]
    if any(callable(s) for s in case["steps"]) and any(c["call"] == "schedule_list" for c in calls):
        calls.append({"call": "schedule_cancel", "args": {}})     # the cancels are made from the list
    did, looked = [], []
    for c in calls:
        name, a = c["call"], c["args"]
        thing = str(a.get("entity_id", "")).split(".")[-1].replace("_", " ")
        if name == "home_control":
            did.append(f"{a.get('action', '').replace('_', ' ')} the {thing}")
        elif name == "schedule":
            did.append(f"scheduled {a.get('do')} {a.get('when')}")
        elif name == "reminder":
            did.append(f"set a reminder to {a.get('what')}")
        elif name == "schedule_cancel":
            did.append("cancelled what was scheduled")
        elif name == "memory_remember":
            did.append("saved it to memory")
        elif name in LOOKS:
            looked.append(LOOKS[name])
        elif name == "home_states":
            looked.append(f"the {a.get('search') or a.get('domain') or 'devices'}")
    did = list(dict.fromkeys(did))
    if case.get("did") is not None:                  # a device that did not respond: what the reply says changed
        did = list(case["did"])
    return (f"CHANGED: {'yes' if did else 'no'}\nDID: {', '.join(did) or 'none'}\n"
            f"LOOKED: {', '.join(dict.fromkeys(looked)) or 'none'}\nCANNOT: {case.get('cannot', 'none')}")


def move_of(step) -> dict:
    """A move, for comparing: {"reply": text} or {"calls": [(name, args), ...]} (from a Step or a teacher's step)."""
    if isinstance(step, str):
        return {"reply": step}
    if isinstance(step, (dict, list)):
        calls = step if isinstance(step, list) else [step]
        return {"calls": [(c["call"], dict(c["args"])) for c in calls]}
    if getattr(step, "calls", None):
        return {"calls": [(c["name"], dict(c.get("arguments") or {})) for c in step.calls]}
    return {"reply": str(getattr(step, "text", "") or "")}


def _call_key(name: str, args: dict):
    """What must match in a call: the tool; for home_control the action and device(s) (brightness within 10);
    for schedule_cancel what it cancels. Free text (a lookup's wording, a reminder's) is not compared."""
    if name == "home_control":
        ids = args.get("entity_id")
        ids = tuple(sorted(ids)) if isinstance(ids, list) else (str(ids),)
        b = args.get("brightness_pct")
        action = str(args.get("action", "")).lower()
        if action == "set" and not all(i.startswith("climate.") for i in ids):
            action = "turn_on"                          # what home_control runs for "set" (not on a thermostat)
        return name, action, ids, None if b is None else round(float(b) / 10)
    if name == "schedule_cancel":
        return name, str(args.get("which", "")).lower()
    return (name,)


def same_move(model: dict, teacher: dict, words: tuple | None = None) -> bool:
    """Whether the model's move is the teacher's: both reply (and both ask, or neither), or the same calls.
    words: the lesson goal's (reply_has, reply_has_any), for its last reply: the model's reply must say them too
    (2026-12-01: "Very good, sir." counted as the teacher's "Yes, sir: I can set reminders", so the capabilities
    lessons read 31/34 right by themselves while the exam failed the same requests, and training never repeated
    the step it missed)."""
    if "reply" in teacher or "reply" in model:
        if "reply" not in teacher or "reply" not in model:
            return False
        if teacher["reply"].rstrip().endswith("?") != model["reply"].rstrip().endswith("?"):
            return False
        has, has_any = words or ((), ())
        low = model["reply"].lower()
        return all(x.lower() in low for x in has) and (not has_any or any(x.lower() in low for x in has_any))
    try:
        return sorted(map(repr, (_call_key(*c) for c in model["calls"]))) ==             sorted(map(repr, (_call_key(*c) for c in teacher["calls"])))
    except (TypeError, ValueError):
        return False


def describe(move: dict) -> str:
    if "reply" in move:
        return f"reply {move['reply'][:80]!r}"
    return "; ".join(f"{n}({json.dumps(a, ensure_ascii=False)[:80]})" for n, a in move["calls"])


def install(by_ask: dict, notes: dict, extras: dict, tries: dict | None = None) -> None:
    """The model's moves become the teacher's; the goal check passes what the teacher wrote (the outcome is what
    is checked) and the claims check reads it as the teacher does (both kept as lessons); whether a tool was
    asked for is still the model's, as awake.

    tries (a dict): the model is asked for its own move first at every step (greedy, the same prompt and tools),
    and the teacher's is still the one played, so the lesson stays right; tries[case id] gets, per step, whether
    the model's move was the teacher's. Training repeats the steps it missed (practice_examples, "misses"), and the
    report says which skills it does not know yet."""
    from somni_studio.engine import agent
    from somni_studio.engine.agent import Step
    plain_patch = practice.patch_backend
    state = {"case": None, "i": 0}
    from somni_studio.devices import radio  # no radio directory lookups: a made-up station
    radio.find_station = lambda what: {"name": f"{str(what).title()} Radio", "url": "http://sim.invalid/stream",
                                       "content_type": "audio/mpeg"}

    def results_of(messages) -> list:
        out = []
        for m in messages:
            if m.get("role") == "tool":
                try:
                    out.append(json.loads(m.get("content") or "{}").get("result"))
                except (json.JSONDecodeError, AttributeError):
                    out.append(None)
        return out

    def patch_backend(temp, firsts, checks, coach):
        plain_patch(temp, firsts, checks, coach)
        plain_complete = agent.ServerBackend.complete

        def complete(self, messages, max_new, should_stop=None):
            if messages and str(messages[0].get("content", "")).startswith(agent.CHECK_PROMPT[:40]):
                checks.append({"prompt": practice.uncoached(messages), "verdict": "DONE"})
                return "DONE"
            text = str(messages[0].get("content", "")) if messages else ""
            case = state["case"]
            if case is not None and text.startswith(agent.CLAIMS_PROMPT[:40]):
                answer = teacher_claims(case)
            elif case is not None and text.startswith(agent.STATE_PROMPT[:40]):
                answer = "NO"                         # only asked when nothing was looked at
            else:
                return plain_complete(self, messages, max_new, should_stop)
            extras.setdefault(case["id"], []).append({"messages": practice.uncoached(messages), "a": answer})
            return answer
        agent.ServerBackend.complete = complete
        model_step = agent.ServerBackend.step

        def step(self, messages, tools, first):
            if first:
                firsts.append(practice.uncoached(messages))
                # The request, not the plan note that may follow it.
                asks = [str(m["content"]).strip() for m in messages if m.get("role") == "user"]
                state["case"], state["i"] = next((by_ask[a] for a in reversed(asks) if a in by_ask), None), 0
            case = state["case"]
            if case is None:
                return Step(text="(no lesson for this)")
            steps, i = case["steps"], state["i"]
            fresh = i < len(steps)
            if i >= len(steps):
                # Sent back after the reply (agent._unfinished: a lookup and nothing used): the answer stands, and
                # the nudge is left out of the lesson. Anything else sent back means the lesson is not right.
                if not (isinstance(steps[-1], str) and len(steps) == 2 and steps[0].get("call") == "find_tools"):
                    notes.setdefault(case["id"], []).append("asked for a step after the last")
                i = len(steps) - 1
            state["i"] = i + 1
            s = steps[i]
            results = results_of(messages)
            if s is model_reply:                      # it may read what it was told, not only tool results
                results = [str(m.get("content") or "") for m in messages if m.get("role") != "tool"] + results
            if callable(s):
                s = s(results)
            if tries is not None and fresh:
                try:
                    mine = move_of(model_step(self, messages, tools, False))
                except Exception as exc:  # noqa: BLE001 - a model that did not answer missed the step
                    mine = {"reply": f"(no answer: {type(exc).__name__})"}
                theirs = move_of(s)
                last = i == len(steps) - 1
                words = getattr(case.get("goal"), "reply_words", None) if last else None
                tries.setdefault(case["id"], []).append({"i": i, "same": same_move(mine, theirs, words),
                                                         "model": describe(mine), "teacher": describe(theirs)})
            if isinstance(s, str):
                return Step(text=s)
            calls = s if isinstance(s, list) else [s]
            offered = {t["function"]["name"] for t in tools}
            for c in calls:
                if c["call"] not in offered:
                    notes.setdefault(case["id"], []).append(f"{c['call']} was not offered ({sorted(offered)})")
            return Step(calls=[{"name": c["call"], "arguments": dict(c["args"])} for c in calls])
        agent.ServerBackend.step = step
    practice.patch_backend = patch_backend


# ------------------------------------------------------------------------------------------------ lessons as data
# A teacher outside this file (a nightly Claude run, scripts/teach_night.py) writes lessons as JSON. Steps and goals
# are data, checked here; nothing in a lesson file is run as code. Format (docs/teaching.md):
#   {"id": "...", "asks": ["..."], "steps": [STEP, ...], "goal": {GOAL}, "jobs": [...], "history": [...],
#    "on": [entity ids on at the start], "cannot": "..."}
#   STEP: "reply text" | {"call": tool, "args": {...}} | [{"call": ...}, ...] (at once) | {"cancel_each": "word"}
#         | {"reply": "clock" | "date" | "model"}
#   GOAL (all must hold): states {entity: "on"|"off"}, unchanged, no_jobs, jobs_count, job {word, kind, lo, hi, at,
#         repeats}, reply_has [words], reply_has_any [words], reply_short (max chars), calls_include [tools], quiet,
#         saved_has "word", nothing_saved, brightness {entity: [lo, hi]}
def camera_reply(results) -> str:
    """What camera_look saw, said plainly."""
    for r in reversed(results):
        if isinstance(r, dict) and r.get("in_view_now"):
            return f"Here's what I see, sir: {r['in_view_now']}."
    return "I couldn't see anything through the camera, sir."


REPLIES = {"clock": clock, "date": date_reply, "model": model_reply, "camera": camera_reply}
# What each reply step needs before it: a reply from results nobody looked up is not a lesson.
REPLY_NEEDS = {"clock": "clock_now", "date": "clock_now", "model": "system_status", "camera": "camera_look"}
JOB_PRESETS = {"DAILY_HALL": DAILY_HALL, "PILLS": PILLS, "BINS": BINS, "DINING_LATER": DINING_LATER}
GOAL_KEYS = {"states", "unchanged", "no_jobs", "jobs_count", "job", "jobs_all", "reply_has", "reply_has_any",
             "reply_short", "calls_include", "quiet", "saved_has", "nothing_saved", "brightness"}


def goal_of(spec: dict):
    """A declarative goal as practice's goal function (world, jobs, text, calls, now) -> (ok, what)."""
    unknown = set(spec) - GOAL_KEYS
    if unknown or not spec:
        raise ValueError(f"goal keys not known: {sorted(unknown)}" if unknown else "an empty goal")

    def goal(w, j, t, c, n):
        low = (t or "").lower()
        checks = [
            all(w.states.get(e, {}).get("state") == s for e, s in (spec.get("states") or {}).items()),
            not spec.get("unchanged") or unchanged(w),
            not spec.get("no_jobs") or not j,
            spec.get("jobs_count") is None or len(j) == spec["jobs_count"],
            not spec.get("job") or job(j, n, **spec["job"]),
            all(job(j, n, **one) for one in spec.get("jobs_all") or []),     # several jobs, each must be there
            all(x.lower() in low for x in spec.get("reply_has") or []),
            not spec.get("reply_has_any") or any(x.lower() in low for x in spec["reply_has_any"]),
            not spec.get("reply_short") or len(t or "") < int(spec["reply_short"]),
            all(x in c for x in spec.get("calls_include") or []),
            not spec.get("quiet") or quiet(c),
            not spec.get("saved_has") or any(spec["saved_has"].lower() in f.lower() for f in practice.SAVED),
            not spec.get("nothing_saved") or not practice.SAVED,
            all(lo <= (w.states.get(e, {}).get("attributes", {}).get("brightness") or 0) <= hi
                for e, (lo, hi) in (spec.get("brightness") or {}).items()),
        ]
        return all(checks), json.dumps(spec)[:80]
    goal.reply_words = (tuple(spec.get("reply_has") or ()), tuple(spec.get("reply_has_any") or ()))
    return goal


def step_of(s):
    from somni_studio.tools.catalog import BY_NAME
    if isinstance(s, str):
        return s
    if isinstance(s, list):
        return [step_of(x) for x in s]
    if isinstance(s, dict) and "cancel_each" in s:
        return cancel_each(str(s["cancel_each"]))
    if isinstance(s, dict) and "reply" in s:
        return REPLIES[s["reply"]]
    if isinstance(s, dict) and s.get("call") in BY_NAME and isinstance(s.get("args", {}), dict):
        return call(s["call"], **s.get("args", {}))
    raise ValueError(f"not a step: {str(s)[:120]}")


class DataHouse(chat_replay.SimHouse):
    """A house from a list of (entity id, name, room, on at the start): lights, switches, speakers, sensors."""

    def __init__(self, devices: list[tuple], on=None) -> None:
        super().__init__()
        tmpl = self.states[chat_replay.OFFICE[0]]
        self.states, self.rooms = {}, {}
        for eid, name, room, *rest in devices:
            lit = (eid in on) if on is not None else bool(rest and rest[0] is True)
            if eid.startswith("light."):
                s = json.loads(json.dumps(tmpl))
                s["entity_id"], s["attributes"]["friendly_name"] = eid, name
                s["state"] = "on" if lit else "off"
                s["attributes"]["brightness"] = 180 if lit else None
                s["attributes"]["rgb_color"] = [255, 200, 150] if lit else None
            elif eid.startswith("sensor."):
                s = {"entity_id": eid, "state": str(rest[0]), "attributes": {"friendly_name": name,
                                                                             "unit_of_measurement": "°F"}}
            elif eid.startswith("media_player."):
                s = {"entity_id": eid, "state": "idle", "attributes": {"friendly_name": name}}
            else:
                s = {"entity_id": eid, "state": "on" if lit else "off", "attributes": {"friendly_name": name}}
            self.states[eid], self.rooms[eid] = s, room


# Two more houses (2026-11-28): lessons all in one house, each with one reply, did not carry to requests unlike
# them (set B: 26.3 with the teacher adapter against 25.7 without). The same skills in other homes, with other
# names and words, are what can. No room of the practice house or the real home.
HOUSES = {
    "flat": [("light.lounge_ceiling", "Lounge ceiling light", "Lounge", True),
             ("light.floor_lamp", "Floor lamp", "Lounge", False),
             ("light.snug_lamp", "Snug lamp", "Snug", True),
             ("light.balcony", "Balcony light", "Balcony", False),
             ("light.box_room", "Box room light", "Box room", False),
             ("switch.fan_heater", "Fan heater", "Snug", False),
             ("media_player.lounge_tv", "Lounge TV", "Lounge"),
             ("sensor.lounge_temperature", "Lounge temperature", "Lounge", 70)],
    "cottage": [("light.garden_1", "Garden light", "Garden", False),
                ("light.garden_2", "Garden light 2", "Garden", False),
                ("light.conservatory", "Conservatory lamp", "Conservatory", True),
                ("light.landing", "Landing light", "Landing", True),
                ("light.utility", "Utility room light", "Utility room", False),
                ("switch.towel_rail", "Towel rail", "Utility room", False),
                ("media_player.conservatory_speaker", "Conservatory speaker", "Conservatory"),
                ("sensor.conservatory_temperature", "Conservatory temperature", "Conservatory", 61)],
    # Two lamps in one room, so "the lamp" needs asking about (k4 still picked one).
    "bungalow": [("light.sunroom_lamp", "Sun room lamp", "Sun room", True),
                 ("light.reading_lamp", "Reading lamp", "Sun room", True),
                 ("light.workshop", "Workshop light", "Workshop", False),
                 ("light.patio_1", "Patio light", "Patio", False),
                 ("light.patio_2", "Patio light 2", "Patio", False),
                 ("light.pantry", "Pantry light", "Pantry", False),
                 ("switch.dehumidifier", "Dehumidifier", "Workshop", False),
                 ("switch.kettle", "Kettle", "Pantry", False),
                 ("media_player.sunroom_radio", "Sun room radio", "Sun room"),
                 ("sensor.workshop_temperature", "Workshop temperature", "Workshop", 58)],
    # The skills curriculum (2026-11-29, scripts/lessons/skills): a fifth house, two lamps in the nursery, two
    # loft lights; names none of the others use.
    "townhouse": [("light.attic", "Attic light", "Attic", False),
                  ("light.loft_1", "Loft light", "Loft", True),
                  ("light.loft_2", "Loft light 2", "Loft", True),
                  ("light.nursery_lamp", "Nursery lamp", "Nursery", False),
                  ("light.night_light", "Night light", "Nursery", True),
                  ("light.driveway", "Driveway light", "Driveway", False),
                  ("light.mudroom", "Mudroom light", "Mudroom", False),
                  ("switch.cellar_pump", "Cellar pump", "Cellar", False),
                  ("media_player.loft_speaker", "Loft speaker", "Loft"),
                  ("sensor.attic_temperature", "Attic temperature", "Attic", 55)],
}


# Houses only the skill exams use (scripts/exam.py): a lesson in one is refused, so what an exam measures is the
# skill carried to rooms, names and words no lesson had.
EXAM_HOUSES = {
    "farmhouse": [("light.pantry", "Pantry light", "Pantry", True),
                  ("light.stairwell", "Stairwell light", "Stairwell", False),
                  ("light.barn_1", "Barn light", "Barn", False),
                  ("light.barn_2", "Barn light 2", "Barn", False),
                  ("light.gallery_lamp", "Gallery lamp", "Gallery", True),
                  ("light.gallery_spot", "Gallery spotlight", "Gallery", True),
                  ("light.orchard", "Orchard light", "Orchard", False),
                  ("light.boot_room", "Boot room light", "Boot room", False),
                  ("switch.well_pump", "Well pump", "Yard", False),
                  ("media_player.kitchen_radio", "Kitchen radio", "Farm kitchen"),
                  ("sensor.barn_temperature", "Barn temperature", "Barn", 48)],
}


def make_house(case: dict):
    house = case.get("house", "teach")
    rooms = HOUSES.get(house) or EXAM_HOUSES[house] if house != "teach" else None
    made = TeachHouse(case.get("on", ON_AT_START)) if house == "teach" else DataHouse(rooms, on=case.get("on"))
    made.set_faults(case.get("faults"))
    from somni_studio.tools.diagnose import SimMachine
    chat_replay.MACHINE["now"] = SimMachine(case.get("machine_faults")) if case.get("machine_faults") else None
    return made


def lessons_from(path: Path) -> list[dict]:
    """Lessons from a JSON file (see lessons_from_rows)."""
    return lessons_from_rows(json.loads(Path(path).read_text(encoding="utf-8")))


EXAMS = STUDIO / "scripts" / "lessons" / "exams"


def exam_asks() -> set[str]:
    """Every request of the skill exams: a test, so never a lesson."""
    out = set()
    for f in sorted(EXAMS.glob("*.json")):
        try:
            out |= {str(a).lower().strip() for row in json.loads(f.read_text(encoding="utf-8")) for a in row["asks"]}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def lessons_from_rows(rows: list[dict]) -> list[dict]:
    """Lessons from rows of the JSON format; one that does not parse is reported and left out, never half-used."""
    out = []
    tests = {c["ask"].lower().strip() for c in practice.CASES + practice.CASES_B + practice.CASES_C
             + chat_replay.CASES} | exam_asks()
    for raw in rows:
        try:
            if raw.get("house", "teach") not in ("teach", *HOUSES):
                raise ValueError(f"no house {raw.get('house')!r}")
            asks = [str(a) for a in raw["asks"]]
            if any(a.lower().strip() in tests for a in asks):
                raise ValueError("a request of the practice or chat replay set (those are the test)")
            steps = [step_of(s) for s in raw["steps"]]
            called = {c["call"] for s in raw["steps"] for c in (s if isinstance(s, list) else [s])
                      if isinstance(c, dict) and "call" in c}
            for s in raw["steps"]:
                if isinstance(s, dict) and "reply" in s and REPLY_NEEDS[s["reply"]] not in called:
                    raise ValueError(f"a {s['reply']!r} reply needs {REPLY_NEEDS[s['reply']]} first")
            jobs = [JOB_PRESETS[x] if isinstance(x, str) else dict(x) for x in raw.get("jobs", [])]
            hist = [said(h["role"], h["content"], h.get("did")) for h in raw.get("history", [])]
            faults = dict(raw.get("faults") or {})
            machine_faults = dict(raw.get("machine_faults") or {})
            if machine_faults:                           # checked before it is used
                from somni_studio.tools.diagnose import SimMachine
                SimMachine(machine_faults)
            if faults:                                   # checked against the house before it is used
                make_house({"house": raw.get("house", "teach"), "faults": faults})
            did = raw.get("did")
            if did is not None and not (isinstance(did, list) and all(isinstance(x, str) for x in did)):
                raise ValueError("did: a list of what the reply says was changed")
            kw = {k: v for k, v in (("jobs", jobs), ("history", hist), ("on", tuple(raw.get("on") or ())),
                                    ("cannot", raw.get("cannot")), ("house", raw.get("house")),
                                    ("faults", faults), ("machine_faults", machine_faults), ("did", did))
                  if v or (k == "did" and v is not None)}
            out += lesson(str(raw["id"]), asks, steps, goal_of(raw["goal"]), **kw)
        except (KeyError, ValueError, TypeError) as exc:
            print(f"[teach] lesson {raw.get('id', '?')!r} left out: {exc}", flush=True)
    return out


def family(cid: str) -> str:
    """A lesson's family: its id without the ask number (L-attic-on-2 -> L-attic-on)."""
    return re.sub(r"-\d+$", "", cid)


def tries_report(turns: list[dict]) -> str:
    """What the model already does by itself, per lesson family: steps it matched, and its first miss."""
    fam: dict[str, list] = {}
    for t in turns:
        fam.setdefault(family(t["id"]), []).append(t)
    total = sum(len(t.get("tries") or []) for t in turns)
    same = sum(x["same"] for t in turns for x in t.get("tries") or [])
    whole = sum(1 for t in turns if t.get("tries") and not t.get("misses"))
    lines = [f"[tries] the model's own move was the teacher's at {same}/{total} steps; whole lessons right by "
             f"itself {whole}/{len(turns)}"]
    rows = []
    for f, ts in fam.items():
        steps = [x for t in ts for x in t.get("tries") or []]
        if not steps:
            continue
        ok = sum(x["same"] for x in steps)
        first = next((x for t in ts for x in t.get("tries") or [] if not x["same"]), None)
        rows.append((ok / len(steps), f"  {f}: {ok}/{len(steps)}" + (
            f"; first miss at step {first['i'] + 1}: model {first['model']} / teacher {first['teacher']}"
            if first else "")))
    lines += [r for _k, r in sorted(rows, key=lambda r: r[0])]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="k1")
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--lessons", nargs="*", default=[], help="lesson files (JSON) added to the built-in ones")
    p.add_argument("--no-builtin", action="store_true", help="only the lesson files")
    p.add_argument("--tries", action="store_true",
                   help="ask the model for its own move at every step first; training repeats the steps it missed")
    p.add_argument("--taught-tools", default=str(STUDIO / "data" / "home" / "tools"),
                   help="tools the teacher wrote (teacher/workshop.py): the live ones can be used in lessons")
    args = p.parse_args()
    args.coach = False
    from somni_studio.teacher import plugins
    taught = plugins.load_live(Path(args.taught_tools))
    if taught:
        print(f"[teach] tools from the teacher: {', '.join(taught)}", flush=True)
    builtin = [] if args.no_builtin else list(LESSONS) + [
        x for f in sorted((STUDIO / "scripts" / "lessons").glob("*.json")) for x in lessons_from(f)]
    pool = builtin + [x for f in args.lessons for x in lessons_from(Path(f))]
    seen = {}
    for c in pool:                                   # a later lesson with the same request replaces the earlier
        seen[c["ask"]] = c
    cases = [dict(c, try_no=0, temp=0.0) for c in seen.values() if not args.only or c["id"] in args.only]
    by_ask = {c["ask"]: c for c in cases}
    notes, extras = {}, {}
    tries = {} if args.tries else None
    install(by_ask, notes, extras, tries)
    started = time.time()
    turns, summary = practice.collect_cases(args, cases, make_house)
    for t in turns:
        if notes.get(t["id"]):
            t["passed"] = False
        t["extra_examples"] = extras.get(t["id"], [])
        if tries is not None:
            t["tries"] = tries.get(t["id"], [])
            t["misses"] = [x["i"] for x in t["tries"] if not x["same"]]
    good = [t for t in turns if t["passed"]]
    out = practice.OUT / f"turns-teach-{args.name}.json"
    out.write_text(json.dumps(good, indent=1, default=str), encoding="utf-8")
    bad = [t for t in turns if not t["passed"]]
    print(f"[teach] {len(good)}/{len(turns)} lessons reached their goal in {time.time() - started:.0f} s -> {out}")
    if tries is not None:
        report = tries_report(turns)
        (practice.OUT / f"tries-teach-{args.name}.txt").write_text(report + "\n", encoding="utf-8")
        print(report)
    for t in bad:
        print(f"[teach] NOT USED {t['id']}: {notes.get(t['id'], [])} reply={t['reply'][:160]!r} calls={t['calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
