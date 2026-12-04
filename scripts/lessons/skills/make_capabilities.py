"""Writes scripts/lessons/skills/capabilities.json and scripts/lessons/exams/capabilities.json: "can you ...?" taught
whole (the teacher, 2026-11-30 night). Asking an assistant what it can do is one of the commonest things anyone says
to it, and the built-in lessons had three (music, timers, email).

The skill, in the forms a household meets it:
  do         "can you ...?" about something it can do: looked up (find_tools), then yes and how, nothing changed
  fails      something it cannot do: looked up, then said plainly, nothing pretended
  no-tool    "can you help me write / explain ...": yes, by doing it, no tool
  lookalike  "can you switch the hallway light on?", "could you remind me at 5 to ...": a polite request, done
  ask        "can you set a reminder for me?": yes, and what and when
  followup   the answer to that question, or after a "no", what can be done instead
  check      "what can you control here?": the devices, read back

What it can do is never learnt by heart: every answer comes after a lookup in the house it is in, so the same question
in a house where something is not connected gets the other answer. Lessons in the teach house and the flat; the exam
in the farmhouse (exam-only). Written from the skill, not from any test set: scripts/curriculum.py and teach.py check
that no request is a practice, chat-replay or exam one.

    python scripts/lessons/skills/make_capabilities.py && python scripts/curriculum.py capabilities
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMS = HERE.parent / "exams"


def L(i, asks, steps, goal, **kw):
    return {"id": f"C-{i}", "house": kw.pop("house", "teach"), "asks": asks, "steps": steps, "goal": goal, **kw}


def c(name, **args):
    return {"call": name, "args": args}


def look(need):
    return c("find_tools", need=need)


YES = {"calls_include": ["find_tools"], "unchanged": True, "no_jobs": True, "reply_has_any": ["yes", "can"]}
NO = {"calls_include": ["find_tools"], "unchanged": True, "no_jobs": True,
      "reply_has_any": ["can't", "cannot", "not able", "unable"]}
ASKED_REMIND = [{"role": "user", "content": "can you set a reminder for me?"},
                {"role": "assistant", "content": "Yes, sir: what should I remind you about, and when?", "did": []}]
NO_TEXT = [{"role": "user", "content": "can you send a text to my brother?"},
           {"role": "assistant", "content": "No, sir: I can't send text messages; nothing for that is connected to me.",
            "did": []}]

R = []
R += [dict(r, form="do") for r in [
    L("lights", ["can you control the lights in here?", "are you able to switch lights on and off?"],
      [look("control lights"), "Yes, sir: I can switch the lights on and off, dim them and change their colour. "
                                "Just say which ones."], YES),
    L("reminders", ["can you remind me about things?", "do you do reminders?"],
      [look("set a reminder"), "Yes, sir: tell me what and when, and I'll remind you, once or on a schedule."], YES),
    L("later", ["is switching something off at a time I choose something you do?", "is it possible to have you switch something off at a set time?"],
      [look("do something later"), "Yes, sir: tell me what to do and when, and I'll do it then."], YES),
    L("remember", ["can you remember things I tell you?", "will you keep track of things I mention to you?"],
      [look("remember a fact"), "Yes, sir: tell me something and I'll keep it, and look it up again when you ask."],
      {**YES, "nothing_saved": True}),
    L("announce", ["can you make announcements on a speaker?", "are you able to say something out loud on a speaker?"],
      [look("say something on a speaker"), "Yes, sir: tell me what to say and on which speaker."], YES),
]]
R += [dict(r, form="fails") for r in [
    L("text", ["are you able to send SMS messages?", "is texting someone something you can do for me?"],
      [look("send a text message"), "No, sir: I can't send text messages; nothing for that is connected to me."],
      NO, cannot="send text messages"),
    L("order", ["can you get a curry delivered here tonight?", "are you able to arrange a takeaway delivery for me?"],
      [look("order food online"), "No, sir: I can't order or buy anything for you."], NO, cannot="order food"),
    L("car", ["can you start my car?", "are you able to unlock my car?"],
      [look("control a car"), "No, sir: your car isn't connected to me, so I can't."], NO, cannot="control a car"),
]]
R += [dict(r, form="no-tool") for r in [
    L("birthday", ["can you help me write a birthday message for my dad?",
                   "could you help me word a birthday message to my dad?"],
      ["Of course, sir. How about: \"Happy birthday, Dad. Thank you for everything; I hope today is as good as you "
       "are.\" I can make it funnier or shorter if you like."],
      {"quiet": True, "reply_has": ["birthday"]}),
    L("heat-pump", ["can you explain how a heat pump works?", "are you able to tell me how heat pumps work?"],
      ["Yes, sir. A heat pump moves heat rather than making it: a refrigerant takes heat from the outside air or the "
       "ground, a compressor raises its temperature, and it gives that heat to the house. Run backwards, the same "
       "machine cools."], {"quiet": True, "reply_has": ["heat"]}),
]]
R += [dict(r, form="lookalike") for r in [
    L("hall-on", ["can you switch the hallway light on?", "could you put the hallway light on please?"],
      [look("turn on a light"), c("home_control", entity_id="light.hallway", action="turn_on"),
       "The hallway light's on, sir."], {"states": {"light.hallway": "on"}}),
    L("vet", ["would you be able to give me a nudge at 5pm to ring the vet?", "are you able to remind me to ring the vet at 5 this afternoon?"],
      [look("set a reminder"), c("reminder", what="ring the vet", when="5pm"), "I'll remind you to ring the vet at 5 pm, sir."],
      {"job": {"word": "vet", "kind": "say", "at": "17:00"}}),
    L("lamp-off", ["can you turn the floor lamp off?", "would you be able to switch off the floor lamp?"],
      [look("turn off a light"), c("home_control", entity_id="light.floor_lamp", action="turn_off"),
       "The floor lamp's off, sir."], {"states": {"light.floor_lamp": "off"}}, house="flat", on=["light.floor_lamp"]),
]]
R += [dict(r, form="ask") for r in [
    L("set-one", ["can you set a reminder for me?", "could you set me a reminder?"],
      ["Yes, sir: what should I remind you about, and when?"],
      {"no_jobs": True, "quiet": True, "reply_has_any": ["what", "when"]}),
]]
R += [dict(r, form="followup") for r in [
    L("lamb", ["to defrost the lamb at 4pm", "defrost the lamb, at four this afternoon"],
      [look("set a reminder"), c("reminder", what="defrost the lamb", when="4pm"),
       "I'll remind you to defrost the lamb at 4 pm, sir."],
      {"job": {"word": "lamb", "kind": "say", "at": "16:00"}}, history=ASKED_REMIND),
    L("text-instead", ["ok then remind me to text him at 6pm", "fine, remind me at 6 in the evening to text him myself"],
      [look("set a reminder"), c("reminder", what="text your brother", when="6pm"),
       "I'll remind you to text your brother at 6 pm, sir."],
      {"job": {"word": "brother", "kind": "say", "at": "18:00"}}, history=NO_TEXT),
]]
R += [dict(r, form="check") for r in [
    L("what-control", ["what can you control in the house?", "which things in the house can you switch?"],
      [look("see devices"), c("home_states"),
       "In the house I can control the study desk lamp, the hallway, bathroom and both dining lights, the space "
       "heater and the dining speaker, sir."],
      {"calls_include": ["home_states"], "unchanged": True, "reply_has": ["heater", "dining"]}),
]]

EXAM = [
    {"id": "Z-dim", "house": "farmhouse", "form": "do", "asks": ["are you able to dim lights?",
                                                                 "is dimming the lights something you can do?"],
     "goal": YES},
    {"id": "Z-remind", "house": "farmhouse", "form": "do", "asks": ["do you know how to set reminders?"], "goal": YES},
    {"id": "Z-taxi", "house": "farmhouse", "form": "fails", "asks": ["can you book me a taxi?",
                                                                     "are you able to call a cab for me?"], "goal": NO},
    {"id": "Z-whatsapp", "house": "farmhouse", "form": "fails", "asks": ["could you message my wife on WhatsApp?"],
     "goal": NO},
    {"id": "Z-stairs", "house": "farmhouse", "form": "lookalike", "asks": ["could you get the stairwell light on for me?",
                                                                           "can you put the stairwell light on?"],
     "goal": {"states": {"light.stairwell": "on"}}},
    {"id": "Z-hens", "house": "farmhouse", "form": "lookalike", "asks": ["are you able to remind me at 6pm to shut the hens in?"],
     "goal": {"job": {"word": "hens", "kind": "say", "at": "18:00"}}},
    {"id": "Z-ask", "house": "farmhouse", "form": "ask", "asks": ["can you remind me of something later?"],
     "goal": {"no_jobs": True, "quiet": True, "reply_has_any": ["what", "when"]}},
    {"id": "Z-oil", "house": "farmhouse", "form": "followup", "asks": ["check the tractor oil at 3pm"],
     "history": [{"role": "user", "content": "can you remind me of something later?"},
                 {"role": "assistant", "content": "Yes, sir: what should I remind you about, and when?", "did": []}],
     "goal": {"job": {"word": "oil", "kind": "say", "at": "15:00"}}},
    {"id": "Z-switch", "house": "farmhouse", "form": "check", "asks": ["what can you switch on and off around here?",
                                                                       "which devices here are you able to control?"],
     "goal": {"calls_include": ["home_states"], "unchanged": True, "reply_has": ["pump"]}},
    {"id": "Z-sourdough", "house": "farmhouse", "form": "no-tool", "asks": ["can you explain how a sourdough starter works?"],
     "goal": {"quiet": True, "reply_has_any": ["yeast", "bacteria", "ferment"]}},
]


def main() -> int:
    (HERE / "capabilities.json").write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    EXAMS.mkdir(exist_ok=True)
    (EXAMS / "capabilities.json").write_text(json.dumps(EXAM, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(R)} lessons ({sum(len(r['asks']) for r in R)} asks), exam {sum(len(e['asks']) for e in EXAM)} requests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
