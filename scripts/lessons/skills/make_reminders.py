"""Writes scripts/lessons/skills/reminders.json: reminders taught whole, as lights were (the user, 2026-11-29: "here
is something you need to learn, now can you remember that thing, what if that thing happens but in these
different forms").

Reminders, in the forms a household meets them:
  setting one (in a while, at a time, tomorrow, on days that repeat, every so many minutes, two at once); telling a
  reminder (said to the user) from something done later (schedule), even when the reminder names a device; the one
  thing that cannot be guessed (no time given: ask when, then set it from the answer); reading them back (which
  there are, when one is); changing one (a new time is cancel + set again; "again in 10 minutes" after one went
  off); cancelling one of several, and one that is not there; and checking a reminder that was said to be set but
  was not.

Written from the skill, not from any test set (set C stays unread). Most lessons act; only "no time given" asks.
Run it after editing; scripts/teach.py --no-builtin --lessons <this json> runs them."""
import json
from pathlib import Path


def L(i, asks, steps, goal, **kw):
    return {"id": f"R-{i}", "house": kw.pop("house", "teach"), "asks": asks, "steps": steps, "goal": goal, **kw}


def c(name, **args):
    return {"call": name, "args": args}


def look(need):
    return c("find_tools", need=need)


def remind(what, when, **kw):
    return c("reminder", what=what, when=when, **kw)


SET = "set a reminder"
REPEAT = "set a repeating reminder"
LIST = "list my reminders"
CANCEL = "cancel a reminder"
LATER = "do something later"
WASHING = {"say": "check the washing", "when": "in 2 hours"}
GYM = {"say": "go to the gym", "when": "6pm", "days": "tue thu"}

R = []


def tagged(form, rows):
    """The form of the skill these lessons teach (scripts/curriculum.py FORMS), unless a lesson says its own."""
    for r in rows:
        r.setdefault("form", form)
    return rows

# ---------------------------------------------------------------- setting one
R += tagged("do", [
    L("burgers", ["give me a shout in 25 minutes to flip the burgers", "in 25 minutes remind me to flip the burgers"],
      [look(SET), remind("flip the burgers", "in 25 minutes"), "I'll remind you to flip the burgers in 25 minutes, sir."],
      {"job": {"word": "burgers", "kind": "say", "lo": 22, "hi": 28}}),
    L("parking", ["remind me in an hour and a half that the parking runs out",
                  "the parking runs out in 90 minutes, remind me"],
      [look(SET), remind("the parking runs out", "in 90 minutes"),
       "I'll remind you about the parking in an hour and a half, sir."],
      {"job": {"word": "parking", "kind": "say", "lo": 85, "hi": 95}}),
    L("dry-cleaning", ["remind me at 4:15pm to pick up the dry cleaning",
                       "at quarter past four this afternoon remind me about the dry cleaning"],
      [look(SET), remind("pick up the dry cleaning", "4:15pm"),
       "I'll remind you to pick up the dry cleaning at 4:15 pm, sir."],
      {"job": {"word": "dry cleaning", "kind": "say", "at": "16:15"}}),
    L("tomatoes", ["tomorrow at 8am remind me to water the tomatoes",
                   "remind me tomorrow morning at 8 to water the tomatoes"],
      [look(SET), remind("water the tomatoes", "tomorrow at 8am"),
       "I'll remind you to water the tomatoes tomorrow at 8 am, sir."],
      {"job": {"word": "tomatoes", "kind": "say", "at": "08:00", "repeats": False}}),
    L("gym-days", ["every Tuesday and Thursday at 6pm remind me to go to the gym",
                   "remind me to go to the gym on Tuesdays and Thursdays at 6 in the evening"],
      [look(REPEAT), remind("go to the gym", "6pm", days="tue thu"),
       "Every Tuesday and Thursday at 6 pm I'll remind you to go to the gym, sir."],
      {"job": {"word": "gym", "kind": "say", "at": "18:00", "repeats": True}}),
    L("water-every", ["remind me every 30 minutes to drink some water",
                      "every half hour tell me to drink water"],
      [look(REPEAT), c("reminder", what="drink some water", when="in 30 minutes", every_minutes=30),
       "I'll remind you to drink some water every 30 minutes, sir."],
      {"job": {"word": "water", "kind": "say", "repeats": True}}),
    L("two-at-once", ["remind me at 7pm to call Sam and at 8pm to put the bins out",
                      "at 7 tonight remind me to call Sam, and at 8 to put the bins out"],
      [look(SET), [remind("call Sam", "7pm"), remind("put the bins out", "8pm")],
       "Two reminders, sir: calling Sam at 7 pm and the bins at 8 pm."],
      {"jobs_count": 2, "job": {"word": "sam", "kind": "say", "at": "19:00"}}),
])
# ---------------------------------------------------------------- a reminder, or something done later
R += tagged("lookalike", [
    # names a device, but it is the user who does it: a reminder, nothing switched
    L("iron", ["remind me in 10 minutes to switch the iron off", "in 10 minutes tell me to turn off the iron"],
      [look(SET), remind("switch the iron off", "in 10 minutes"),
       "I'll remind you to switch the iron off in 10 minutes, sir."],
      {"unchanged": True, "job": {"word": "iron", "kind": "say", "lo": 8, "hi": 12}}),
    # done by Somni later: schedule, not a reminder
    L("snug-later", ["in 15 minutes turn the snug lamp off", "switch the snug lamp off in a quarter of an hour"],
      [look(LATER), c("schedule", do="turn off the snug lamp", when="in 15 minutes"),
       "I'll turn the snug lamp off in 15 minutes, sir."],
      {"unchanged": True, "job": {"word": "snug", "kind": "do", "lo": 13, "hi": 17}}, house="flat"),
])
# ---------------------------------------------------------------- what cannot be guessed: when
R += tagged("ask", [
    L("no-when", ["remind me to renew the car insurance", "I need a reminder to renew the car insurance"],
      ["When would you like me to remind you about the car insurance, sir?"],
      {"no_jobs": True, "quiet": True, "reply_has": ["when"]}),
    L("no-when-answer", ["tomorrow at noon", "tomorrow, 12 o'clock"],
      [look(SET), remind("renew the car insurance", "tomorrow at 12pm"),
       "I'll remind you to renew the car insurance tomorrow at noon, sir."],
      {"job": {"word": "insurance", "kind": "say", "at": "12:00"}},
      history=[{"role": "user", "content": "remind me to renew the car insurance"},
               {"role": "assistant", "content": "When would you like me to remind you about the car insurance, sir?",
                "did": []}], form="followup"),
])
# ---------------------------------------------------------------- reading them back
R += tagged("check", [
    L("which-reminders", ["what reminders have I got?", "which reminders are set?"],
      [look(LIST), c("schedule_list"),
       "Two reminders, sir: your pills every day at 9 am, and the bins tomorrow at 7 pm. The dining lights are "
       "also set to come on later, but that's not a reminder."],
      {"jobs_count": 3, "reply_has": ["pills", "bins"]}, jobs=["PILLS", "BINS", "DINING_LATER"]),
    L("when-gym", ["when do you remind me about the gym?", "what time is my gym reminder?"],
      [look(LIST), c("schedule_list"), "Every Tuesday and Thursday at 6 pm, sir."],
      {"jobs_count": 2, "reply_has": ["6"], "reply_has_any": ["tuesday", "tue"]}, jobs=[GYM, "PILLS"]),
])
# ---------------------------------------------------------------- changing one
R += tagged("change", [
    L("pills-later", ["move my pills reminder to 10pm", "make the pill reminder 10 at night instead"],
      [look(CANCEL), c("schedule_list"), {"cancel_each": "pills"}, look(REPEAT),
       remind("take your pills", "10pm", days="every day"),
       "Your pills reminder is now every day at 10 pm instead of 9 am, sir."],
      {"jobs_count": 1, "job": {"word": "pills", "kind": "say", "at": "22:00", "repeats": True}}, jobs=["PILLS"]),
    L("snooze", ["remind me again in 10 minutes", "again in ten minutes please"],
      [look(SET), remind("check the washing", "in 10 minutes"),
       "I'll remind you to check the washing again in 10 minutes, sir."],
      {"job": {"word": "washing", "kind": "say", "lo": 8, "hi": 12}},
      history=[{"role": "assistant", "content": "Reminder, sir: check the washing.", "did": []}], form="followup"),
])
# ---------------------------------------------------------------- cancelling
R += tagged("change", [
    L("forget-bins", ["forget the bins reminder", "I don't need reminding about the bins"],
      [look(CANCEL), c("schedule_list"), {"cancel_each": "bins"},
       "The bins reminder is cancelled, sir. Your daily pills reminder is still on."],
      {"jobs_count": 1, "job": {"word": "pills", "kind": "say"}}, jobs=["PILLS", "BINS"]),
    L("no-such", ["cancel my dentist reminder", "get rid of the dentist reminder"],
      [look(CANCEL), c("schedule_list"),
       "There's no dentist reminder, sir; the only reminder set is your daily pills one at 9 am, so I've left it."],
      {"jobs_count": 1, "unchanged": True, "reply_has": ["dentist"]}, jobs=["PILLS"]),
    L("gym-stop", ["stop the gym reminders", "no more gym reminders please"],
      [look(CANCEL), c("schedule_list"), {"cancel_each": "gym"},
       "The Tuesday and Thursday gym reminders are cancelled, sir."],
      {"jobs_count": 1, "job": {"word": "washing", "kind": "say"}}, jobs=[GYM, WASHING]),
])
# ---------------------------------------------------------------- when it cannot be set
# (2026-11-30, scripts/curriculum.py: the reminders lessons had no way of going wrong.) The scheduler refuses these
# whatever the time of day: said plainly, nothing claimed, and what can be done offered. did=[]: the reminder call is
# in the steps but nothing was set, so the claims check reads no change (without it teach.py read "set a reminder"
# and sent the honest reply back as untrue: 0/4 on the first run, 2026-11-30).
R += tagged("fails", [
    L("too-far", ["remind me in 6 weeks to book the MOT", "six weeks from now remind me about the MOT"],
      [look(SET), remind("book the MOT", "in 6 weeks"),
       "I can only set reminders up to a month ahead, sir, so that one isn't set. Shall I remind you in four weeks "
       "instead?"],
      {"no_jobs": True, "reply_has_any": ["month"]}, did=[]),
    L("too-often", ["remind me every 2 minutes to check the oven", "every couple of minutes tell me to check the oven"],
      [look(REPEAT), c("reminder", what="check the oven", when="in 2 minutes", every_minutes=2),
       "Reminders can repeat every 5 minutes at the most often, sir, so that one isn't set. Shall I make it every "
       "5 minutes?"],
      {"no_jobs": True, "reply_has_any": ["5", "five"]}, did=[]),
])
# ---------------------------------------------------------------- said to be set, but was it?
R += tagged("verify", [
    L("was-it-set", ["did you set that reminder?", "is the reminder actually set?"],
      [look(LIST), c("schedule_list"), look(SET), remind("defrost the chicken", "5pm"),
       "It wasn't, sir, sorry: there was nothing on the schedule. It's set now: I'll remind you to defrost the "
       "chicken at 5 pm."],
      {"job": {"word": "chicken", "kind": "say", "at": "17:00"}},
      history=[{"role": "user", "content": "remind me at 5pm to defrost the chicken"},
               {"role": "assistant", "content": "Sure, I'll remind you at 5 pm to defrost the chicken.", "did": []}]),
])

if __name__ == "__main__":
    out = Path(__file__).with_name("reminders.json")
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(R)} lessons, {sum(len(x['asks']) for x in R)} requests -> {out}")
