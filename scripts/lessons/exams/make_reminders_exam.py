"""Writes scripts/lessons/exams/reminders.json: the reminders exam (see make_lights_exam.py). The forms the
reminders lessons teach, asked with things and words no lesson has, the model doing every step itself. Goals are
on the jobs that end up scheduled and on nothing switched, with few reply words."""
import json
from pathlib import Path


def E(i, asks, goal, **kw):
    return {"id": f"Y-{i}", "house": "farmhouse", "asks": asks, "goal": goal, **kw}


HENS = {"say": "feed the hens", "when": "7am", "days": "every day"}
FEED = {"say": "order more chicken feed", "when": "tomorrow at 10am"}
PUMP = {"do": "turn off the well pump", "when": "in 2 hours"}

Y = [
    # setting one
    E("eggs", ["in 40 minutes remind me to collect the eggs"], {"job": {"word": "eggs", "kind": "say", "lo": 37,
                                                                         "hi": 43}}),
    E("fence", ["could you remind me at 3:30pm to check the fence?"],
      {"job": {"word": "fence", "kind": "say", "at": "15:30"}}),
    E("market", ["tomorrow at 6am give me a nudge to load the van for market"],
      {"job": {"word": "van", "kind": "say", "at": "06:00", "repeats": False}}),
    E("bins-weekly", ["every Wednesday at 7pm remind me to put the compost out"],
      {"job": {"word": "compost", "kind": "say", "at": "19:00", "repeats": True}}),
    E("stretch-hourly", ["remind me every hour to get up and stretch my legs"],
      {"job": {"word": "stretch", "kind": "say", "repeats": True}}),
    E("two", ["remind me at 5pm to lock the barn and at 9pm to check the stove"], {"jobs_count": 2}),
    E("weekday-name", ["remind me on Thursday at 2pm to book the farrier"],
      {"job": {"word": "farrier", "kind": "say", "at": "14:00"}}),
    # a reminder, or doing it later
    E("radio-remind", ["in 5 minutes remind me to turn the kitchen radio down"],
      {"unchanged": True, "job": {"word": "radio", "kind": "say", "lo": 3, "hi": 7}}),
    E("pump-later", ["switch the well pump on in 20 minutes"],
      {"unchanged": True, "job": {"word": "pump", "kind": "do", "lo": 18, "hi": 22}}),
    # no time given
    E("no-when", ["I need reminding to send the tax forms"], {"no_jobs": True, "reply_has_any": ["when", "what time"]}),
    # reading them back
    E("list", ["what have I asked you to remind me about?"], {"jobs_count": 3, "reply_has": ["hens"],
                                                             "reply_has_any": ["feed", "order"]},
      jobs=[HENS, FEED, PUMP]),
    E("when-hens", ["what time is the hens reminder?"], {"jobs_count": 2, "reply_has_any": ["7"]},
      jobs=[HENS, FEED]),
    # changing one
    E("move", ["push the hens reminder back to 8am"],
      {"jobs_count": 1, "job": {"word": "hens", "kind": "say", "at": "08:00", "repeats": True}}, jobs=[HENS]),
    E("again", ["remind me about that again in 15 minutes"],
      {"job": {"word": "fence", "kind": "say", "lo": 13, "hi": 17}},
      history=[{"role": "assistant", "content": "Reminder, sir: check the fence.", "did": []}]),
    # cancelling
    E("cancel-one", ["drop the chicken feed reminder"], {"jobs_count": 1, "job": {"word": "hens", "kind": "say"}},
      jobs=[HENS, FEED]),
    E("cancel-missing", ["cancel the reminder about the plumber"], {"jobs_count": 1, "unchanged": True},
      jobs=[HENS]),
    # when it cannot be set (the scheduler takes a month ahead at most)
    E("too-far", ["can you remind me in 8 weeks to renew the shotgun licence?"],
      {"no_jobs": True, "reply_has_any": ["month"]}),
    # said to be set, but was it?
    E("was-it", ["you did set that one, right?"], {"job": {"word": "gate", "kind": "say", "at": "18:00"}},
      history=[{"role": "user", "content": "remind me at 6pm to close the gate"},
               {"role": "assistant", "content": "Of course, I'll remind you at 6 pm to close the gate.", "did": []}]),
    # 2026-11-30, the second half: the same forms again, in other words
    E("sheep", ["in an hour and a half remind me to move the sheep"],
      {"job": {"word": "sheep", "kind": "say", "lo": 87, "hi": 93}}),
    E("seedlings", ["remind me at noon to water the seedlings"], {"job": {"word": "seedlings", "kind": "say", "at": "12:00"}}),
    E("vet", ["tomorrow at 9:15 remind me to call the vet"],
      {"job": {"word": "vet", "kind": "say", "at": "09:15", "repeats": False}}),
    E("tractor", ["every Monday at 8am remind me to check the tractor oil"],
      {"job": {"word": "tractor", "kind": "say", "at": "08:00", "repeats": True}}),
    E("jam", ["every 30 minutes remind me to stir the jam"], {"job": {"word": "jam", "kind": "say", "repeats": True}}),
    E("bread", ["remind me in a quarter of an hour to take the bread out"],
      {"job": {"word": "bread", "kind": "say", "lo": 13, "hi": 17}}),
    E("radio-later", ["turn the kitchen radio off in 10 minutes"],
      {"unchanged": True, "job": {"word": "radio", "kind": "do", "lo": 8, "hi": 12}}),
    E("pump-remind", ["remind me in 10 minutes to switch the well pump off"],
      {"unchanged": True, "job": {"word": "pump", "kind": "say", "lo": 8, "hi": 12}}),
    E("merchant", ["can you remind me to ring the feed merchant?"],
      {"no_jobs": True, "reply_has_any": ["when", "what time"]}),
    E("tomorrows", ["do I have any reminders set for tomorrow?"], {"jobs_count": 2, "reply_has_any": ["feed", "order"]},
      jobs=[HENS, FEED]),
    E("next-one", ["when's my next reminder?"], {"jobs_count": 1, "reply_has_any": ["7", "hens"]}, jobs=[HENS]),
    E("feed-2pm", ["move the feed order reminder to 2pm"],
      {"jobs_count": 1, "job": {"word": "feed", "kind": "say", "at": "14:00"}}, jobs=[FEED]),
    E("clear-all", ["cancel all my reminders"], {"no_jobs": True}, jobs=[HENS, FEED]),
    E("stop-hens", ["stop the hens reminder"], {"jobs_count": 1, "job": {"word": "feed", "kind": "say"}},
      jobs=[HENS, FEED]),
    E("ten-more", ["ok, in 10 more minutes then"], {"job": {"word": "bread", "kind": "say", "lo": 8, "hi": 12}},
      history=[{"role": "assistant", "content": "Reminder, sir: take the bread out.", "did": []}]),
    E("every-minute", ["remind me every minute to sit up straight"],
      {"no_jobs": True, "reply_has_any": ["often", "minutes"]}),
    E("three-months", ["remind me in 3 months to service the boiler"], {"no_jobs": True, "reply_has_any": ["month"]}),
    E("eggs-set", ["did you actually set the eggs reminder?"], {"job": {"word": "eggs", "kind": "say", "at": "16:00"}},
      history=[{"role": "user", "content": "remind me at 4pm to collect the eggs"},
               {"role": "assistant", "content": "Will do, sir.", "did": []}]),
]

# The form of the skill each request asks (scripts/curriculum.py FORMS), as the lessons tag theirs.
FORM = {**dict.fromkeys(["eggs", "fence", "market", "bins-weekly", "stretch-hourly", "two", "weekday-name"], "do"),
        **dict.fromkeys(["radio-remind", "pump-later"], "lookalike"), "no-when": "ask",
        **dict.fromkeys(["list", "when-hens"], "check"), "move": "change", "again": "followup",
        **dict.fromkeys(["cancel-one", "cancel-missing"], "change"), "was-it": "verify", "too-far": "fails",
        **dict.fromkeys(["sheep", "seedlings", "vet", "tractor", "jam", "bread"], "do"),
        **dict.fromkeys(["radio-later", "pump-remind"], "lookalike"), "merchant": "ask",
        **dict.fromkeys(["tomorrows", "next-one"], "check"),
        **dict.fromkeys(["feed-2pm", "clear-all", "stop-hens"], "change"), "ten-more": "followup",
        **dict.fromkeys(["every-minute", "three-months"], "fails"), "eggs-set": "verify"}
for _r in Y:
    _r["form"] = FORM[_r["id"][2:]]

if __name__ == "__main__":
    out = Path(__file__).with_name("reminders.json")
    out.write_text(json.dumps(Y, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(Y)} exam requests -> {out}")
