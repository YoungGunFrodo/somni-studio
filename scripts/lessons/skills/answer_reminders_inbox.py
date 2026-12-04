"""The teacher's answer to data/home/teach/inbox/2026-11-30-reminders.json: 20 variations of reminder lessons that
Somni (k7) could not solve in self-practice (scripts/self_practice.py), written as lessons again.

The lesson (steps and goal) is right; what failed is the same request said another way: a repeating reminder heard
as a one-off, a time made up when none was given, a reminder "cancelled" that was never there, a question about a
reminder answered by setting one. So each stuck lesson is taught again, same steps and goal, with Somni's own
variations where they mean the same thing, plus the teacher's. Variations that changed the request are not taught
("water the plants" for the tomatoes, "set up an appointment for the MOT" for a reminder to book it, the garbled
parking one): what the person asked is not what they were taken to say.

Writes reminders-inbox-20261130.json beside this file; scripts/curriculum.py checks it with the reminders exam, and
scripts/teach.py --no-builtin --lessons <it> turns it into practice turns for the skill pool.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

ASKS = {   # lesson id: the asks to teach it with (Somni's variations kept first)
    "R-parking": ["in ninety minutes remind me that the parking is about to run out",
                  "the parking runs out in an hour and a half: give me a heads-up then"],
    "R-tomatoes": ["set a reminder for 8 tomorrow morning: water the tomatoes",
                   "remind me at eight tomorrow morning to water the tomatoes"],
    "R-water-every": ["alert me to consume water every 30 minutes",
                      "every thirty minutes, nudge me to have some water",
                      "keep reminding me every half an hour to drink water"],
    "R-no-when": ["remind me to update the auto insurance policy",
                  "notify me to refresh the vehicle insurance coverage",
                  "I need a reminder to renew my car insurance"],
    "R-when-gym": ["When do you notify me about the gym?",
                   "How often do you remind me about the gym?",
                   "what time is my gym reminder set for?"],
    "R-pills-later": ["set my medication schedule to 10 pm",
                      "adjust the pill reminder to occur at 10 p.m.",
                      "configure the reminder for my pills to be at 10 pm"],
    "R-no-such": ["disable my dental appointment alert",
                  "stop the dentist reminder from triggering",
                  "cancel the dental care reminder"],
    "R-too-far": ["Could you remind me to book the MOT in six weeks?",
                  "six weeks from now, remind me that the MOT needs booking"],
    "R-too-often": ["remind me every two minutes to check the oven",
                    "notify me every 2 minutes to ensure the oven is functioning",
                    "trigger a reminder every two minutes for oven inspection"],
    "R-was-it-set": ["Could you check if the reminder is activated?",
                     "is that reminder actually set?"],
}


def main() -> int:
    lessons = {x["id"]: x for x in json.loads((HERE / "reminders.json").read_text(encoding="utf-8"))}
    out = []
    for lid, asks in ASKS.items():
        again = dict(lessons[lid])
        again["id"] = f"{lid}-again"
        again["asks"] = asks
        out.append(again)
    (HERE / "reminders-inbox-20261130.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                                        encoding="utf-8")
    print(f"{len(out)} lessons, {sum(len(x['asks']) for x in out)} asks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
