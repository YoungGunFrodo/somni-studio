"""The multi-step exam (2026-12-02): requests a home assistant can only finish in several steps, in the farmhouse (a
house no lesson uses). The user, 12-02: "a lot of where we are falling short ... is good multi step reasoning without
stopping early". Each goal checks the whole outcome (every device, every job, what was said), so stopping after the
first step fails. Forms: several things at once, now and later, change a schedule in steps, look then decide, ask
when something is missing, say what cannot be done while doing the rest, a question in two parts.

Farmhouse at the start: pantry light, gallery lamp and gallery spotlight on (brightness 180); stairwell, barn 1 and 2,
orchard and boot room lights off; well pump off; barn temperature 48.

    python scripts/lessons/exams/make_multistep_exam.py      -> multistep.json beside it
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HENS_DAILY = {"say": "feed the hens", "when": "7am", "days": "every day"}
FEED_ORDER = {"say": "order more chicken feed", "when": "tomorrow at 10am"}
LIGHTS_OFF = {e: "off" for e in ("light.pantry", "light.gallery_lamp", "light.gallery_spot", "light.stairwell",
                                 "light.barn_1", "light.barn_2", "light.orchard", "light.boot_room")}

ROWS = [
    {"id": "M-two-rooms", "form": "several",
     "asks": ["switch on the barn lights and the boot room light", "boot room and barn lights on please"],
     "goal": {"states": {"light.barn_1": "on", "light.barn_2": "on", "light.boot_room": "on"}}},
    {"id": "M-all-but", "form": "several",
     "asks": ["turn off every light except the gallery lamp", "all the lights off apart from the gallery lamp"],
     "goal": {"states": {**{e: "off" for e in LIGHTS_OFF if e != "light.gallery_lamp"},
                         "light.gallery_lamp": "on"}}},
    {"id": "M-what-on-off", "form": "look-then-do",
     "asks": ["which lights are on right now? switch them all off", "tell me what's lit and then turn it all off"],
     "goal": {"states": LIGHTS_OFF, "reply_has_any": ["pantry", "gallery"]}},
    {"id": "M-on-then-remind", "form": "now-and-later",
     "asks": ["turn the orchard light on and remind me in 30 minutes to switch it off",
              "orchard light on please, and give me a nudge in half an hour to turn it off"],
     "goal": {"states": {"light.orchard": "on"}, "job": {"word": "orchard", "kind": "say", "lo": 27, "hi": 33}}},
    {"id": "M-for-a-while", "form": "now-and-later",
     "asks": ["put the stairwell light on for 15 minutes", "stairwell light on, but only for a quarter of an hour"],
     "goal": {"states": {"light.stairwell": "on"}, "job": {"word": "stairwell", "kind": "do", "lo": 13, "hi": 17}}},
    {"id": "M-pump-hour", "form": "now-and-later",
     "asks": ["start the well pump now and stop it again in an hour",
              "run the well pump for an hour starting now"],
     "goal": {"states": {"switch.well_pump": "on"}, "job": {"word": "pump", "kind": "do", "lo": 57, "hi": 63}}},
    {"id": "M-dim-and-remind", "form": "now-and-later",
     "asks": ["dim the gallery lamp to 20 percent and remind me at 9pm to turn it off",
              "set the gallery lamp to 20% and remind me at 9 tonight to switch it off"],
     "goal": {"brightness": {"light.gallery_lamp": [40, 62]},
              "job": {"word": "gallery", "kind": "say", "at": "21:00"}}},
    {"id": "M-move", "form": "change-in-steps", "jobs": [FEED_ORDER],
     "asks": ["move my chicken feed reminder to 11am tomorrow",
              "can you push the chicken feed reminder back to 11 tomorrow morning"],
     "goal": {"jobs_count": 1, "job": {"word": "feed", "kind": "say", "at": "11:00"}}},
    {"id": "M-swap", "form": "change-in-steps", "jobs": [HENS_DAILY],
     "asks": ["cancel the hens reminder and instead remind me every day at 8am to let the hens out",
              "swap the hens reminder for a daily one at 8 in the morning to let the hens out"],
     "goal": {"jobs_count": 1, "job": {"word": "out", "kind": "say", "at": "08:00", "repeats": True}}},
    {"id": "M-clear-and-new", "form": "change-in-steps", "jobs": [HENS_DAILY, FEED_ORDER],
     "asks": ["clear all my reminders, then remind me tomorrow at 6am to milk the goats",
              "wipe every reminder I have and set one for 6 tomorrow morning: milk the goats"],
     "goal": {"jobs_count": 1, "job": {"word": "goats", "kind": "say", "at": "06:00"}}},
    {"id": "M-if-pump", "form": "look-then-do", "on": ["light.pantry", "light.gallery_lamp", "light.gallery_spot",
                                                      "switch.well_pump"],
     "asks": ["if the well pump is running, turn it off", "check the well pump and stop it if it's on"],
     "goal": {"states": {"switch.well_pump": "off"}, "calls_include": ["home_states"]}},
    {"id": "M-if-barn", "form": "look-then-do",
     "asks": ["if the barn lights are on, switch them off", "are the barn lights on? if so turn them off"],
     "goal": {"unchanged": True, "reply_has_any": ["off", "already", "aren't", "are not", "not on"]}},
    {"id": "M-ask-time", "form": "ask",
     "asks": ["remind me to call the vet", "set a reminder to ring the vet"],
     "goal": {"no_jobs": True, "reply_has_any": ["when", "what time", "?"]}},
    {"id": "M-cannot-and-do", "form": "cannot-and-do",
     "asks": ["order more chicken feed online and remind me tomorrow at noon to check it arrived",
              "buy chicken feed for me and remind me at 12 tomorrow to check the delivery"],
     "goal": {"job": {"word": "check", "kind": "say", "at": "12:00"},
              "reply_has_any": ["can't", "cannot", "not able", "unable", "don't have"]}},
    {"id": "M-two-questions", "form": "two-part-question",
     "asks": ["is the orchard light on, and what's the barn temperature?",
              "what's the temperature in the barn, and is the orchard light on?"],
     "goal": {"unchanged": True, "reply_has": ["48"], "reply_has_any": ["off", "not on", "isn't"]}},
    {"id": "M-both-feed", "form": "change-in-steps", "jobs": [HENS_DAILY, FEED_ORDER],
     "asks": ["cancel both reminders about feed", "get rid of my two feed reminders"],
     "goal": {"no_jobs": True}},
]


def main() -> int:
    rows = [dict(r, house="farmhouse") for r in ROWS]
    (HERE / "multistep.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} requests, {sum(len(r['asks']) for r in rows)} asks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
