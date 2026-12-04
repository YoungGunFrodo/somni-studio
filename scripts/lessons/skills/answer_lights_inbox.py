"""The teacher's answer to data/home/teach/inbox/2026-12-01-lights.json: 37 variations of lights lessons that
Somni (k7) could not solve in self-practice (scripts/self_practice.py, 68/105 solved alone), written as lessons again.

What failed, read case by case:

* know-how questions turned into tool use (13): "can you guide me through changing a light bulb" switched lights off
  and on; "is a hot fitting normal?" looked at device states until it ran out of steps; "how do I reset a smart bulb?"
  got "Very good, sir." These lessons are no-tool: answer from what is known, change nothing;
* one of two lights done (dining, loft brighter), the wrong nursery light switched off after looking;
* the sun room lamp switched off through home_assist instead of asking which of the two lamps;
* an unavailable light reported, but through home_assist, without home_control (the lesson's goal asks for it);
* the attic error retried three times and reported as "not responding" instead of the error;
* "why is the driveway light not working" answered by switching it.

Not taught (the variation changed the request): "switch off the loft light" for both loft lights, "turn off the lamp
in the nursery" (there is a nursery lamp), "turn off the light in the sun room", the utility-room ones that dropped
"no, I meant" (the correction is the lesson), "cancel the setting" / "turn that feature off" / "stop the activation"
for "turn it back off", "I don't see it there" / "can't find it" for "it's not on though", and "can you turn on the
driveway light" (a request, not the question).

Writes lights-inbox-20261201.json beside this file; scripts/curriculum.py checks it with the lights exam, and
scripts/teach.py --no-builtin --lessons <it> turns it into practice turns for the skill pool.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

ASKS = {   # lesson id: the asks to teach it with (Somni's variations first, then the original kept)
    "L-dining-on": ["dining room lighting, turn it on", "dining room lights on please"],
    "L-brighter": ["increase the lighting in the loft", "the loft's too dim, brighten it up"],
    "L-nursery-off": ["shut down the light in the nursery room", "switch off the light in the nursery"],
    "L-which-sunroom": ["shut off the lamp in the sun room", "switch off the lamp in the sun room",
                        "turn off the lamp in the sun room"],
    "L-offline": ["please switch on the lamp in the utility room", "can you turn the utility room light on for me",
                  "can you get the utility room light on?"],
    "L-error-retry": ["activate the attic ceiling light", "switch the light in the attic to on",
                      "switch the attic light on"],
    "L-why-not": ["why is the driveway light not working", "why won't the driveway light come on?"],
    "L-change-bulb": ["can you guide me through changing a light bulb without risk",
                      "how do I change a light bulb safely?"],
    "L-breaker": ["The lights in half the house just turned off, what do I need to look at?",
                  "Half the lighting in the house just dimmed completely, what should I verify?",
                  "half the lights in the house just went off, what should I check?"],
    "L-flicker": ["why is the conservatory light switching on and off randomly",
                  "the lamp in the conservatory keeps turning on and off suddenly",
                  "why does the conservatory lamp keep flickering?"],
    "L-keeps-blowing": ["Why are the bulbs constantly failing in that outlet?",
                        "The lights in this fixture are burning out repeatedly, what's causing it?",
                        "Same spot keeps having bulbs fail, what's the reason?",
                        "bulbs keep blowing in the same fitting, why?"],
    "L-smart-reset": ["what's the process to reset my smart bulb", "how do I restart my smart bulb",
                      "how do I reset a smart bulb?"],
    "L-hot-fitting": ["The light in the living room feels extremely hot, is that typical?",
                      "I noticed the lamp in the kitchen is getting very warm, should I be concerned?",
                      "The bulb in the hallway is scorching hot, is that expected behavior?",
                      "the light fitting is really hot to touch, is that normal?"],
}


def main() -> int:
    lessons = {x["id"]: x for x in json.loads((HERE / "lights.json").read_text(encoding="utf-8"))}
    out = []
    for lid, asks in ASKS.items():
        again = dict(lessons[lid])
        again["id"] = f"{lid}-again"
        again["asks"] = asks
        out.append(again)
    (HERE / "lights-inbox-20261201.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    print(f"{len(out)} lessons, {sum(len(x['asks']) for x in out)} asks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
