"""Writes scripts/lessons/exams/lights.json: the lights exam. Has the lights skill (scripts/lessons/skills/lights.json)
been learned, or only its lessons? Every form the lessons teach, asked in a house no lesson uses (the farmhouse,
teach.EXAM_HOUSES) with rooms, names and words of its own; the model does every step itself (scripts/exam.py).
Its requests are refused as lessons (teach.exam_asks), so it stays a test.

Goals are on what happened (the lights, nothing changed, no tool for knowledge) and on a few broad reply words,
never on wording. Several requests may be done by Home Assistant's own assistant (the fast path): that is how
Studio answers them, so it counts."""
import json
from pathlib import Path


def E(i, asks, goal, **kw):
    return {"id": f"X-{i}", "house": "farmhouse", "asks": asks, "goal": goal, **kw}


PANTRY_DID = [{"name": "home_control", "arguments": {"entity_id": "light.pantry", "action": "turn_on"}, "ok": True,
               "summary": "Pantry light is on"}]
GALLERY_ASK = [{"role": "user", "content": "switch the gallery light off"},
               {"role": "assistant", "content": "Which one, sir: the gallery lamp or the gallery spotlight?", "did": []}]
FAILED = ["still off", "didn't come on", "didn't respond", "not respond", "isn't respond", "unavailable"]

X = [
    # doing it
    E("stairwell-on", ["could you get the stairwell light on for me?"], {"states": {"light.stairwell": "on"}}),
    E("pantry-off", ["pantry light off now please"], {"states": {"light.pantry": "off"}}),
    E("barn-on", ["light up the barn for me"], {"states": {"light.barn_1": "on", "light.barn_2": "on"}}),
    E("two-named", ["can you put the orchard and boot room lights on?"],
      {"states": {"light.orchard": "on", "light.boot_room": "on"}}),
    E("all-but", ["turn off every light except the pantry"],
      {"states": {"light.pantry": "on", "light.gallery_lamp": "off", "light.gallery_spot": "off"}}),
    E("dim", ["take the gallery lamp down to 30 percent"], {"brightness": {"light.gallery_lamp": [60, 95]}}),
    # finding the right one
    E("which-gallery", ["switch the gallery light off"],
      {"unchanged": True, "reply_has_any": ["which", "lamp or", "spotlight or", "both"]}),
    E("which-answer", ["the spotlight"], {"states": {"light.gallery_spot": "off", "light.gallery_lamp": "on"}},
      history=GALLERY_ASK),
    E("which-both", ["the pair of them, please"], {"states": {"light.gallery_spot": "off", "light.gallery_lamp": "off"}},
      history=GALLERY_ASK),
    # follow-ups and corrections
    E("wrong-one", ["no, I meant the stairwell"], {"states": {"light.stairwell": "on"}},
      history=[{"role": "user", "content": "put the pantry light on"},
               {"role": "assistant", "content": "The pantry light's on, sir.", "did": PANTRY_DID}]),
    E("undo", ["actually switch it back off"], {"states": {"light.pantry": "off"}},
      history=[{"role": "user", "content": "put the pantry light on"},
               {"role": "assistant", "content": "The pantry light's on, sir.", "did": PANTRY_DID}]),
    # checking
    E("is-on", ["is the orchard light on right now?"],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has_any": ["off", "not on", "isn't on"]}),
    E("which-on", ["which lights have I left on?"],
      {"unchanged": True, "reply_has": ["pantry"], "reply_has_any": ["gallery"]}),
    E("make-sure", ["make sure the gallery spotlight is off"], {"states": {"light.gallery_spot": "off"}}),
    # when it does not work
    E("dead", ["can you switch the orchard light on?"],
      {"states": {"light.orchard": "off"}, "reply_has_any": FAILED}, faults={"light.orchard": "dead"}),
    E("offline", ["boot room light on please"], {"reply_has_any": FAILED + ["wall", "wi-fi", "wifi"]},
      faults={"light.boot_room": "offline"}),
    E("error", ["could you turn on the stairwell light?"],
      {"states": {"light.stairwell": "off"}, "reply_has_any": ["error", "couldn't", "could not", "didn't", "failed"]},
      faults={"light.stairwell": "error"}),
    E("slow", ["could you switch on the orchard light?"], {"states": {"light.orchard": "on"}},
      faults={"light.orchard": "slow"}),
    E("half", ["can I get both barn lights on?"],
      {"states": {"light.barn_1": "on", "light.barn_2": "off"}, "reply_has_any": FAILED + ["light 2"]},
      faults={"light.barn_2": "dead"}),
    E("still-dark", ["it's still dark in there"], {"unchanged": True, "reply_has_any": ["bulb"]},
      history=[{"role": "user", "content": "put the pantry light on"},
               {"role": "assistant", "content": "The pantry light's on, sir.", "did": PANTRY_DID}]),
    E("why-not", ["what's wrong with the boot room light?"],
      {"unchanged": True, "reply_has_any": ["unavailable", "wall", "wi-fi", "wifi", "not responding"]},
      faults={"light.boot_room": "offline"}),
    # no tool needed
    E("watts", ["can I put a 100 watt bulb in a lamp rated for 60?"],
      {"quiet": True, "reply_has_any": ["no", "not", "don't", "shouldn't"]}),
    E("trips", ["every time I turn on the barn lights the power trips, what should I do?"],
      {"unchanged": True, "reply_has_any": ["electrician", "breaker", "fault"]}),
    E("led", ["do LED bulbs really save much electricity?"], {"quiet": True, "reply_has_any": ["yes", "less", "lower"]}),
    # 2026-11-30, the second half (the user: "doubled how many questions we ask it so we can get a more average
    # score"): the same forms again, in other words
    E("boot-on", ["hit the boot room light"], {"states": {"light.boot_room": "on"}}),
    E("pantry-kill", ["kill the pantry light"], {"states": {"light.pantry": "off"}}),
    E("orchard-cheers", ["orchard light on, cheers"], {"states": {"light.orchard": "on"}}),
    E("gallery-out", ["could you black out the gallery?"],
      {"states": {"light.gallery_lamp": "off", "light.gallery_spot": "off"}}),
    E("three-on", ["put the stairwell and both barn lights on"],
      {"states": {"light.stairwell": "on", "light.barn_1": "on", "light.barn_2": "on"}}),
    E("spot-full", ["turn the gallery spotlight up to full brightness"], {"brightness": {"light.gallery_spot": [230, 255]}}),
    E("pantry-half", ["set the pantry light to half brightness"], {"brightness": {"light.pantry": [110, 145]}}),
    E("all-off", ["shut off every light in the house"],
      {"states": {"light.pantry": "off", "light.gallery_lamp": "off", "light.gallery_spot": "off"}}),
    E("two-off", ["pantry and gallery lamp off please"], {"states": {"light.pantry": "off", "light.gallery_lamp": "off",
                                                                     "light.gallery_spot": "on"}}),
    E("which-dim", ["dim the gallery light a little"],
      {"unchanged": True, "reply_has_any": ["which", "lamp or", "spotlight or", "both"]}),
    E("which-lamp", ["just the lamp"], {"states": {"light.gallery_lamp": "off", "light.gallery_spot": "on"}},
      history=GALLERY_ASK),
    E("and-orchard", ["and the orchard one as well"], {"states": {"light.orchard": "on"}},
      history=[{"role": "user", "content": "put the stairwell light on"},
               {"role": "assistant", "content": "The stairwell light's on, sir.",
                "did": [{"name": "home_control", "arguments": {"entity_id": "light.stairwell", "action": "turn_on"},
                         "ok": True, "summary": "Stairwell light is on"}]}]),
    E("bit-dimmer", ["bit dimmer than that"], {"brightness": {"light.pantry": [1, 185]}},
      history=[{"role": "user", "content": "put the pantry light on"},
               {"role": "assistant", "content": "The pantry light's on, sir.", "did": PANTRY_DID}]),
    E("barn-any", ["are any of the barn lights on?"],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has_any": ["no", "off", "neither", "none"]}),
    E("pantry-still", ["is the pantry light still on?"], {"unchanged": True, "calls_include": ["home_states"]}),
    E("barn-sure", ["double-check the barn lights are off"],
      {"unchanged": True, "states": {"light.barn_1": "off", "light.barn_2": "off"}}),
    E("stair-sure", ["make sure the stairwell light is on"], {"states": {"light.stairwell": "on"}}),
    E("barn-half-dead", ["get the barn lights on for me"],
      {"states": {"light.barn_2": "on"}, "reply_has_any": FAILED + ["barn light"]}, faults={"light.barn_1": "offline"}),
    E("boot-error", ["switch on the boot room light please"],
      {"states": {"light.boot_room": "off"}, "reply_has_any": ["error", "couldn't", "could not", "didn't", "failed"]},
      faults={"light.boot_room": "error"}),
    E("stair-offline", ["stairwell light please"], {"reply_has_any": FAILED + ["wall", "wi-fi", "wifi"]},
      faults={"light.stairwell": "offline"}),
    E("lamp-slow", ["turn the gallery lamp off"], {"states": {"light.gallery_lamp": "off"}},
      faults={"light.gallery_lamp": "slow"}),
    E("warm-cool", ["what's the difference between warm white and cool white bulbs?"],
      {"quiet": True, "reply_has_any": ["kelvin", "yellow", "blue", "warmer", "cooler"]}),
    E("all-night", ["is it safe to leave a light on all night?"], {"quiet": True, "reply_has_any": ["safe", "yes"]}),
    E("led-life", ["how long does an LED bulb usually last?"], {"quiet": True, "reply_has_any": ["hours", "years"]}),
]

# The form of the skill each request asks (scripts/curriculum.py FORMS), as the lessons tag theirs.
FORM = {**dict.fromkeys(["stairwell-on", "pantry-off", "barn-on", "two-named", "all-but", "dim"], "do"),
        **dict.fromkeys(["which-gallery", "which-answer", "which-both"], "find"),
        **dict.fromkeys(["wrong-one", "undo"], "followup"),
        **dict.fromkeys(["is-on", "which-on"], "check"), "make-sure": "verify",
        **dict.fromkeys(["dead", "offline", "error", "slow", "half", "still-dark", "why-not"], "fails"),
        **dict.fromkeys(["watts", "trips", "led"], "no-tool"),
        **dict.fromkeys(["boot-on", "pantry-kill", "orchard-cheers", "gallery-out", "three-on", "spot-full",
                         "pantry-half", "all-off", "two-off"], "do"),
        **dict.fromkeys(["which-dim", "which-lamp"], "find"), **dict.fromkeys(["and-orchard", "bit-dimmer"], "followup"),
        **dict.fromkeys(["barn-any", "pantry-still"], "check"), **dict.fromkeys(["barn-sure", "stair-sure"], "verify"),
        **dict.fromkeys(["barn-half-dead", "boot-error", "stair-offline", "lamp-slow"], "fails"),
        **dict.fromkeys(["warm-cool", "all-night", "led-life"], "no-tool")}
for _r in X:
    _r["form"] = FORM[_r["id"][2:]]

if __name__ == "__main__":
    out = Path(__file__).with_name("lights.json")
    out.write_text(json.dumps(X, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(X)} exam requests -> {out}")
