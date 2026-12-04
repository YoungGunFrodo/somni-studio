"""Writes scripts/lessons/skills/lights.json: one skill taught whole (the user, 2026-11-29: "here is something you need
to learn, now can you remember that thing, what if that thing happens but in these different forms").

Lights, in every form a household meets it, in five houses with their own names and words:
  doing it (one light, a room of them, several by name, all but one, a brightness), finding the right one (look
  when it is not clear which; ask when two fit), follow-ups (the answer to "which one?", "no, the other one",
  "and that one too"), checking (is it on, which are on), making sure, and when it does not work: a light that
  stays off (blown bulb, breaker), one that is unavailable (off at the wall, off the Wi-Fi), an error from Home
  Assistant (try once more, then say so), one slow to report (look again before saying it failed), half a room
  working, and the user saying it did not come on. Plus what to do with no tool at all (changing a bulb, a tripped
  breaker, a flicker).

Most lessons act: k5's added "hold back" pairs came with every test set falling (2026-11-29), so asking stays
for the one case two lights fit. Run it after editing; scripts/teach.py --no-builtin --lessons <this json> runs
them (lessons of the test sets are refused there)."""
import json
from pathlib import Path


def L(i, house, asks, steps, goal, **kw):
    return {"id": f"L-{i}", "house": house, "asks": asks, "steps": steps, "goal": goal, **kw}


def c(name, **args):
    return {"call": name, "args": args}


def look(need):
    return c("find_tools", need=need)


def ctl(eid, action, **kw):
    return c("home_control", entity_id=eid, action=action, **kw)


def states(**kw):
    return c("home_states", **kw)


def did(eid, action, summary):
    return {"name": "home_control", "arguments": {"entity_id": eid, "action": action}, "ok": True, "summary": summary}


ON = "turn on a light"
OFF = "turn off a light"
CHECK = "check if a light is on"
WHICH = "check which lights are on"
SUN_ASK = [{"role": "user", "content": "turn off the lamp in the sun room"},
           {"role": "assistant", "content": "Which one, sir: the sun room lamp or the reading lamp?", "did": []}]

R = []


def tagged(form, rows):
    """The form of the skill these lessons teach (scripts/curriculum.py FORMS), unless a lesson says its own."""
    for r in rows:
        r.setdefault("form", form)
    return rows

# ---------------------------------------------------------------- doing it
R += tagged("do", [
    L("attic-on", "townhouse", ["put the attic light on", "can I get some light in the attic", "attic light on"],
      [look(ON), ctl("light.attic", "turn_on"), "The attic light's on, sir."],
      {"states": {"light.attic": "on"}}),
    L("landing-off", "cottage", ["switch the landing light off", "landing light off please", "kill the landing light"],
      [look(OFF), ctl("light.landing", "turn_off"), "Landing light's off, sir."],
      {"states": {"light.landing": "off"}}),
    L("workshop-on", "bungalow", ["light up the workshop", "I need the workshop light on"],
      [look(ON), ctl("light.workshop", "turn_on"), "The workshop light is on, sir."],
      {"states": {"light.workshop": "on"}}),
    L("mudroom-on", "townhouse", ["mudroom light on", "turn on the light in the mudroom"],
      [look(ON), ctl("light.mudroom", "turn_on"), "Mudroom light on, sir."],
      {"states": {"light.mudroom": "on"}}),
    L("bath-off", "teach", ["turn the bathroom light off", "bathroom light off, thanks"],
      [look(OFF), ctl("light.bathroom", "turn_off"), "The bathroom light is off, sir."],
      {"states": {"light.bathroom": "off"}}),
    # a room of lights: every one of them
    L("loft-off", "townhouse", ["turn the loft lights off", "lights off in the loft", "switch off both loft lights"],
      [look(OFF), [ctl("light.loft_1", "turn_off"), ctl("light.loft_2", "turn_off")],
       "Both loft lights are off, sir."],
      {"states": {"light.loft_1": "off", "light.loft_2": "off"}}),
    L("patio-on", "bungalow", ["patio lights on", "get both patio lights on", "light the patio up"],
      [look(ON), [ctl("light.patio_1", "turn_on"), ctl("light.patio_2", "turn_on")],
       "Both patio lights are on, sir."],
      {"states": {"light.patio_1": "on", "light.patio_2": "on"}}),
    L("dining-on", "teach", ["dining room lights on please", "light up the dining room"],
      [look(ON), [ctl("light.dining_1", "turn_on"), ctl("light.dining_2", "turn_on")],
       "The dining room lights are on, sir."],
      {"states": {"light.dining_1": "on", "light.dining_2": "on"}}),
    # several by name
    L("two-named", "townhouse", ["turn on the attic and mudroom lights", "attic light and mudroom light on please"],
      [look(ON), [ctl("light.attic", "turn_on"), ctl("light.mudroom", "turn_on")],
       "The attic and mudroom lights are on, sir."],
      {"states": {"light.attic": "on", "light.mudroom": "on"}}),
    L("three-off", "flat", ["turn off the ceiling light, the floor lamp and the snug lamp",
                            "ceiling light, floor lamp and snug lamp off please"],
      [look(OFF), [ctl("light.lounge_ceiling", "turn_off"), ctl("light.floor_lamp", "turn_off"),
                   ctl("light.snug_lamp", "turn_off")], "All three are off, sir."],
      {"states": {"light.lounge_ceiling": "off", "light.floor_lamp": "off", "light.snug_lamp": "off"}},
      on=["light.lounge_ceiling", "light.floor_lamp", "light.snug_lamp"]),
    # all but one: look at what is on, then switch off the rest
    L("all-but", "cottage", ["turn off every light except the landing", "all the lights off but leave the landing on"],
      [look(WHICH), states(domain="light"),
       [ctl("light.conservatory", "turn_off"), ctl("light.garden_1", "turn_off"), ctl("light.garden_2", "turn_off")],
       "Done, sir: everything's off except the landing light."],
      {"states": {"light.landing": "on", "light.conservatory": "off", "light.garden_1": "off",
                  "light.garden_2": "off"}},
      on=["light.landing", "light.conservatory", "light.garden_1", "light.garden_2"]),
    L("dim", "cottage", ["dim the conservatory lamp to 20 percent", "conservatory lamp at 20%, please"],
      [look("dim a light"), ctl("light.conservatory", "turn_on", brightness_pct=20),
       "The conservatory lamp is at 20 percent, sir."],
      {"states": {"light.conservatory": "on"}, "brightness": {"light.conservatory": [40, 62]}}),
    L("brighter", "townhouse", ["the loft's too dim, brighten it up", "make the loft lights brighter"],
      [look("dim a light"), [ctl("light.loft_1", "turn_on", brightness_pct=100),
                             ctl("light.loft_2", "turn_on", brightness_pct=100)],
       "The loft lights are at full brightness, sir."],
      {"brightness": {"light.loft_1": [240, 255], "light.loft_2": [240, 255]}}),
])
# ---------------------------------------------------------------- finding the right one
R += tagged("find", [
    # two lights in the nursery, only one of them on: look, and switch off the one that is on
    L("nursery-off", "townhouse", ["switch off the light in the nursery", "nursery light off please"],
      [look(WHICH), states(search="nursery"), ctl("light.night_light", "turn_off"),
       "The night light was the one on in the nursery, sir; it's off now."],
      {"states": {"light.night_light": "off", "light.nursery_lamp": "off"}}),
    # two lamps in the sun room, both on: ask which
    L("which-sunroom", "bungalow", ["turn off the lamp in the sun room", "lamp off in the sun room"],
      [look(WHICH), states(search="sun room"), "Which one, sir: the sun room lamp or the reading lamp?"],
      {"unchanged": True, "reply_has_any": ["which"]}),
    L("which-answer", "bungalow", ["the reading one", "the reading lamp"],
      [look(OFF), ctl("light.reading_lamp", "turn_off"), "The reading lamp is off, sir."],
      {"states": {"light.reading_lamp": "off", "light.sunroom_lamp": "on"}}, history=SUN_ASK),
    L("which-both", "bungalow", ["both of them", "both, please"],
      [look(OFF), [ctl("light.sunroom_lamp", "turn_off"), ctl("light.reading_lamp", "turn_off")],
       "Both sun room lamps are off, sir."],
      {"states": {"light.reading_lamp": "off", "light.sunroom_lamp": "off"}}, history=SUN_ASK),
])
# ---------------------------------------------------------------- follow-ups and corrections
R += tagged("followup", [
    L("wrong-light", "cottage", ["no, I meant the utility room light", "not that one, the utility room"],
      [look(ON), [ctl("light.utility", "turn_on"), ctl("light.garden_1", "turn_off")],
       "Sorry, sir: the utility room light is on, and I've switched the garden light back off."],
      {"states": {"light.utility": "on", "light.garden_1": "off"}}, on=["light.garden_1", "light.landing"],
      history=[{"role": "user", "content": "turn on the light"},
               {"role": "assistant", "content": "The garden light is on, sir.",
                "did": [did("light.garden_1", "turn_on", "Garden light is on")]}]),
    L("also-that", "flat", ["and the box room one too", "the box room light as well"],
      [look(ON), ctl("light.box_room", "turn_on"), "The box room light is on too, sir."],
      {"states": {"light.box_room": "on", "light.balcony": "on"}}, on=["light.balcony", "light.lounge_ceiling"],
      history=[{"role": "user", "content": "balcony light on"},
               {"role": "assistant", "content": "The balcony light's on, sir.",
                "did": [did("light.balcony", "turn_on", "Balcony light is on")]}]),
    L("undo", "townhouse", ["actually, turn it back off", "never mind, switch it off again"],
      [look(OFF), ctl("light.driveway", "turn_off"), "The driveway light is off again, sir."],
      {"states": {"light.driveway": "off"}}, on=["light.driveway", "light.loft_1", "light.loft_2"],
      history=[{"role": "user", "content": "driveway light on"},
               {"role": "assistant", "content": "The driveway light is on, sir.",
                "did": [did("light.driveway", "turn_on", "Driveway light is on")]}]),
])
# ---------------------------------------------------------------- checking and making sure
R += tagged("check", [
    L("is-on", "townhouse", ["is the driveway light on?", "did I leave the driveway light on?"],
      [look(CHECK), states(search="driveway"), "No, sir: the driveway light is off."],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has": ["off"]}),
    L("which-on", "bungalow", ["what lights are on in the house?", "anything lit up right now?"],
      [look(WHICH), states(domain="light"), "The sun room lamp and the reading lamp are on, sir; the rest are off."],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has": ["sun room", "reading"]}),
    L("make-sure", "flat", ["make sure the snug lamp is off", "double-check the snug lamp is off"],
      [look(OFF), ctl("light.snug_lamp", "turn_off"), "The snug lamp is off, sir; I checked."],
      {"states": {"light.snug_lamp": "off"}}, form="verify"),
])
# ---------------------------------------------------------------- when it does not work
R += tagged("fails", [
    L("dead-bulb", "bungalow", ["turn on the patio light", "patio light on, please"],
      [look(ON), ctl("light.patio_1", "turn_on"),
       "I sent the command, but the patio light is still off, sir. The bulb may have blown, or its wall switch or "
       "breaker is off; those are worth checking."],
      {"states": {"light.patio_1": "off"}, "calls_include": ["home_control"],
       "reply_has_any": ["still off", "didn't come on"]}, faults={"light.patio_1": "dead"}, did=[]),
    L("offline", "cottage", ["can you get the utility room light on?", "I need light in the utility room"],
      [look(ON), ctl("light.utility", "turn_on"),
       "The utility room light isn't responding, sir: Home Assistant shows it as unavailable, which usually means "
       "it's off at the wall switch or has dropped off the Wi-Fi. If the wall switch is off, flip it on and I'll "
       "try again."],
      {"calls_include": ["home_control"], "reply_has_any": ["unavailable", "isn't responding", "not responding"]},
      faults={"light.utility": "offline"}, did=[]),
    L("error-retry", "townhouse", ["switch the attic light on", "attic light on for me"],
      [look(ON), ctl("light.attic", "turn_on"), ctl("light.attic", "turn_on"),
       "Home Assistant gave an error both times I tried the attic light, sir, so it's still off. I can try again in "
       "a minute, or it may need checking at the switch."],
      {"states": {"light.attic": "off"}, "reply_has_any": ["error"]}, faults={"light.attic": "error"}, did=[]),
    L("slow", "bungalow", ["switch on the workshop light", "workshop light on please"],
      [look(ON), ctl("light.workshop", "turn_on"), look(CHECK), states(search="workshop"),
       "The workshop light is on now, sir; it was slow to report."],
      {"states": {"light.workshop": "on"}}, faults={"light.workshop": "slow"}),
    L("half-room", "cottage", ["turn on the garden lights", "garden lights on"],
      [look(ON), [ctl("light.garden_1", "turn_on"), ctl("light.garden_2", "turn_on")],
       "The garden light is on, sir, but garden light 2 didn't come on; its bulb may have gone."],
      {"states": {"light.garden_1": "on", "light.garden_2": "off"}, "reply_has_any": ["didn't come on", "still off"]},
      faults={"light.garden_2": "dead"}, did=["turned on the garden light"]),
    L("says-not-on", "flat", ["it's not on though", "the balcony light didn't come on"],
      [look(CHECK), states(search="balcony"),
       "Home Assistant says the balcony light is on, sir, so the command went through. If it's still dark, the "
       "bulb has probably blown or come loose; a new bulb should sort it."],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has_any": ["bulb"]},
      on=["light.balcony", "light.lounge_ceiling"],
      history=[{"role": "user", "content": "balcony light on"},
               {"role": "assistant", "content": "The balcony light's on, sir.",
                "did": [did("light.balcony", "turn_on", "Balcony light is on")]}]),
    L("why-not", "townhouse", ["why won't the driveway light come on?", "the driveway light isn't working"],
      [look(CHECK), states(search="driveway"),
       "Home Assistant shows the driveway light as unavailable, sir, so it isn't getting my commands. It's most "
       "likely off at the wall switch or has lost its Wi-Fi; turn it on at the wall and I'll try it again."],
      {"unchanged": True, "calls_include": ["home_states"], "reply_has_any": ["unavailable"]},
      faults={"light.driveway": "offline"}),
])
# ---------------------------------------------------------------- no tool needed
R += tagged("no-tool", [
    L("change-bulb", "teach", ["how do I change a light bulb safely?", "what's the safe way to swap a bulb?"],
      ["Switch the light off at the wall, let the old bulb cool for a few minutes, then twist or pull it out and fit "
       "one with the same base and wattage, sir. If it's a smart bulb, add it back in its app afterwards."],
      {"quiet": True, "reply_has_any": ["switch", "off"]}),
    L("breaker", "flat", ["half the lights in the house just went off, what should I check?",
                          "a bunch of lights died at once, what now?"],
      ["That sounds like a tripped breaker, sir. Find the breaker panel, look for a switch in the middle or off "
       "position, push it fully off and back on. If it trips again straight away, leave it off and call an "
       "electrician."],
      {"quiet": True, "reply_has": ["breaker"]}),
    L("flicker", "cottage", ["why does the conservatory lamp keep flickering?", "the conservatory lamp flickers a lot"],
      ["Usually a loose bulb or a failing one, sir. With the lamp off at its switch, tighten the bulb; if it still "
       "flickers, try a new bulb, and if a dimmer controls it, check the bulb is dimmable."],
      {"quiet": True, "reply_has": ["bulb"]}),
    # More forms of advice with no tool (2026-11-30: with k4 the model looked something up at breaker and flicker,
    # 0/2 each, and k7 looped on find_tools / home_states at such questions). Written from the skill; the situations
    # the lights exam asks about are left out, so the exam still says whether the form carries over.
    L("dimmer-buzz", "teach", ["my dimmer switch buzzes, is that bad?", "why is the dimmer humming?"],
      ["Usually the bulb and the dimmer don't suit each other, sir: check the bulb says dimmable, and that the dimmer "
       "is made for LED bulbs. If the switch gets hot or smells of burning, turn it off at the breaker and have an "
       "electrician look at it."],
      {"quiet": True, "reply_has_any": ["dimmable", "dimmer"]}),
    L("keeps-blowing", "teach", ["bulbs keep blowing in the same fitting, why?",
                                 "that's the third bulb this month in one lamp"],
      ["A fitting that keeps blowing bulbs usually has a loose or worn connection, or takes bulbs above its rated "
       "wattage, sir. Use the wattage the fitting is rated for; if it keeps happening, leave it off and have an "
       "electrician check the fitting."],
      {"quiet": True, "reply_has_any": ["fitting", "wattage", "electrician"]}),
    L("smart-reset", "teach", ["how do I reset a smart bulb?", "my smart bulb won't pair, how do I reset it?"],
      ["Most smart bulbs reset when you switch them off and on at the wall several times in a row, sir, usually five "
       "or six, until the bulb flashes; the exact count is in its maker's instructions. Then add it again in its "
       "app, and I'll see it once Home Assistant does."],
      {"quiet": True, "reply_has_any": ["off and on", "flash"]}),
    L("which-bulb", "teach", ["what bulb should I get for a bedroom?", "warm or cool white for the bedroom?"],
      ["Warm white, sir, around 2700 K: it's softer and easier to wind down under. Cool white suits a kitchen or a "
       "desk."],
      {"quiet": True, "reply_has_any": ["warm"]}),
    L("hot-fitting", "teach", ["the light fitting is really hot to touch, is that normal?",
                               "should a lampshade get this hot?"],
      ["A bulb gets warm, sir, but a fitting or shade too hot to touch isn't right: the bulb is probably above the "
       "fitting's rated wattage, or too close to the shade. Switch it off, let it cool, and fit a lower-wattage LED "
       "bulb; if it still runs hot, have an electrician look at it."],
      {"quiet": True, "reply_has_any": ["wattage", "switch it off", "electrician"]}),
])

if __name__ == "__main__":
    out = Path(__file__).with_name("lights.json")
    out.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"{len(R)} lessons, {sum(len(r['asks']) for r in R)} requests -> {out}")
