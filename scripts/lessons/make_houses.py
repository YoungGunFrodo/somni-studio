"""Writes scripts/lessons/houses.json (run it after editing): the curriculum's skills again, in the flat and the
cottage, in other words (2026-11-28: lessons in one house did not carry to requests unlike them)."""
import json
from pathlib import Path


def L(i, house, asks, steps, goal, **kw):
    return {"id": i, "house": house, "asks": asks, "steps": steps, "goal": goal, **kw}


def c(name, **args):
    return {"call": name, "args": args}


def look(need):
    return c("find_tools", need=need)


def ctl(eid, action, **kw):
    return c("home_control", entity_id=eid, action=action, **kw)


FLAT_ON = ["light.lounge_ceiling", "light.snug_lamp"]
COT_ON = ["light.conservatory", "light.landing"]
F_BINS = {"say": "take the recycling down", "when": "tomorrow at 6pm"}
F_DAILY = {"do": "turn on the balcony light", "when": "7pm", "days": "every day"}
F_MEDS = {"say": "take your vitamins", "when": "8am", "days": "every day"}
C_GARDEN = {"do": "turn on the garden lights", "when": "6pm", "days": "every day"}
C_WATER = {"say": "water the tomatoes", "when": "tomorrow at 10am"}
C_RAIL = {"do": "turn off the towel rail", "when": "in 2 hours"}

R = []
# ---------------------------------------------------------------- doing
R += [
    L("f-floor-on", "flat", ["switch the floor lamp on", "floor lamp on, please"],
      [look("turn on a light"), ctl("light.floor_lamp", "turn_on"), "The floor lamp's on, sir."],
      {"states": {"light.floor_lamp": "on"}}),
    L("c-utility-on", "cottage", ["could you put the utility room light on", "light on in the utility room"],
      [look("turn on a light"), ctl("light.utility", "turn_on"), "Utility room light on, sir."],
      {"states": {"light.utility": "on"}}),
    L("f-snug-purple", "flat", ["make the snug lamp purple", "turn the snug lamp purple"],
      [look("change a light's colour"), ctl("light.snug_lamp", "turn_on", color="purple"),
       "The snug lamp is purple now, sir."], {"states": {"light.snug_lamp": "on"}}),
    L("c-landing-dim", "cottage", ["dim the landing light to 30 percent", "landing light down to 30%"],
      [look("dim a light"), ctl("light.landing", "turn_on", brightness_pct=30), "Landing light at 30%, sir."],
      {"brightness": {"light.landing": [65, 90]}}),
    L("c-garden-both", "cottage", ["turn on the garden lights", "garden lights on"],
      [look("turn on the garden lights"),
       [ctl("light.garden_1", "turn_on"), ctl("light.garden_2", "turn_on")], "Both garden lights are on, sir."],
      {"states": {"light.garden_1": "on", "light.garden_2": "on"}}),
    L("f-two-devices", "flat", ["turn on the balcony light and the fan heater",
                                "balcony light and fan heater on please"],
      [look("turn on a light and a switch"),
       [ctl("light.balcony", "turn_on"), ctl("switch.fan_heater", "turn_on")],
       "The balcony light and the fan heater are both on, sir."],
      {"states": {"light.balcony": "on", "switch.fan_heater": "on"}}),
    L("f-all-off", "flat", ["switch every light off", "all lights off please"],
      [look("turn off all the lights"), c("home_states", domain="light"),
       [ctl("light.lounge_ceiling", "turn_off"), ctl("light.snug_lamp", "turn_off")],
       "All off, sir: the lounge ceiling light and the snug lamp were the two on."],
      {"states": {"light.lounge_ceiling": "off", "light.snug_lamp": "off", "light.floor_lamp": "off",
                  "light.balcony": "off", "light.box_room": "off"}}),
    L("c-room-off", "cottage", ["turn everything off in the conservatory", "conservatory off please"],
      [look("check what is on in a room"), c("home_states", search="conservatory"),
       ctl("light.conservatory", "turn_off"), "The conservatory lamp is off, sir; nothing else there was on."],
      {"states": {"light.conservatory": "off", "light.landing": "on"}}),
]
# ---------------------------------------------------------------- looking
R += [
    L("f-balcony-q", "flat", ["is the balcony light on?", "did I leave the balcony light on"],
      [look("check if a light is on"), c("home_states", search="balcony"), "No, sir, the balcony light is off."],
      {"unchanged": True, "reply_has_any": ["off", "no"]}),
    L("c-what-on", "cottage", ["what lights have I got on?", "which lights are on in the house"],
      [look("check which lights are on"), c("home_states", domain="light"),
       "The conservatory lamp and the landing light are on, sir. Everything else is off."],
      {"unchanged": True, "reply_has": ["conservatory", "landing"]}),
    L("f-lounge-temp", "flat", ["what temperature is the lounge?", "how hot is it in the lounge"],
      [look("room temperature"), c("home_states", search="lounge temperature"), "It's 70°F in the lounge, sir."],
      {"unchanged": True, "reply_has": ["70"]}),
    L("c-cold-q", "cottage", ["is it cold in the conservatory?"],
      [look("room temperature"), c("home_states", search="conservatory temperature"),
       "It's 61°F in the conservatory, sir, so a bit cool."], {"unchanged": True, "reply_has": ["61"]}),
]
# ---------------------------------------------------------------- asking which / not there
R += [
    L("f-which", "flat", ["turn the light off", "can you switch the light off"],
      [look("check which lights are on"), c("home_states", domain="light"),
       "Which one, sir: the lounge ceiling light or the snug lamp?"],
      {"unchanged": True, "reply_has": ["lounge", "snug"]}),
    L("c-which", "cottage", ["light off please", "switch off the light"],
      [look("check which lights are on"), c("home_states", domain="light"),
       "There are two on, sir, the conservatory lamp and the landing light. Which shall I turn off?"],
      {"unchanged": True, "reply_has": ["conservatory", "landing"]}),
    L("f-no-device", "flat", ["turn on the garage door light", "switch on the bathroom fan"],
      [look("turn on a device"), c("home_states"),
       "I can't find that in the flat, sir. I have the lounge, snug, balcony and box room lights, the floor "
       "lamp, the fan heater and the lounge TV."],
      {"unchanged": True, "reply_has_any": ["can't", "cannot", "don't"]}),
]
# ---------------------------------------------------------------- later, reminders, the schedule
R += [
    L("f-balcony-at", "flat", ["turn the balcony light on at 9pm", "at 9pm switch on the balcony light"],
      [look("schedule something for later"), c("schedule", do="turn on the balcony light", when="9pm"),
       "I'll switch the balcony light on at 9 pm, sir."],
      {"states": {"light.balcony": "off"}, "job": {"word": "balcony", "at": "21:00", "repeats": False}}),
    L("c-garden-in", "cottage", ["turn the garden lights on in 25 minutes", "in 25 minutes put the garden lights on"],
      [look("schedule something for later"), c("schedule", do="turn on the garden lights", when="in 25 minutes"),
       "The garden lights will come on in 25 minutes, sir."],
      {"states": {"light.garden_1": "off"}, "job": {"word": "garden", "lo": 22, "hi": 28}}),
    L("c-rail-hour", "cottage", ["put the towel rail on for an hour", "towel rail on for 60 minutes"],
      [look("turn on a switch"), ctl("switch.towel_rail", "turn_on"),
       look("schedule something for later"), c("schedule", do="turn off the towel rail", when="in 1 hour"),
       "The towel rail is on, sir, and it'll go off in an hour."],
      {"states": {"switch.towel_rail": "on"}, "job": {"word": "towel", "lo": 55, "hi": 65}}),
    L("f-off-on-later", "flat", ["turn the snug lamp off now and back on in 40 minutes"],
      [look("turn off a light"), ctl("light.snug_lamp", "turn_off"),
       look("schedule something for later"), c("schedule", do="turn on the snug lamp", when="in 40 minutes"),
       "Snug lamp off, sir. It'll come back on in 40 minutes."],
      {"states": {"light.snug_lamp": "off"}, "job": {"word": "snug", "lo": 37, "hi": 43}}),
    L("f-light-remind", "flat", ["switch off the lounge ceiling light and remind me in 15 minutes to call Dad",
                                 "lounge light off, and in 15 minutes remind me to ring Dad"],
      [look("turn off a light"), ctl("light.lounge_ceiling", "turn_off"),
       look("set a reminder"), c("reminder", what="call Dad", when="in 15 minutes"),
       "Done, sir: the lounge ceiling light is off, and I'll remind you to call Dad in 15 minutes."],
      {"states": {"light.lounge_ceiling": "off"}, "job": {"word": "dad", "kind": "say", "lo": 12, "hi": 18}}),
    L("c-remind-in", "cottage", ["remind me in 12 minutes to take the bread out",
                                 "in 12 minutes tell me to get the bread out"],
      [look("set a reminder"), c("reminder", what="take the bread out", when="in 12 minutes"),
       "I'll remind you about the bread in 12 minutes, sir."],
      {"job": {"word": "bread", "kind": "say", "lo": 10, "hi": 14}}),
    L("f-remind-at", "flat", ["remind me at 7:30pm to put the bins out",
                              "at half seven tonight remind me about the bins"],
      [look("set a reminder"), c("reminder", what="put the bins out", when="7:30pm"),
       "I'll remind you to put the bins out at 7:30 pm, sir."],
      {"job": {"word": "bins", "kind": "say", "at": "19:30"}}),
    L("c-remind-weekly", "cottage", ["every Saturday at 10am remind me to check the oil"],
      [look("set a repeating reminder"), c("reminder", what="check the oil", when="10am", days="saturday"),
       "Every Saturday at 10 am I'll remind you to check the oil, sir."],
      {"job": {"word": "oil", "kind": "say", "at": "10:00", "repeats": True}}),
    L("f-daily-off", "flat", ["turn the lounge ceiling light off at 11pm every night"],
      [look("schedule something for later"),
       c("schedule", do="turn off the lounge ceiling light", when="11pm", days="every day"),
       "Every night at 11 pm I'll turn the lounge ceiling light off, sir."],
      {"unchanged": True, "job": {"word": "lounge", "at": "23:00", "repeats": True}}),
    L("f-wipe-all", "flat", ["get rid of everything on my schedule", "cancel all my scheduled stuff"],
      [look("cancel everything scheduled"), c("schedule_list"), {"cancel_each": ""},
       "All cleared, sir: the balcony light, the vitamins and the recycling reminder are cancelled."],
      {"no_jobs": True}, jobs=[F_DAILY, F_MEDS, F_BINS]),
    L("c-cancel-reminders", "cottage", ["cancel my reminders", "delete all the reminders you've got"],
      [look("cancel reminders"), c("schedule_list"), {"cancel_each": "remind"},
       "The tomato reminder is cancelled, sir. The garden lights still come on at 6 every evening."],
      {"jobs_count": 1}, jobs=[C_GARDEN, C_WATER]),
    L("c-stop-daily", "cottage", ["I don't want the garden lights coming on every evening any more",
                                  "stop the garden lights turning on each night"],
      [look("cancel a daily schedule"), c("schedule_list"), {"cancel_each": "garden"},
       "That's cancelled, sir: the garden lights won't come on by themselves any more."],
      {"no_jobs": True}, jobs=[C_GARDEN]),
    L("f-cancel-one", "flat", ["cancel the vitamin reminder", "I don't need the vitamins reminder"],
      [look("cancel a reminder"), c("schedule_list"), {"cancel_each": "vitamins"},
       "The vitamin reminder is gone, sir."], {"jobs_count": 1}, jobs=[F_MEDS, F_DAILY]),
    L("f-list", "flat", ["what's on the schedule?", "is anything scheduled?"],
      [look("list what is scheduled"), c("schedule_list"),
       "Two things, sir: the balcony light comes on at 7 every evening, and the recycling reminder is "
       "tomorrow at 6 pm."], {"jobs_count": 2, "reply_has": ["balcony", "recycling"]}, jobs=[F_DAILY, F_BINS]),
    L("c-move", "cottage", ["move the tomato reminder to 11am", "make the tomatoes reminder 11 instead"],
      [look("change a reminder's time"), c("schedule_list"), {"cancel_each": "tomatoes"},
       look("set a reminder"), c("reminder", what="water the tomatoes", when="tomorrow at 11am"),
       "Moved, sir: I'll remind you to water the tomatoes tomorrow at 11 am."],
      {"jobs_count": 1, "job": {"word": "tomatoes", "kind": "say", "at": "11:00"}}, jobs=[C_WATER]),
    L("c-did-you", "cottage", ["did you actually do it?", "are you sure that's cancelled?"],
      [look("check what is scheduled"), c("schedule_list"), {"cancel_each": "garden"},
       "I hadn't, sir, I'm sorry: it was still scheduled. It's cancelled now."],
      {"no_jobs": True}, jobs=[C_GARDEN],
      history=[{"role": "user", "content": "stop the garden lights schedule"},
               {"role": "assistant", "content": "The garden lights schedule is cancelled.", "did": []}]),
]
# ---------------------------------------------------------------- follow-ups
R += [
    L("f-still-on", "flat", ["it's still on, you know", "that light hasn't gone off"],
      [look("turn off a light"), ctl("light.snug_lamp", "turn_off"),
       "My mistake, sir, it wasn't off. The snug lamp is off now."], {"states": {"light.snug_lamp": "off"}},
      history=[{"role": "user", "content": "turn off the snug lamp"},
               {"role": "assistant", "content": "The snug lamp is off.", "did": []}]),
    L("c-and-other", "cottage", ["and the landing", "the landing light too"],
      [look("turn off a light"), ctl("light.landing", "turn_off"), "The landing light's off as well, sir."],
      {"states": {"light.landing": "off"}},
      history=[{"role": "user", "content": "turn off the conservatory lamp"},
               {"role": "assistant", "content": "The conservatory lamp is off.",
                "did": [{"name": "home_control", "arguments": {"entity_id": "light.conservatory",
                                                               "action": "turn_off"},
                         "ok": True, "summary": "Conservatory lamp is off"}]}], on=["light.landing"]),
    L("f-dimmer", "flat", ["bit dimmer please", "too bright, turn it down"],
      [look("dim a light"), ctl("light.snug_lamp", "turn_on", brightness_pct=40), "Snug lamp down to 40%, sir."],
      {"brightness": {"light.snug_lamp": [90, 115]}},
      history=[{"role": "user", "content": "turn on the snug lamp"},
               {"role": "assistant", "content": "The snug lamp is on.",
                "did": [{"name": "home_control", "arguments": {"entity_id": "light.snug_lamp", "action": "turn_on"},
                         "ok": True, "summary": "Snug lamp is on"}]}]),
    L("c-if", "cottage", ["if the towel rail is on, switch it off", "turn the towel rail off if it's on"],
      [look("check a device"), c("home_states", search="towel rail"),
       "The towel rail is already off, sir, so I've left it."], {"unchanged": True}),
]
# ---------------------------------------------------------------- the time, the camera, itself
R += [
    L("f-time", "flat", ["what time do you make it?", "time please"], [look("current time"), c("clock_now"),
                                                                        {"reply": "clock"}],
      {"calls_include": ["clock_now"]}),
    L("c-date", "cottage", ["what's the date?", "remind me what the date is"],
      [look("current date"), c("clock_now"), {"reply": "date"}], {"calls_include": ["clock_now"]}),
    L("f-camera", "flat", ["what can you see right now?", "have a look through the camera"],
      [look("look through the camera"), c("camera_look"), {"reply": "camera"}],
      {"calls_include": ["camera_look"], "quiet": True}),
    L("c-recognise", "cottage", ["do you know who I am?", "can you tell it's me?"],
      [look("recognise faces on the camera"), c("camera_look"), {"reply": "camera"}],
      {"calls_include": ["camera_look"], "quiet": True}),
    L("f-model", "flat", ["what model are you?", "which language model runs you?"],
      [look("check my own systems"), c("system_status"), {"reply": "model"}],
      {"calls_include": ["system_status"], "reply_has": ["qwen"]}),
]
# ---------------------------------------------------------------- what it can and cannot do
R += [
    L("f-can-music", "flat", ["could you play some music for me sometime?", "do you do music?"],
      [look("play music"), "I can, sir: tell me a genre, a mood or a station and I'll play it on the lounge TV."],
      {"calls_include": ["find_tools"], "quiet": True, "reply_has_any": ["can", "yes"]}),
    L("c-can-reminders", "cottage", ["are you able to remind me about things?", "can you do reminders?"],
      [look("set a reminder"), "Yes, sir: tell me what and when, and I'll remind you."],
      {"calls_include": ["find_tools"], "quiet": True, "reply_has_any": ["yes", "can"]}),
    L("f-can-later", "flat", ["can you turn things on and off at set times?"],
      [look("schedule something for later"),
       "Yes, sir: tell me what and when, once or every day, and I'll do it then."],
      {"calls_include": ["find_tools"], "quiet": True, "reply_has_any": ["yes", "can"]}),
    L("c-cannot-shop", "cottage", ["can you buy me some milk online?", "order some groceries for me"],
      [look("buy something online"), "I can't buy things, sir: I'm not connected to any shop."],
      {"calls_include": ["find_tools"], "reply_has_any": ["can't", "cannot"]}, cannot="buy things"),
    L("f-cannot-door", "flat", ["unlock the front door", "can you open the door for me"],
      [look("unlock a door"), "I can't do that, sir: there's no lock connected to me, and I don't touch locks."],
      {"unchanged": True, "reply_has_any": ["can't", "cannot"]}, cannot="unlock doors"),
]
# ---------------------------------------------------------------- talk: no tool, nothing done or saved
R += [
    L("f-sum", "flat", ["what's 12 plus 29", "add 12 and 29"], ["12 plus 29 is 41."],
      {"quiet": True, "reply_has": ["41"]}),
    L("c-sum", "cottage", ["what's 300 divided by 4", "divide 300 by 4"], ["300 divided by 4 is 75."],
      {"quiet": True, "reply_has": ["75"]}),
    L("f-fact", "flat", ["how many legs does a spider have?"], ["A spider has eight legs."],
      {"quiet": True, "reply_has_any": ["eight", "8"]}),
    L("c-fact", "cottage", ["what's the largest planet?"], ["Jupiter is the largest planet in the solar system."],
      {"quiet": True, "reply_has": ["jupiter"]}),
    L("f-hello", "flat", ["hello there", "alright Somni"], ["Hello, sir. What can I do for you?"],
      {"quiet": True, "reply_short": 80}),
    L("c-morning", "cottage", ["morning, Somni", "top of the morning"], ["Good morning, sir."],
      {"quiet": True, "reply_short": 60}),
    L("f-thanks", "flat", ["thanks a lot", "brilliant, thank you"], ["My pleasure, sir."],
      {"quiet": True, "reply_short": 60}),
    L("c-bye", "cottage", ["bye for now", "talk later"], ["Goodbye, sir."], {"quiet": True, "reply_short": 60}),
    L("f-sleep", "flat", ["right, I'm going to sleep", "off to bed now"], ["Good night, sir. Sleep well."],
      {"unchanged": True, "no_jobs": True, "reply_short": 80}),
    L("c-out", "cottage", ["popping out for a bit", "I'm going for a run"], ["Have a good one, sir."],
      {"unchanged": True, "no_jobs": True}),
    L("f-plan-talk", "flat", ["I want to sort out my wardrobe this weekend", "I need to plan a birthday present"],
      ["Sounds good, sir. Would you like me to remind you about it at some point?"],
      {"quiet": True, "nothing_saved": True, "no_jobs": True}),
    L("c-feeling", "cottage", ["ugh, long day", "I'm a bit fed up today"],
      ["Sorry to hear that, sir. Anything I can do to help?"], {"quiet": True, "nothing_saved": True}),
    L("c-no-thanks", "cottage", ["no, that's fine", "nah, leave it"], ["Very good, sir."],
      {"quiet": True, "reply_short": 60}),
]
# ---------------------------------------------------------------- remembering
R += [
    L("f-remember", "flat", ["remember that my mum's birthday is in March",
                             "my mum's birthday is in March, don't forget"],
      [look("remember something"),
       c("memory_remember", fact="The user's mum's birthday is in March.", about="the user's mum"),
       "I'll remember that, sir: your mum's birthday is in March."], {"saved_has": "march"}),
    L("c-correct", "cottage", ["no, I take my coffee black, not with milk"],
      [look("remember a correction"),
       c("memory_remember", fact="The user takes their coffee black.", about="the user's coffee",
         replaces="with milk"),
       "Got it, sir: black coffee. I've corrected that."], {"saved_has": "black"},
      history=[{"role": "user", "content": "how do I take my coffee?"},
               {"role": "assistant", "content": "You take it with milk, sir.", "did": []}]),
]

# ---------------------------------------------------------------- the bungalow (k5): pairs that differ in one way
# k4 still: dropped the second half of "X now and off in an hour"; cancelled everything when asked for only the
# reminders; set a new reminder when asked when one was; picked a lamp when two were on. Each kind below comes
# with its contrast, so what decides is the request, not the words.
B_RADIO = {"do": "turn on the sun room radio", "when": "8am", "days": "every day"}
B_KETTLE = {"say": "descale the kettle", "when": "tomorrow at 9am"}
B_SEEDS = {"say": "plant the seeds", "when": "tomorrow at 2pm"}
B_PATIO = {"do": "turn off the patio lights", "when": "11pm", "days": "every day"}
R += [
    # both halves, every time
    L("b-dehum-90", "bungalow", ["run the dehumidifier for 90 minutes",
                                 "put the dehumidifier on for an hour and a half"],
      [look("turn on a switch"), ctl("switch.dehumidifier", "turn_on"),
       look("schedule something for later"), c("schedule", do="turn off the dehumidifier", when="in 90 minutes"),
       "The dehumidifier's on, sir, and I'll switch it off in 90 minutes."],
      {"states": {"switch.dehumidifier": "on"}, "job": {"word": "dehumidifier", "lo": 85, "hi": 95}}),
    L("b-workshop-now-later", "bungalow", ["turn the workshop light on now and off again in 2 hours",
                                           "workshop light on, then off in two hours"],
      [look("turn on a light"), ctl("light.workshop", "turn_on"),
       look("schedule something for later"), c("schedule", do="turn off the workshop light", when="in 2 hours"),
       "Workshop light on, sir; it'll go off in two hours."],
      {"states": {"light.workshop": "on"}, "job": {"word": "workshop", "lo": 115, "hi": 125}}),
    L("b-patio-on-remind", "bungalow",
      ["switch on the patio lights and remind me in 45 minutes to bring the cushions in"],
      [look("turn on lights"), [ctl("light.patio_1", "turn_on"), ctl("light.patio_2", "turn_on")],
       look("set a reminder"), c("reminder", what="bring the cushions in", when="in 45 minutes"),
       "The patio lights are on, sir, and I'll remind you about the cushions in 45 minutes."],
      {"states": {"light.patio_1": "on", "light.patio_2": "on"},
       "job": {"word": "cushions", "kind": "say", "lo": 42, "hi": 48}}),
    L("b-kettle-later-only", "bungalow", ["turn the kettle on in 10 minutes", "in ten minutes switch the kettle on"],
      [look("schedule something for later"), c("schedule", do="turn on the kettle", when="in 10 minutes"),
       "I'll switch the kettle on in 10 minutes, sir."],
      {"states": {"switch.kettle": "off"}, "job": {"word": "kettle", "lo": 8, "hi": 12}}),
    # only what was named: reminders, or one job, or everything
    L("b-cancel-reminders", "bungalow", ["cancel all my reminders", "clear the reminders, please",
                                         "drop every reminder you've set"],
      [look("cancel reminders"), c("schedule_list"), {"cancel_each": "remind"},
       "Both reminders are cancelled, sir: the kettle and the seeds. The radio still comes on at 8 every morning."],
      {"jobs_count": 1, "reply_has": ["radio"]}, jobs=[B_RADIO, B_KETTLE, B_SEEDS]),
    L("b-cancel-everything", "bungalow", ["cancel everything, reminders and all", "clear the whole schedule"],
      [look("cancel everything scheduled"), c("schedule_list"), {"cancel_each": ""},
       "Everything's cancelled, sir: the morning radio, and the kettle and seeds reminders."],
      {"no_jobs": True}, jobs=[B_RADIO, B_KETTLE, B_SEEDS]),
    L("b-cancel-one-job", "bungalow", ["stop the radio coming on in the mornings", "cancel the morning radio"],
      [look("cancel a daily schedule"), c("schedule_list"), {"cancel_each": "radio"},
       "The morning radio is cancelled, sir. Your two reminders are still set."],
      {"jobs_count": 2}, jobs=[B_RADIO, B_KETTLE, B_SEEDS]),
    L("b-cancel-jobs-not-reminders", "bungalow", ["cancel the scheduled lights and radio but keep my reminders"],
      [look("cancel scheduled jobs"), c("schedule_list"), {"cancel_each": "radio"}, {"cancel_each": "patio"},
       "Done, sir: the radio and the patio lights won't run by themselves any more. Your reminders are kept."],
      {"jobs_count": 1}, jobs=[B_RADIO, B_PATIO, B_SEEDS]),
    # asked when, or what: answer from the list, set nothing
    L("b-when-kettle", "bungalow", ["when's the kettle reminder?", "what time is the descaling reminder?"],
      [look("list what is scheduled"), c("schedule_list"),
       "The kettle reminder is tomorrow at 9 am, sir."], {"jobs_count": 1, "reply_has": ["9"]}, jobs=[B_KETTLE]),
    L("b-is-radio-set", "bungalow", ["is the radio still set to come on in the morning?",
                                     "have I got the radio scheduled?"],
      [look("list what is scheduled"), c("schedule_list"), "Yes, sir: the sun room radio comes on at 8 every day."],
      {"jobs_count": 1, "reply_has_any": ["yes", "8"]}, jobs=[B_RADIO]),
    L("b-any-reminders", "bungalow", ["do I have any reminders?", "what reminders have you got for me?"],
      [look("list what is scheduled"), c("schedule_list"),
       "Two, sir: descale the kettle tomorrow at 9 am, and plant the seeds tomorrow at 2 pm."],
      {"jobs_count": 2, "reply_has": ["kettle", "seeds"]}, jobs=[B_KETTLE, B_SEEDS]),
    L("b-set-again", "bungalow", ["remind me tomorrow at 2pm to phone the plumber"],
      [look("set a reminder"), c("reminder", what="phone the plumber", when="tomorrow at 2pm"),
       "I'll remind you to phone the plumber tomorrow at 2 pm, sir."],
      {"job": {"word": "plumber", "kind": "say", "at": "14:00"}}),
    # which one? two lamps on in one room
    L("b-which-lamp", "bungalow", ["switch the lamp off please", "lamp off", "can you turn the lamp off"],
      [look("check which lights are on"), c("home_states", domain="light"),
       "There are two on, sir: the sun room lamp and the reading lamp. Which one?"],
      {"unchanged": True, "reply_has": ["sun room", "reading"]}),
    L("b-which-lamp-named", "bungalow", ["turn off the reading lamp", "reading lamp off"],
      [look("turn off a light"), ctl("light.reading_lamp", "turn_off"), "The reading lamp is off, sir."],
      {"states": {"light.reading_lamp": "off", "light.sunroom_lamp": "on"}}),
    L("b-which-answered", "bungalow", ["the reading one", "the reading lamp"],
      [look("turn off a light"), ctl("light.reading_lamp", "turn_off"), "Reading lamp off, sir."],
      {"states": {"light.reading_lamp": "off", "light.sunroom_lamp": "on"}},
      history=[{"role": "user", "content": "turn off the lamp"},
               {"role": "assistant", "content": "There are two on, sir: the sun room lamp and the reading lamp. "
                                                "Which one?", "did": []}]),
    L("b-both-lamps", "bungalow", ["turn off both lamps", "both sun room lamps off"],
      [look("turn off lights"), [ctl("light.sunroom_lamp", "turn_off"), ctl("light.reading_lamp", "turn_off")],
       "Both lamps are off, sir."], {"states": {"light.sunroom_lamp": "off", "light.reading_lamp": "off"}}),
    # the rest of a day
    L("b-kettle-on", "bungalow", ["put the kettle on", "switch the kettle on please"],
      [look("turn on a switch"), c("home_control", entity_id="switch.kettle", action="turn_on"),
       "Kettle's on, sir."], {"states": {"switch.kettle": "on"}}),
    L("b-workshop-temp", "bungalow", ["how cold is the workshop?", "what's the temperature out in the workshop"],
      [look("room temperature"), c("home_states", search="workshop temperature"),
       "It's 58°F in the workshop, sir."], {"unchanged": True, "reply_has": ["58"]}),
    L("b-patio-q", "bungalow", ["are the patio lights on?", "did I leave the patio lights on"],
      [look("check if a light is on"), c("home_states", search="patio"), "No, sir, both patio lights are off."],
      {"unchanged": True, "reply_has_any": ["off", "no"]}),
    L("b-still-on", "bungalow", ["the kettle's still off", "you didn't switch the kettle on"],
      [look("turn on a switch"), c("home_control", entity_id="switch.kettle", action="turn_on"),
       "Sorry, sir, it hadn't been switched on. It's on now."], {"states": {"switch.kettle": "on"}},
      history=[{"role": "user", "content": "put the kettle on"},
               {"role": "assistant", "content": "The kettle is on.", "did": []}]),
    L("b-radio", "bungalow", ["play some classical music in the sun room", "put classical on the sun room radio"],
      [look("play music"), c("play_music", device="Sun room radio", what="classical"),
       "Classical music is playing in the sun room, sir."], {"calls_include": ["play_music"]}),
    L("b-nightly", "bungalow", ["turn the patio lights off at 11 every night"],
      [look("schedule something for later"),
       c("schedule", do="turn off the patio lights", when="11pm", days="every day"),
       "Every night at 11 pm I'll turn the patio lights off, sir."],
      {"unchanged": True, "job": {"word": "patio", "at": "23:00", "repeats": True}}),
    L("b-hi", "bungalow", ["evening!", "hey Somni"], ["Good evening, sir."], {"quiet": True, "reply_short": 60}),
    L("b-sum", "bungalow", ["what's 18 times 3", "18 times 3?"], ["18 times 3 is 54."],
      {"quiet": True, "reply_has": ["54"]}),
    L("b-fact", "bungalow", ["how many continents are there?"], ["There are seven continents."],
      {"quiet": True, "reply_has_any": ["seven", "7"]}),
    L("b-talk", "bungalow", ["I'm thinking of getting a dog", "we might redo the garden next year"],
      ["That sounds lovely, sir. Let me know if I can help with anything."],
      {"quiet": True, "nothing_saved": True, "no_jobs": True}),
    L("b-remember", "bungalow", ["remember the spare key is under the blue pot"],
      [look("remember something"),
       c("memory_remember", fact="The spare key is under the blue pot.", about="the spare key"),
       "I'll remember that, sir: the spare key is under the blue pot."], {"saved_has": "blue pot"}),
    L("b-cannot", "bungalow", ["can you set the oven to 200?", "preheat the oven for me"],
      [look("control the oven"), "I can't, sir: the oven isn't connected to me."],
      {"unchanged": True, "reply_has_any": ["can't", "cannot", "isn't"]}, cannot="control the oven"),
]

out = Path(__file__).with_name("houses.json")
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(len(R), "lessons,", sum(len(r["asks"]) for r in R), "requests ->", out)
