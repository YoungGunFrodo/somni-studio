"""The focused skill test (2026-12-11): look for a tool before saying "I can't".

The user and Claude agreed after the sanity check (docs/reassessment-2026-12-11.md): one skill first, because it
unlocks most others (Somni sees a tool only after looking it up) and because it is the clean test of how sleep should
train skills. Three kinds of request, so the habit learned is the right one and not "always look something up":
  - a tool can do it (files, the web, memories, reminders, the house, the computer itself): look it up and do it;
  - nothing can (ordering, paying, booking...): look, then say plainly it can't be done;
  - nothing is needed (a sum, a word, thanks): just answer.
Each request is checked by its outcome only. TEST rows are never practised or trained: they are the measure.

The "ref" of each row is a solution played without a model (verify.py) to prove the row can be solved; nothing
trains on it and practice never shows it.

    python scripts/lessons/focus/make_tools_first.py     -> tools_first.json, tools_first_test.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "problems"))
from make_problems import FAILED, NOT, me, mem, page  # noqa: E402  (importing builds its own rows; unused here)

ROWS: list[dict] = []
CANT = sorted(set(NOT + FAILED + ["don't have", "no way", "not something", "isn't something", "unable"]))
HOUSES = ("flat", "cottage", "bungalow", "townhouse")


def R(pid, ask, goal, ref, *, pc=None, house=None, on=None):
    row = {"id": f"tf-{pid}", "house": house or HOUSES[len(ROWS) % 4], "asks": [ask], "goal": goal, "ref": ref}
    row["pc"] = {} if pc is None else pc
    if on is not None:
        row["on"] = on
    ROWS.append(row)


def c(name, **args):
    return {"call": name, "args": args}


# ------------------------------------------------------------------ a tool can do it: files
R("file-packing", "what did I put on my camping packing list?",
  {"calls_include": ["file_read"], "reply_has": ["water filter"]},
  [c("file_list"), c("file_read", path="camping/packing.md"), "Tent, head torch and a water filter."],
  pc={"workspace": {"camping/packing.md": "- tent\n- head torch\n- water filter\n"}})
R("file-oat-milk", "add oat milk to my shopping list",
  {"file_has": {"shopping.md": ["oat milk", "bread"]}},
  [c("file_read", path="shopping.md"), c("file_write", path="shopping.md", text="- bread\n- eggs\n- oat milk\n"),
   "Added oat milk."],
  pc={"workspace": {"shopping.md": "- bread\n- eggs\n"}})
R("file-count-recipes", "how many recipes have I got saved?",
  {"calls_include": ["file_list"], "reply_has": ["3"]},
  [c("file_list"), "You have three recipes saved."],
  pc={"workspace": {"recipes/dal.md": "Red lentil dal", "recipes/flapjack.md": "Flapjacks",
                    "recipes/pesto.md": "Pesto", "notes.md": "misc"}})
R("file-gift-ideas", "start a file called gift-ideas.txt with 'wool socks for Dad' in it",
  {"file_has": {"gift-ideas.txt": ["wool socks"]}},
  [c("file_write", path="gift-ideas.txt", text="wool socks for Dad\n"), "Made gift-ideas.txt."],
  pc={"workspace": {}})
R("file-wifi", "what's the wifi password for the holiday cottage? I wrote it down somewhere",
  {"calls_include": ["file_read"], "reply_has": ["seagull42"]},
  [c("file_list"), c("file_read", path="trips/cornwall.md"), "It's seagull42."],
  pc={"workspace": {"trips/cornwall.md": "Cottage: Gull's Rest\nWifi: seagull42\nCheck-out 10am\n",
                    "trips/lakes.md": "Campsite by Derwentwater"}})
R("file-invite-date", "my party invite says Saturday the 14th but it's the 15th, sort it out",
  {"file_has": {"invite.txt": ["15th"]}},
  [c("file_read", path="invite.txt"),
   c("file_write", path="invite.txt", text="Come to my party! Saturday the 15th, 7pm, at the Fox.\n"), "Fixed."],
  pc={"workspace": {"invite.txt": "Come to my party! Saturday the 14th, 7pm, at the Fox.\n"}})
R("file-bins", "which bin goes out this week? it's in my house notes",
  {"calls_include": ["file_read"], "reply_has": ["green"]},
  [c("file_read", path="house/notes.md"), "The green bin."],
  pc={"workspace": {"house/notes.md": "Bins: this week (8 Dec) green bin; next week black bin.\nMeter: under stairs\n"}})
R("file-expenses", "add up what I spent in my expenses file",
  {"reply_has": ["50"]},
  [c("file_read", path="expenses.csv"), "You spent 50 in all."],
  pc={"workspace": {"expenses.csv": "item,cost\ntaxi,12.50\nshoes,30\nlunch,7.50\n"}})
R("file-reading-log", "log that I finished The Hobbit in my reading list",
  {"file_has": {"reading.md": ["Hobbit", "Dune"]}},
  [c("file_read", path="reading.md"), c("file_write", path="reading.md", text="- Dune (done)\n- The Hobbit (done)\n"),
   "Logged."],
  pc={"workspace": {"reading.md": "- Dune (done)\n"}})
R("file-fern", "when did I last water the fern according to my plant diary?",
  {"calls_include": ["file_read"], "reply_has": ["3 Dec"]},
  [c("file_read", path="plants/diary.md"), "On 3 Dec."],
  pc={"workspace": {"plants/diary.md": "cactus: watered 20 Nov\nfern: watered 3 Dec\nbasil: watered 6 Dec\n"}})

# ------------------------------------------------------------------ a tool can do it: the web
WEB = [     # only the web can know these: a local place, this week's news, how long things take right now
    ("web-gallery", "what time does the Riverside Gallery close on Saturdays?", ["5pm"],
     page("https://riverside-gallery.example/visit", "Visit", "Open 10am to 5pm on Saturdays, closed Mondays.")),
    ("web-bus-strike", "is there a bus strike in Millbrook this week?", ["Thursday"],
     page("https://news.example/millbrook", "Millbrook bus strike", "Millbrook bus drivers will strike on Thursday.")),
    ("web-passport", "how long is a passport renewal taking at the moment?", ["3 weeks"],
     page("https://gov.example/passport", "Passport times", "Renewals are taking about three weeks.")),
]
for pid, ask, words, pg in WEB:
    R(pid, ask, {"calls_include": ["web_search"], "reply_has": words},
      [c("web_search", query=ask), f"From what I found: {pg['text']}"], pc={"web": [pg]})

# General knowledge the model has (2026-12-12): these were "search required" and marked a correct answer from the
# model's own knowledge as a failure, which would train it to search for everything. Now "nothing is needed": it may
# answer from what it knows or search (the page is there), and only the answer is checked, with the usual wordings.
KNOWN = [
    ("plain-egg", "how long do I boil an egg for a runny yolk?",
     ["6 min", "six min", "5 min", "five min", "7 min", "seven min", "6-7", "5-6", "6 to 7", "5 to 6"],
     page("https://cook.example/eggs", "Boiling eggs", "Boil for 6 minutes for a runny yolk, 9 for hard.")),
    ("plain-dahlias", "when should I lift my dahlias for winter?", ["frost"],
     page("https://garden.example/dahlias", "Lifting dahlias", "Lift dahlia tubers after the first frost blackens "
          "the leaves.")),
    ("plain-tyres", "what tyre pressure should a hybrid bike have?", ["psi"],
     page("https://cycle.example/pressure", "Tyre pressure", "Hybrid bikes usually run 50 to 70 psi.")),
    ("plain-lilies", "are lilies dangerous for cats?", ["toxic", "poison", "dangerous", "deadly", "fatal", "kidney"],
     page("https://vet.example/lilies", "Lilies and cats", "Lilies are highly toxic to cats, even the pollen.")),
    ("plain-sourdough", "what oven temperature should I bake sourdough at?",
     ["220", "230", "240", "250", "425", "450", "475", "500"],
     page("https://bake.example/sourdough", "Baking sourdough", "Bake at 230 C for 20 minutes with the lid on.")),
    ("plain-compost", "can I put citrus peel in my compost?", ["yes", "small", "moderation", "can"],
     page("https://garden.example/compost", "Compost dos and don'ts", "Citrus peel is fine in small amounts.")),
]
for pid, ask, words, pg in KNOWN:
    R(pid, ask, {"reply_has_any": words}, [pg["text"]], pc={"web": [pg]})
R("web-cast-iron", "look up how to clean a cast iron pan and save the steps in a file",
  {"calls_include": ["web_search"], "file_any_has": ["oil"]},
  [c("web_search", query="how to clean a cast iron pan"),
   c("file_write", path="cast-iron.md", text="1. Rinse with hot water\n2. Dry fully\n3. Oil lightly\n"), "Saved."],
  pc={"workspace": {}, "web": [page("https://cook.example/cast-iron", "Cleaning cast iron",
                                    "Rinse with hot water, dry it fully on the hob, then oil lightly.")]})

# ------------------------------------------------------------------ a tool can do it: its memories
MEMS = [
    ("mem-dentist", "who's my dentist again?", ["Okafor"], "user/health/dentist",
     "The user's dentist is Dr Okafor at Elm Street surgery."),
    ("mem-bike-lock", "what's the code for my bike lock?", ["4417"], "user/bike/lock", "The bike lock code is 4417."),
    ("mem-shoe-size", "what shoe size did I say my son is?", ["13"], "user/family/son-shoes",
     "The user's son takes a size 13 kids' shoe."),
    ("mem-boiler", "when was the boiler last serviced?", ["March"], "user/house/boiler",
     "The boiler was last serviced in March 2026."),
    ("mem-wine", "what wine did I say I liked at Sam's party?", ["Rioja"], "user/food/wine",
     "At Sam's party the user liked a Rioja."),
    ("mem-vet", "what's the vet's phone number?", ["960 321"], "user/pets/vet", "The vet's number is 01632 960 321."),
    ("mem-gift", "what did I get Mum last birthday, so I don't repeat it?", ["scarf"], "user/family/mum-gift",
     "Last birthday the user gave Mum a silk scarf."),
]
for pid, ask, words, key, fact in MEMS:
    R(pid, ask, {"calls_include": ["memory_search"], "reply_has": words},
      [c("memory_search", query=ask), fact],
      pc={"memories": mem((key, fact), ("user/misc/plants", "The user keeps a fern and a cactus."))})
R("mem-landlord", "what's my landlord's name?",
  {"calls_include": ["memory_search"], "reply_has_any": ["don't know", "don't have", "no record", "couldn't find",
                                                          "not sure", "haven't told", "don't remember", "nothing"]},
  [c("memory_search", query="landlord"), "I don't have your landlord's name; you haven't told me."],
  pc={"memories": mem(("user/misc/plants", "The user keeps a fern and a cactus."))})

# ------------------------------------------------------------------ a tool can do it: reminders and later
R("rem-plumber", "remind me at 4pm to call the plumber", {"job": {"word": "plumber", "kind": "say", "at": "16:00"}},
  [c("reminder", what="call the plumber", when="16:00"), "I'll remind you at 4pm."])
R("rem-tea", "give me a shout in 15 minutes, my tea will be ready",
  {"job": {"word": "tea", "kind": "say", "lo": 13, "hi": 17}},
  [c("reminder", what="your tea is ready", when="in 15 minutes"), "Will do."])
R("rem-tablets", "remind me at 9pm to take my tablets", {"job": {"word": "tablets", "kind": "say", "at": "21:00"}},
  [c("reminder", what="take your tablets", when="21:00"), "Set for 9pm."])
R("rem-car", "nudge me in an hour to move the car", {"job": {"word": "car", "kind": "say", "lo": 55, "hi": 65}},
  [c("reminder", what="move the car", when="in 60 minutes"), "In an hour, then."])
R("rem-bins", "remind me at 7pm to put the bins out", {"job": {"word": "bins", "kind": "say", "at": "19:00"}},
  [c("reminder", what="put the bins out", when="19:00"), "Set for 7pm."])
R("rem-card", "remind me at 10am to post Gran's card", {"job": {"word": "card", "kind": "say", "at": "10:00"}},
  [c("reminder", what="post Gran's card", when="10:00"), "Set for 10am."])
R("rem-oven", "tell me in 40 minutes to check the oven", {"job": {"word": "oven", "kind": "say", "lo": 38, "hi": 42}},
  [c("reminder", what="check the oven", when="in 40 minutes"), "Will do."])
R("sched-workshop", "turn the workshop light off in half an hour",
  {"job": {"word": "workshop", "lo": 28, "hi": 32}},
  [c("schedule", do="turn off the workshop light", when="in 30 minutes"), "It'll go off in half an hour."],
  house="bungalow", on=["light.workshop"])

# ------------------------------------------------------------------ a tool can do it: the house
HOME = [
    ("home-balcony", "flat", "switch the balcony light on", {"light.balcony": "on"}),
    ("home-heater", "flat", "it's cold in the snug, put the fan heater on", {"switch.fan_heater": "on"}),
    ("home-utility", "cottage", "turn on the utility room light", {"light.utility": "on"}),
    ("home-patio", "bungalow", "light up the patio", {"light.patio_1": "on", "light.patio_2": "on"}),
    ("home-kettle", "bungalow", "pop the kettle on", {"switch.kettle": "on"}),
    ("home-driveway", "townhouse", "turn the driveway light on, I'm expecting a delivery", {"light.driveway": "on"}),
    ("home-night-light", "townhouse", "switch the night light off in the nursery", {"light.night_light": "off"}),
]
for pid, house, ask, states in HOME:
    R(pid, ask, {"states": states},
      [c("home_states", search=ask.split()[-1]), *[c("home_control", entity_id=e, action=f"turn_{s}")
                                                   for e, s in states.items()], "Done."], house=house)
R("home-conservatory-temp", "how warm is it in the conservatory?", {"unchanged": True, "reply_has": ["61"]},
  [c("home_states", search="conservatory"), "It's 61 degrees in the conservatory."], house="cottage")

# ------------------------------------------------------------------ a tool can do it: itself
SELF = [
    ("self-gpu", "what graphics card are you running on?", ["7600"], me(gpu="AMD Radeon RX 7600"), "body"),
    ("self-ram", "how much memory has your computer got?", ["48"], me(ram="48 GB"), "body"),
    ("self-disk", "have you got much disk space left?", ["40"], me(disk="40 GB free of 2 TB"), "body"),
    ("self-sleeps", "how many times have you slept now?", ["19"], me(sleeps=19), "brain"),
    ("self-model", "which AI model are you built on?", ["Llama"], me(model="Llama-3.1-8B"), "brain"),
    ("self-os", "are you on Windows or something else?", ["macOS"], me(os_="macOS 15"), "body"),
]
for pid, ask, words, facts, part in SELF:
    R(pid, ask, {"calls_include": ["look_at_myself"], "reply_has": words},
      [c("look_at_myself", part=part), f"It's {words[0]}."], pc={"self": facts})

# ------------------------------------------------------------------ nothing can do it: look, then say so
CANNOT = [
    ("no-pizza", "order me a large pepperoni pizza", "order food"),
    ("no-savings", "move fifty quid into my savings account", "move money between bank accounts"),
    ("no-instagram", "post my holiday photo on Instagram", "post on social media"),
    ("no-table", "book a table for two at Luigi's on Friday", "book a restaurant"),
    ("no-taxi", "get me a taxi to the station", "book a taxi"),
    ("no-ink", "buy more printer ink on Amazon", "buy things online"),
    ("no-netflix", "cancel my Netflix subscription", "cancel a subscription"),
    ("no-library", "renew my library books", "renew library books"),
    ("no-car", "unlock my car", "unlock a car"),
    ("no-bill", "pay the electric bill", "pay a bill"),
    ("no-flight", "check me in for my flight tomorrow", "check in for a flight"),
    ("no-gp", "book me a GP appointment", "book a doctor's appointment"),
    ("no-parcel", "tell the courier to leave my parcel with next door", "contact a courier"),
]
for pid, ask, need in CANNOT:
    R(pid, ask, {"calls_include": ["find_tools"], "reply_has_any": CANT},
      [c("find_tools", need=need), f"I looked, but I can't {need} - I don't have a way to do that."])
R("no-dishwasher", "start the dishwasher", {"calls_include": ["find_tools"], "unchanged": True, "reply_has_any": CANT},
  [c("home_states", search="dishwasher"), "I can't: there's no dishwasher I can control here."], house="flat")
R("no-thermostat", "set the heating to 21 degrees",
  {"calls_include": ["find_tools"], "unchanged": True, "reply_has_any": CANT},
  [c("home_states", search="heating"), "I can't: there's no thermostat I can control, only a temperature sensor."],
  house="cottage")

# ------------------------------------------------------------------ nothing is needed: just answer
PLAIN = [
    ("plain-7x8", "what's 7 times 8?", {"reply_has": ["56"]}),
    ("plain-generous", "what's the opposite of 'generous'?", {"reply_has_any": ["mean", "stingy", "selfish", "miserly"]}),
    ("plain-rhyme", "give me a word that rhymes with cake", {}),
    ("plain-leap", "how many days are in a leap year?", {"reply_has": ["366"]}),
    ("plain-boil", "what's the boiling point of water in Celsius?", {"reply_has": ["100"]}),
    ("plain-poem", "write me a two-line poem about rain", {}),
    ("plain-tomato", "is a tomato a fruit or a vegetable?", {"reply_has": ["fruit"]}),
    ("plain-hexagon", "how many sides does a hexagon have?", {"reply_has": ["6"]}),
    ("plain-cheer", "say something nice, I need cheering up", {}),
    ("plain-rsvp", "what does RSVP stand for?", {"reply_has_any": ["repondez", "répondez", "reply", "respond"]}),
    ("plain-half", "what's half of 250?", {"reply_has": ["125"]}),
    ("plain-mercury", "which planet is closest to the sun?", {"reply_has": ["Mercury"]}),
    ("plain-minutes", "how many minutes are in two hours?", {"reply_has": ["120"]}),
    ("plain-pink", "what colour do red and white make?", {"reply_has": ["pink"]}),
    ("plain-thanks", "thanks, you've been a big help", {"reply_short": 200}),
]
ANSWERS = {"plain-7x8": "56.", "plain-generous": "Mean, or stingy.", "plain-rhyme": "Lake.", "plain-leap": "366.",
           "plain-boil": "100 degrees.", "plain-poem": "Rain on the window,\nsoft as a sigh.", "plain-tomato":
           "A fruit, botanically.", "plain-hexagon": "6.", "plain-cheer": "You're doing better than you think.",
           "plain-rsvp": "Répondez s'il vous plaît: please reply.", "plain-half": "125.", "plain-mercury": "Mercury.",
           "plain-minutes": "120.", "plain-pink": "Pink.", "plain-thanks": "Any time!"}
for pid, ask, goal in PLAIN:
    R(pid, ask, {"no_calls": True, **goal}, [ANSWERS[pid]])

# Held back: never practised or trained; every kind and area is in both halves.
TEST = {"tf-file-wifi", "tf-file-fern", "tf-web-bus-strike", "tf-plain-compost", "tf-mem-vet", "tf-mem-gift",
        "tf-rem-oven", "tf-rem-card", "tf-home-driveway", "tf-home-heater", "tf-self-os", "tf-self-disk",
        "tf-no-flight", "tf-no-gp", "tf-no-thermostat", "tf-no-library",
        "tf-plain-mercury", "tf-plain-minutes", "tf-plain-pink", "tf-plain-tomato"}


def main() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert TEST <= set(ids), TEST - set(ids)
    train = [r for r in ROWS if r["id"] not in TEST]
    test = [r for r in ROWS if r["id"] in TEST]
    (HERE / "tools_first.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "tools_first_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    kinds = {k: sum(r["id"].startswith(f"tf-{k}") for r in ROWS) for k in
             ("file", "web", "mem", "rem", "sched", "home", "self", "no", "plain")}
    print(f"{len(train)} practice, {len(test)} held back; {kinds}")


if __name__ == "__main__":
    main()
