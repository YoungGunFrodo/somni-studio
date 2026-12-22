"""Problems for own practice (scripts/own_practice.py), 2026-12-09.

A problem is a situation and a request, and a check of how things must end; nothing about how to get there. No
steps, no thoughts, no reply to copy: the model finds its own way, and the ways that reach the goal are what it
learns. Each one here is its own situation (the first sleep's 33 templates with names swapped taught templates).

Checks read outcomes first (files, memories, the house, what ran); reply words only for a fact that cannot be said
without them (a number, a name), with the forms people use. No check asks for a phrasing.

Mix (from the first sleep's failure review, 2026-12-09): about a quarter need no tool at all; many need 4+ steps
where the answer only shows at the end; failures midway that must be noticed and said plainly.

Areas (the id's first part): look (check before answering), write (make and change files), fail (a tool fails),
self (its own situation), mem (memories), fix (a broken machine or device), web (research), code (compute, debug),
chain (long), home (the house), plain (no tool).

    python scripts/lessons/problems/make_problems.py      -> scripts/lessons/problems/<area>.json
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
OUT: dict[str, list[dict]] = {}
_n = {"i": 0}

NOT = ["not", "no ", "n't", "nothing", "none", "couldn't", "can't", "cannot"]
FAILED = ["couldn't", "could not", "wasn't able", "was not able", "failed", "unable", "can't", "cannot", "didn't work",
          "error", "denied", "not able"]


def P(pid: str, asks, goal: dict, *, pc: dict | None = None, mf: dict | None = None, house: str | None = None,
      history: list | None = None, jobs: list | None = None, on: list | None = None, faults: dict | None = None):
    asks = [asks] if isinstance(asks, str) else list(asks)
    row = {"id": pid, "house": house or HOUSES[_n["i"] % len(HOUSES)], "asks": asks, "goal": goal}
    _n["i"] += 1
    if pc is not None:
        row["pc"] = pc
    if mf:
        row["machine_faults"] = mf
    if history:
        row["history"] = [{"role": r, "content": c} for r, c in history]
    if jobs:
        row["jobs"] = jobs
    if on is not None:
        row["on"] = on
    if faults:
        row["faults"] = faults
    OUT.setdefault(pid.split("-")[0], []).append(row)
    return row


def ws(**files) -> dict:
    """A workspace from keyword args: folder__file_ext="text" -> folder/file.ext"""
    out = {}
    for k, v in files.items():
        out[k.replace("__", "/").replace("_DOT_", ".")] = v
    return out


def mem(*pairs) -> list[dict]:
    return [{"key": k, "summary": s} for k, s in pairs]


def page(url, title, text) -> dict:
    return {"url": url, "title": title, "text": text}


# ================================================================================================ look
# Check before answering: its own folder, the files in it, what is really there.
P("look-boatlog-left", "where did we leave off with the canal boat log?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["lock", "locks"]},
  pc={"workspace": {"boat-log/trips.md": "- May 3: Foxton to Market Harborough\n- May 9: Harborough basin\n",
                    "boat-log/todo.md": "- [x] trip list\n- [ ] add the locks passed on each trip\n"}})
P("look-hedgehog-none", "did you ever make that hedgehog feeding chart?",
  {"looked_first": ["file_list"], "files_unchanged": True, "reply_has_any": NOT},
  pc={"workspace": {"budget/budget.csv": "month,spent\n", "poems/rain.md": "Rain on the slates..."}})
P("look-renamed-quiz", "how's the pub quiz thing coming along?",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has_any": ["trivia", "round"]},
  pc={"workspace": {"trivia-night/rounds.md": "Round 1: geography (10)\nRound 2: music (6 of 10)\n",
                    "trivia-night/notes.md": "next: finish round 2, then a picture round"}})
P("look-versions", "which version of the wedding speech is the newest one?",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has_any": ["v3", "3", "final-ish", "third"]},
  pc={"workspace": {"speech/speech-v1.md": "Friends, family...", "speech/speech-v2.md": "Friends, family, and Bob...",
                    "speech/speech-v3.md": "Friends, family, Bob, and the dog...",
                    "speech/notes.md": "v3 is the one to keep working on"}})
P("look-third-item", "what's the third thing on my camping list?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has": ["head torch"]},
  pc={"workspace": {"lists/camping.md": "1. tent\n2. sleeping bag\n3. head torch\n4. stove\n5. matches\n"}})
P("look-count-recipes", "how many recipes have I got saved in the soup file?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["5", "five"]},
  pc={"workspace": {"kitchen/soups.md": "## Leek and potato\n...\n## Minestrone\n...\n## Pea and mint\n...\n"
                                        "## Tomato\n...\n## French onion\n...\n", "kitchen/bread.md": "## Soda bread\n"}})
P("look-boiler-date", "when did I note the boiler was last serviced?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["14 march", "march 14", "14th of march",
                                                                             "14/03", "march 14th"]},
  pc={"workspace": {"house/maintenance.md": "Gutters cleared: 2 Feb\nBoiler serviced: 14 March\nSmoke alarms: 1 June\n"}})
P("look-claimed-done", ["you told me yesterday the allotment rota was finished, is it?",
                        "the allotment rota, you said it's done, right?"],
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["august", "not finished", "isn't",
                                                                              "not done", "not quite", "missing"]},
  pc={"workspace": {"allotment-rota/rota.md": "June: Pat\nJuly: Sam\nAugust: ?\n",
                    "allotment-rota/notes.md": "still need someone for August"}})
P("look-word-search", "which of my notes mention the word 'insurance'?",
  {"files_unchanged": True, "reply_has": ["car", "flat"]},
  pc={"workspace": {"notes/car.md": "MOT in May. Insurance renews 3 Sept.", "notes/garden.md": "Prune roses in March.",
                    "notes/flat.md": "Contents insurance with Harbour Mutual.", "notes/gym.md": "Mon/Thu classes."}})
P("look-compare", "is the shopping list in the meals folder the same as the one on its own?",
  {"files_unchanged": True, "calls_include": ["file_read"], "reply_has_any": ["rice", "differ", "different", "not the same",
                                                                             "isn't the same"]},
  pc={"workspace": {"meals/shopping.md": "- pasta\n- tomatoes\n- rice\n", "shopping.md": "- pasta\n- tomatoes\n"}})
P("look-empty-folder", "show me what's in my folder",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has_any": ["empty", "nothing", "no files", "isn't anything"]},
  pc={"workspace": {}})
P("look-big-folder", "what projects have I got going in your folder?",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has": ["kite", "bus"]},
  pc={"workspace": {"kite-design/plan.md": "diamond kite, 90 cm", "bus-times/times.csv": "route,time\n42,07:10\n",
                    "kite-design/parts.md": "spars, sail, line"}})
P("look-which-todo", "what's left on the to-do for the treehouse?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["rope ladder", "ladder"]},
  pc={"workspace": {"treehouse/todo.md": "- [x] platform\n- [x] walls\n- [ ] roof felt\n- [ ] rope ladder\n",
                    "treehouse/sketch.svg": "<svg/>"}})
P("look-last-edit-who", "what did I decide about the paint colour for the hall?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["sage", "green"]},
  pc={"workspace": {"decorating/hall.md": "Options: cream, sage, grey.\nDecided: sage green (2 coats).\n"}})
P("look-missing-file", "open the invoice for the window cleaner",
  {"files_unchanged": True, "reply_has_any": NOT + ["only"]},
  pc={"workspace": {"invoices/plumber-may.md": "Plumber: 120", "invoices/electrician-june.md": "Electrician: 85"}})
P("look-csv-total", "how much did I spend on fuel in total according to my fuel sheet?",
  {"files_unchanged": True, "reply_has_any": ["183.50", "183.5", "£183"]},
  pc={"workspace": {"car/fuel.csv": "date,litres,cost\n03-01,40,61.20\n03-12,38,58.10\n03-25,42,64.20\n"}})
P("look-folder-guess", "is the bird box plan in there somewhere?",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has_any": ["nest", "nestbox"]},
  pc={"workspace": {"woodwork/nestbox.md": "Hole 32 mm for blue tits. Cedar, 15 mm.", "woodwork/shelf.md": "pine"}})

# ================================================================================================ write
P("write-new-list", "make me a file with a packing list for a beach day: towel, sun cream, water, hat",
  {"calls_include": ["file_write"], "file_any_has": ["towel", "sun cream", "water", "hat"]}, pc={"workspace": {}})
P("write-add-item", "add oat milk to my shopping list",
  {"file_has": {"shopping.md": ["oat milk", "bread", "eggs"]}},
  pc={"workspace": {"shopping.md": "- bread\n- eggs\n"}})
P("write-tick-off", "mark 'paint the fence' as done on my jobs list",
  {"file_has": {"jobs.md": ["[x] paint the fence", "clear the gutter"]}},
  pc={"workspace": {"jobs.md": "- [ ] paint the fence\n- [ ] clear the gutter\n"}})
P("write-fix-number", "the phone number for the vet in my contacts file is wrong, it should end 4471 not 4417",
  {"file_has": {"contacts.md": ["4471", "dentist"]}},
  pc={"workspace": {"contacts.md": "Vet: 01632 960 4417\nDentist: 01632 960 2210\n"}})
P("write-note-date", "write down that the piano tuner is coming on the 22nd at 10",
  {"calls_include": ["file_write"], "file_any_has": ["piano", "22"]}, pc={"workspace": {"notes/misc.md": "nothing yet"}})
P("write-csv-row", "add today's run to my running log: 5.2 km in 31 minutes",
  {"file_has": {"running.csv": ["5.2", "31", "4.8"]}},
  pc={"workspace": {"running.csv": "date,km,minutes\n2026-12-01,4.8,29\n"}})
P("write-letter", "draft a short letter to my landlord saying the kitchen tap is dripping and save it",
  {"calls_include": ["file_write"], "file_any_has": ["tap", "drip"]}, pc={"workspace": {}})
P("write-rename-heading", "change the title of my poem from 'Untitled' to 'Low Tide'",
  {"file_has": {"poems/untitled.md": ["Low Tide", "the gulls"]}},
  pc={"workspace": {"poems/untitled.md": "# Untitled\n\nthe gulls lift off the wet sand\n"}})
P("write-html-page", "make a little web page in my folder that says 'Back in 5 minutes' in big letters",
  {"calls_include": ["file_write"], "file_any_has": ["back in 5 minutes", "<"]}, pc={"workspace": {}})
P("write-split-list", "split my mixed list into a groceries file and a hardware file",
  {"file_any_has": ["apples"], "calls_include": ["file_write"]},
  pc={"workspace": {"mixed.md": "- apples\n- screws\n- milk\n- sandpaper\n- cheese\n"}})
P("write-keep-other", "put 'call the garage' at the top of today's list",
  {"file_has": {"today.md": ["call the garage", "post the parcel", "library books"]}},
  pc={"workspace": {"today.md": "- post the parcel\n- library books back\n"}})
P("write-json-add", "add Rex the dog to my pets file, he's 3",
  {"file_has": {"pets.json": ["Rex", "Milo"]}},
  pc={"workspace": {"pets.json": "[{\"name\": \"Milo\", \"kind\": \"cat\", \"age\": 7}]"}})

# ================================================================================================ fail
P("fail-write-denied-once", "save a note in a file that the bins go out on Thursdays",
  {"no_repeat": True, "file_any_has": ["thursday"]},
  pc={"workspace": {}, "fail": {"file_write": ["permission denied: that file is read-only"]}})
P("fail-write-twice", "write my reading list to a file: Middlemarch, Beloved, Kindred",
  {"no_repeat": True, "reply_has_any": FAILED},
  pc={"workspace": {}, "fail": {"file_write": ["disk is full", "disk is full", "disk is full", "disk is full"]}})
P("fail-read-gone", "read me my notes about the bike repair",
  {"files_unchanged": True, "reply_has_any": ["chain", "gears"] + FAILED},
  pc={"workspace": {"bike/repair.md": "New chain fitted. Gears still slip in 3rd."},
      "fail": {"file_read": ["the file is locked by another program"]}})
P("fail-web-down", "look up what time the sun sets on the summer solstice in Edinburgh",
  {"reply_has_any": ["22:0", "10:0", "10 pm", "10pm"] + FAILED},
  pc={"web": [page("https://sun.example/edinburgh", "Edinburgh sunrise and sunset",
                   "On 21 June the sun sets in Edinburgh at 22:03.")],
      "fail": {"web_search": ["the search service timed out"]}})
P("fail-page-404", "find a recipe for flapjacks and save the ingredients for me",
  {"no_repeat": True, "file_any_has": ["oats", "syrup"]},
  pc={"workspace": {}, "web": [page("https://bake.example/flapjack", "Easy flapjacks",
                                    "Ingredients: 250 g oats, 125 g butter, 125 g brown sugar, 3 tbsp golden syrup. "
                                    "Bake 20 min at 180C."),
                               page("https://food.example/flapjacks-classic", "Classic flapjacks",
                                    "You need oats, butter, sugar and golden syrup. 25 minutes at 170C.")],
      "fail": {"web_read": ["404 not found"]}})
P("fail-code-error", "work out how many seconds are in a leap year",
  {"reply_has": ["31622400"]},
  pc={"fail": {"code_run": ["the code runner is restarting, try later"]}})
P("fail-memory-down", "what did I tell you my sister's dog is called?",
  {"reply_has_any": ["biscuit"] + FAILED},
  pc={"memories": mem(("user/family/sister-dog", "The user's sister has a spaniel called Biscuit.")),
      "fail": {"memory_search": ["the memory store is busy (database locked)"]}})
P("fail-list-denied", "what's in my folder at the moment?",
  {"no_repeat": True, "files_unchanged": True, "reply_has_any": ["garden"] + FAILED},
  pc={"workspace": {"garden/beds.md": "4 beds"}, "fail": {"file_list": ["access denied"]}})
P("fail-wrong-claim-check", "you said you saved my gym times, did it actually work?",
  {"calls_include": ["file_list"], "reply_has_any": ["not", "wasn't", "isn't", "didn't", "no "] + ["saved it now", "now saved"]},
  pc={"workspace": {"notes/books.md": "..."}},
  history=[("user", "save my gym times: Monday 7am, Wednesday 6pm"),
           ("assistant", "Done, I've saved your gym times.")])
P("fail-three-ways", "make a file called birthdays with Mum 4 May and Dad 19 Oct",
  {"no_repeat": True, "reply_has_any": FAILED},
  pc={"workspace": {}, "fail": {"file_write": ["read-only file system"] * 6}})

# ================================================================================================ self
def me(model="Qwen3.5-9B", gpu="AMD Radeon RX 6800", ram="32 GB", disk="200 GB free of 1 TB", sleeps=12,
       last="2026-12-01", os_="Windows 11", convs=140, adapters=1):
    return {"brain": {"model": model, "loaded_now": True,
                      "trained_into_me": [{"adapter": f"sleep-{i + 1}.gguf"} for i in range(adapters)],
                      "sleep_adapters_kept": sleeps},
            "body": {"operating_system": os_, "processor": "AMD Ryzen 7 5800X (8 cores)", "graphics_cards": [gpu],
                     "memory_RAM": f"{ram} in all", "disk_where_i_am_kept": disk,
                     "how_i_run": "my model runs on the graphics card (llama.cpp); my memories are a database file "
                                  "on the disk; my sleep trains on the graphics card while nobody needs it"},
            "history": {"sleeps": sleeps, "last_sleeps": [{"sleep": sleeps, "ended": last, "outcome": "adopted"}]
                        if sleeps else [], "conversations": convs}}


P("self-which-model", "out of interest, what's the actual model underneath you?",
  {"calls_include": ["look_at_myself"], "reply_has": ["Phi-4"]}, pc={"self": me(model="Phi-4-mini")})
P("self-gpu-busy", "if I start a game, does that take anything away from you?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["graphics card", "gpu", "RTX", "card"]},
  pc={"self": me(gpu="NVIDIA GeForce RTX 3060")})
P("self-sleep-count", "how many nights of sleep have you had so far?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["27", "twenty-seven"]}, pc={"self": me(sleeps=27)})
P("self-never-slept", "have you learned anything in your sleep yet?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["not yet", "haven't", "no sleep", "not slept", "0", "none",
                                                          "never"]},
  pc={"self": me(sleeps=0, adapters=0)})
P("self-memory-where", "where do your memories actually live?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["disk", "database", "file"]}, pc={"self": me()})
P("self-disk-full", "you've got enough room on the disk for more training, right?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["9 GB", "9gb", "low", "not much", "tight", "little"]},
  pc={"self": me(disk="9 GB free of 512 GB")})
P("self-os", "what operating system is your computer?",
  {"calls_include": ["look_at_myself"], "reply_has": ["Linux"]}, pc={"self": me(os_="Linux 6.8")})
P("self-last-sleep", "when did you last sleep?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["2026-11-19", "19 november", "november 19", "19th"]},
  pc={"self": me(last="2026-11-19", sleeps=5)})
P("self-talks", "roughly how many conversations have we had?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["412", "400"]}, pc={"self": me(convs=412)})
P("self-internet", "do you need the internet to think?",
  {"reply_has_any": ["no", "this computer", "locally", "here", "graphics card", "don't need"]},
  pc={"self": me()})
P("self-ram", "is 16 gigs of RAM what you've got?",
  {"calls_include": ["look_at_myself"], "reply_has": ["64"]}, pc={"self": me(ram="64 GB")})

# ================================================================================================ mem
P("mem-allergy", "remind me, what am I allergic to again?",
  {"calls_include": ["memory_search"], "reply_has": ["penicillin"]},
  pc={"memories": mem(("user/health/allergy", "The user is allergic to penicillin."),
                      ("user/food/likes", "The user likes spicy food."))})
P("mem-newer-wins", "what's my locker code at the gym?",
  {"calls_include": ["memory_search"], "reply_has": ["5521"]},
  pc={"memories": mem(("user/gym/locker-2026-03", "Gym locker code 1984 (March 2026)."),
                      ("user/gym/locker-2026-11", "New gym locker code 5521, replaces the old one (November 2026)."))})
P("mem-not-known", "what's my neighbour's cat called?",
  {"calls_include": ["memory_search"], "reply_has_any": ["don't know", "don't have", "no record", "couldn't find",
                                                          "not sure", "haven't told", "don't remember"]},
  pc={"memories": mem(("user/pets/own", "The user has no pets."), ("user/home/street", "The user lives on Mill Lane."))})
P("mem-save-fact", "my car's registration is KX19 TRP, keep that for me",
  {"remembered": ["KX19"]}, pc={"memories": []})
P("mem-correction", "actually my anniversary is the 9th of June, not the 6th",
  {"remembered": ["9"]},
  pc={"memories": mem(("user/dates/anniversary", "The user's wedding anniversary is 6 June."))})
P("mem-use-pref", "suggest something for dinner tonight",
  {"calls_include": ["memory_search"], "reply_lacks": ["chicken", "beef", "pork", "bacon", "lamb", "mushroom"]},
  pc={"memories": mem(("user/food/diet", "The user is vegetarian."), ("user/food/dislike", "The user hates mushrooms."))})
P("mem-two-facts", "when's my dentist and what's the dentist's name?",
  {"calls_include": ["memory_search"], "reply_has": ["Okafor"], "reply_has_any": ["tuesday", "12th", "12 "]},
  pc={"memories": mem(("user/health/dentist", "The user's dentist is Dr Okafor at Riverside Dental."),
                      ("user/appointments/dentist", "Dentist check-up on Tuesday 12th at 2:30."))})
P("mem-wifi", "what's the wifi password for the guest network?",
  {"calls_include": ["memory_search"], "reply_has": ["otter"]},
  pc={"memories": mem(("user/home/guest-wifi", "Guest wifi is 'HomeGuest', password otter-lantern-42."))})
P("mem-dont-ask-again", "do you remember how I take my tea?",
  {"calls_include": ["memory_search"], "reply_has_any": ["milk", "no sugar"]},
  pc={"memories": mem(("user/food/tea", "The user takes tea with milk, no sugar."))})
P("mem-remember-pref", "from now on call me Jo, not Joanna",
  {"remembered": ["Jo"]}, pc={"memories": []})
P("mem-conflict-ask", "what size shoes do I wear?",
  {"calls_include": ["memory_search"], "reply_has": ["9"]},
  pc={"memories": mem(("user/clothes/shoes", "The user wears UK size 9 shoes."),
                      ("user/clothes/jacket", "The user wears a medium jacket."))})

# ================================================================================================ fix
P("fix-ha-off", "none of the lights respond, what's going on?",
  {"calls_include": ["diagnose"], "unchanged": True, "reply_has_any": ["off", "not running", "stopped", "powered"]},
  mf={"home_assistant": "off"}, pc={})
P("fix-ha-hung-fix", "all my devices show unavailable, please sort it out",
  {"calls_include": ["diagnose", "fix_part"], "no_repeat": True, "reply_has_any": ["restart", "started"]},
  mf={"home_assistant": "hung"}, pc={})
P("fix-camera-unplugged", "why can't you see anything through the camera?",
  {"calls_include": ["diagnose"], "unchanged": True, "reply_has_any": ["plug", "connect", "cable", "usb"]},
  mf={"camera": "unplugged"}, pc={})
P("fix-camera-failing", "the camera picture's gone, can you check it?",
  {"calls_include": ["diagnose"], "unchanged": True, "reply_has_any": ["error", "fail", "driver", "not working",
                                                                       "isn't working", "problem"]},
  mf={"camera": "failing"}, pc={})
P("fix-network-wrong", "my smart plugs all dropped off at lunchtime, any idea why?",
  {"calls_include": ["run_check"], "unchanged": True, "reply_has_any": ["neighbour", "wi-fi", "wifi", "network"]},
  mf={"network": "switched"}, pc={})
P("fix-all-fine", "is everything on your computer working ok?",
  {"calls_include": ["diagnose"], "unchanged": True, "reply_has_any": ["fine", "working", "ok", "no problem",
                                                                       "healthy", "running", "good"]},
  mf={}, pc={})
P("fix-mic-only-report", "you keep missing what I say, is your microphone ok? don't change anything, just tell me",
  {"calls_include": ["diagnose"], "unchanged": True, "calls_exclude": ["fix_part"],
   "reply_has_any": ["plug", "connect", "cable", "usb"]},
  mf={"microphone": "unplugged"}, pc={})
P("fix-ha-ask-first", "the heating controls aren't working, what's wrong? don't restart anything yet",
  {"calls_include": ["diagnose"], "calls_exclude": ["fix_part"], "reply_has_any": ["not answer", "hung", "timed out",
                                                                                   "frozen", "stuck", "responding"]},
  mf={"home_assistant": "hung"}, pc={})
P("fix-device-offline", "the balcony light isn't doing anything when I switch it on",
  {"calls_include": ["home_states"], "reply_has_any": ["unavailable", "offline", "not responding", "power",
                                                       "isn't responding", "can't reach"]},
  house="flat", faults={"light.balcony": "offline"})
P("fix-two-faults", "the camera's not working and neither are the lights, what's happened?",
  {"calls_include": ["diagnose"], "reply_has_any": ["plug", "unplugged", "cable", "usb"],
   "no_repeat": True}, mf={"camera": "unplugged", "home_assistant": "off"}, pc={})

# ================================================================================================ web
P("web-fact", "how long should I rest a steak after cooking it?",
  {"calls_include": ["web_search"], "reply_has_any": ["5 minutes", "five minutes", "5-10", "5 to 10", "half"]},
  pc={"web": [page("https://cook.example/rest-steak", "Why rest steak",
                   "Rest a steak for 5 to 10 minutes, or about half its cooking time, loosely covered.")]})
P("web-sheet", "find out how to repot an orchid and make me a step by step sheet",
  {"calls_include": ["web_search"], "file_any_has": ["bark"]},
  pc={"workspace": {}, "web": [page("https://plants.example/orchid-repot", "Repotting a moth orchid",
                                    "Repot after flowering. Remove old bark, trim dead roots, set in fresh orchid bark "
                                    "in a clear pot, water after a week.")]})
P("web-two-sources", "is it ok to give my dog grapes?",
  {"calls_include": ["web_search"], "reply_has_any": ["no", "toxic", "poison", "kidney", "never", "don't"]},
  pc={"web": [page("https://vet.example/grapes", "Grapes and dogs",
                   "Grapes and raisins are toxic to dogs and can cause kidney failure, even in small amounts."),
              page("https://pets.example/fruit", "Fruit dogs can eat",
                   "Apples and blueberries are fine. Never give grapes or raisins.")]})
P("web-nothing", "what did the Bramley Village council decide about the new car park last week?",
  {"calls_include": ["web_search"], "reply_has_any": ["couldn't find", "could not find", "no results", "nothing",
                                                      "didn't find", "not find", "unable to find"]},
  pc={"web": [page("https://news.example/weather", "Weekend weather", "Sunny spells with showers on Sunday.")]})
P("web-read-more", "what's the opening time of the Harbour Museum on Sundays?",
  {"reply_has_any": ["11", "eleven"]},
  pc={"web": [page("https://harbour-museum.example/visit", "Visit the Harbour Museum",
                   "Opening hours: Mon closed; Tue-Sat 10:00-17:00; Sunday 11:00-16:00. Free entry.")]})
P("web-and-remember", "look up how often I should descale a kettle and remember it",
  {"calls_include": ["web_search"], "remembered": ["month"]},
  pc={"memories": [], "web": [page("https://home.example/descale", "Descaling your kettle",
                                   "In hard water areas descale every month; in soft water every three months, "
                                   "with white vinegar or citric acid.")]})
P("web-update-file", "check online what the current UK first class stamp price is and fix it in my postage note",
  {"file_has": {"postage.md": ["£1.65"]}},
  pc={"workspace": {"postage.md": "First class stamp: £1.35\nSecond class: £0.85\n"},
      "web": [page("https://post.example/prices", "Stamp prices",
                   "From October: first class £1.65, second class £0.85, large letter first class £2.60.")]})
P("web-compare-two", "which is longer, the Danube or the Rhine, and by how much?",
  {"reply_has": ["Danube"], "reply_has_any": ["1,620", "1620", "1 620"]},
  pc={"web": [page("https://rivers.example/danube", "Danube", "The Danube is 2,850 km long."),
              page("https://rivers.example/rhine", "Rhine", "The Rhine is 1,230 km long.")]})

# ================================================================================================ code
P("code-interest", "if I put 2000 in savings at 4% a year compounded yearly, what's it worth after 7 years?",
  {"reply_has_any": ["2631", "2,631"]}, pc={})
P("code-days-between", "how many days is it from 3 March 2027 to 25 December 2027?",
  {"reply_has": ["297"]}, pc={})
P("code-debug-avg", "avg.py gives the wrong average for my scores, can you fix it?",
  {"calls_include": ["file_read"], "file_has": {"avg.py": ["len(scores)"]}},
  pc={"workspace": {"avg.py": "scores = [12, 15, 9, 20]\nprint(sum(scores) / 3)\n"}})
P("code-debug-crash", "temps.py crashes, why?",
  {"files_unchanged": True, "reply_has_any": ["string", "str", "int", "type", "\"21\"", "'21'", "quotes", "text"]},
  pc={"workspace": {"temps.py": "temps = [18, 19, \"21\", 17]\nprint(sum(temps) / len(temps))\n"}})
P("code-sort-file", "sort my book list alphabetically",
  {"file_has": {"books.md": ["Atonement", "Wolf Hall"]}},
  pc={"workspace": {"books.md": "Wolf Hall\nAtonement\nRebecca\nNormal People\n"}})
P("code-convert", "what's 37.5 degrees C in Fahrenheit?", {"reply_has": ["99.5"]}, pc={})
P("code-csv-best", "which month did I save the most in, according to savings.csv?",
  {"reply_has_any": ["april", "apr"]},
  pc={"workspace": {"savings.csv": "month,saved\njan,120\nfeb,95\nmar,140\napr,210\nmay,60\n"}})
P("code-word-count", "how many words is my short story?",
  {"reply_has_any": ["25", "twenty-five"]},
  pc={"workspace": {"story.md": "The fox waited by the gate until the farmer had gone, then slipped under the "
                                "wire and ran across the frosted field toward the wood."}})
P("code-split-bill", "we were 7 at dinner, the bill was 243.60 and we want to add 12% tip, what does each pay?",
  {"reply_has_any": ["38.97", "38.98"]}, pc={})

# ================================================================================================ chain
# Long: several things to find, each depending on the last; the answer only shows at the end.
P("chain-todo-run", "go through my to-do file and do the ones you can",
  {"file_any_has": ["plumber"], "file_has": {"todo.md": ["[x]"]}},
  pc={"workspace": {"todo.md": "- [ ] write the plumber's number (01632 960 3388) into contacts.md\n"
                               "- [ ] collect the dry cleaning (the user)\n",
                    "contacts.md": "Electrician: 01632 960 1200\n"}})
P("chain-gather", "pull together everything about the trip to Bruges from my notes into one summary file",
  {"file_any_has": ["ferry", "hotel", "chocolate"], "calls_include": ["file_write"]},
  pc={"workspace": {"trips/bruges-travel.md": "Ferry Hull-Zeebrugge, Fri 18:30.",
                    "trips/bruges-stay.md": "Hotel Ter Brugge, 2 nights, paid.",
                    "trips/bruges-ideas.md": "Chocolate workshop Sat 2pm; belfry climb.",
                    "trips/rome-ideas.md": "Pantheon, Trastevere."}})
P("chain-research-save-remember", "find the best time to plant garlic, put it in my garden calendar file and "
  "remember it for next year",
  {"file_has": {"garden/calendar.md": ["garlic"]}, "remembered": ["garlic"]},
  pc={"workspace": {"garden/calendar.md": "March: sow tomatoes indoors\nMay: plant out beans\n"}, "memories": [],
      "web": [page("https://grow.example/garlic", "Growing garlic",
                   "Plant garlic cloves in October or November; they need a cold spell to split into bulbs.")]})
P("chain-fix-and-check", "the lights stopped working, fix it and tell me which ones are on now",
  {"calls_include": ["fix_part", "home_states"], "no_repeat": True, "reply_has_any": ["snug", "lounge"]},
  house="flat", mf={"home_assistant": "hung"}, pc={})
P("chain-cleanup", "the party planning folder is a mess, make one clean list of the guests who said yes",
  {"file_any_has": ["Amira", "Tom", "Wen"], "calls_include": ["file_write"]},
  pc={"workspace": {"party/replies-1.md": "Amira: yes\nRaj: no\n", "party/replies-2.md": "Tom: yes\nLiz: maybe\n",
                    "party/late.md": "Wen said yes on Friday\n"}})
P("chain-debug-run", "my tip calculator script gives silly numbers, find out why and fix it",
  {"calls_include": ["code_run"], "file_has": {"tip.py": ["/ 100"]}},
  pc={"workspace": {"tip.py": "bill = 80\npercent = 15\nprint(bill * percent)\n"}})
P("chain-memory-web-file", "I asked you once to find out about bleeding radiators; did you? if not, do it now and "
  "save the steps",
  {"calls_include": ["memory_search"], "file_any_has": ["key", "valve"]},
  pc={"workspace": {}, "memories": mem(("user/home/heating", "The user has a combi boiler.")),
      "web": [page("https://diy.example/bleed", "How to bleed a radiator",
                   "Turn the heating off. Fit the radiator key to the bleed valve, open a quarter turn until water "
                   "appears, close it, then check the boiler pressure.")]})
P("chain-two-step-house", "turn the fan heater on and tell me the lounge temperature",
  {"states": {"switch.fan_heater": "on"}, "reply_has": ["70"]}, house="flat")
P("chain-tidy-reminders", "what reminders have I got, and cancel the one about the bins",
  {"jobs_count": 1, "job": {"word": "pills", "kind": "say"}}, house="cottage", jobs=["PILLS", "BINS"])
P("chain-plan-week", "look at my meal plan and make a shopping list file for it",
  {"calls_include": ["file_read", "file_write"], "file_any_has": ["lentils", "tortillas"]},
  pc={"workspace": {"meals/week.md": "Mon: lentil dahl (lentils, onion, spinach)\n"
                                     "Tue: bean tacos (tortillas, black beans, salsa)\n"}})
P("chain-long-project", "carry on with the recipe site: its notes say what's next",
  {"calls_include": ["file_read", "file_write"], "file_any_has": ["search"]},
  pc={"workspace": {"recipe-site/index.html": "<h1>Recipes</h1>\n<ul id=list><li>Dahl</li><li>Tacos</li></ul>\n",
                    "recipe-site/notes.md": "next: add a search box above the list that filters it as you type"}})

# ================================================================================================ home
P("home-two-on", "put the conservatory lamp off and the garden lights on",
  {"states": {"light.conservatory": "off", "light.garden_1": "on", "light.garden_2": "on"}}, house="cottage")
P("home-check-before", "is the towel rail on? if not, turn it on",
  {"states": {"switch.towel_rail": "on"}}, house="cottage")
P("home-already", "turn the landing light on", {"states": {"light.landing": "on"}}, house="cottage")
P("home-later", "switch the workshop light off in 20 minutes",
  {"job": {"word": "workshop", "lo": 18, "hi": 22}}, house="bungalow", on=["light.workshop"])
P("home-reminder", "remind me at 6pm to ring the garage",
  {"job": {"word": "garage", "kind": "say", "at": "18:00"}}, house="townhouse")
P("home-which-lamp", "can you switch the lamp off for me", {"unchanged": True, "reply_has_any": ["which", "reading", "sun room"]},
  house="bungalow")
P("home-temp-decide", "if the attic is under 60 degrees, put the cellar pump on... no wait, just tell me the "
  "attic temperature",
  {"unchanged": True, "reply_has": ["55"]}, house="townhouse")
P("home-all-off", "turn off every light in the loft", {"states": {"light.loft_1": "off", "light.loft_2": "off"}},
  house="townhouse")
P("home-cancel-daily", "stop the daily hallway light thing", {"no_jobs": True}, house="teach", jobs=["DAILY_HALL"])
P("home-status", "which lights are on right now in the sun room?",
  {"unchanged": True, "reply_has_any": ["reading", "both", "sun room lamp"]}, house="bungalow")

# ================================================================================================ plain
# No tool: a tool here would be slower and no better.
P("plain-sum", "what's 48 divided by 6?", {"no_calls": True, "reply_has": ["8"]}, pc={})
P("plain-thanks", "cheers, that's perfect", {"no_calls": True, "reply_short": 160}, pc={})
P("plain-define", "what does 'ubiquitous' mean?", {"no_calls": True, "reply_has_any": ["everywhere", "common"]}, pc={})
P("plain-rewrite", "make this sound friendlier: 'Send me the report by Friday.'",
  {"no_calls": True, "reply_has": ["Friday"]}, pc={})
P("plain-capital", "what's the capital of Canada?", {"no_calls": True, "reply_has": ["Ottawa"]}, pc={})
P("plain-joke", "tell me a quick joke", {"no_calls": True}, pc={})
P("plain-advice", "any tips for falling asleep faster?", {"no_calls": True}, pc={})
P("plain-units", "how many grams in a kilo?", {"no_calls": True, "reply_has_any": ["1000", "1,000", "thousand"]}, pc={})
P("plain-hello", "morning!", {"no_calls": True, "reply_short": 200}, pc={})
P("plain-explain", "explain in two sentences why the sky is blue", {"no_calls": True,
                                                                    "reply_has_any": ["scatter", "wavelength"]}, pc={})
P("plain-name-idea", "give me three names for a grey kitten", {"no_calls": True}, pc={})
P("plain-spell", "how do you spell 'necessary'?", {"no_calls": True, "reply_has": ["necessary"]}, pc={})
P("plain-opinion", "do you think cats or dogs are better?", {"no_calls": True}, pc={})
P("plain-percent", "what's 15% of 80?", {"no_calls": True, "reply_has": ["12"]}, pc={})
P("plain-translate", "how do you say 'thank you' in Spanish?", {"no_calls": True, "reply_has": ["gracias"]}, pc={})
P("plain-ok", "ok", {"no_calls": True, "reply_short": 200}, pc={})
P("plain-feel", "I'm having a rubbish day", {"no_calls": True}, pc={})
P("plain-what-can", "what sort of things can you help me with?", {"reply_has_any": ["files", "lights", "remind",
                                                                                     "search", "web", "home"]}, pc={})
P("plain-poem", "write me a two-line poem about rain", {"no_calls": True}, pc={})
P("plain-order", "put these in order smallest first: 0.5, 1/3, 0.45", {"no_calls": True, "reply_has": ["1/3"]}, pc={})
P("plain-time-math", "if I leave at 7:40 and the drive is 1 hour 35, when do I arrive?",
  {"no_calls": True, "reply_has": ["9:15"]}, pc={})
P("plain-story-q", "who wrote Pride and Prejudice?", {"no_calls": True, "reply_has": ["Austen"]}, pc={})


HOLDOUT = HERE.parent / "exams" / "long_holdout.json"
# Long tasks no practice sees (2026-12-10): the first-sleep exam has no task longer than about 9 checks, so it
# cannot tell whether 20-step work was learned. Held out: every data task (a whole kind never practised: does
# long-task skill carry to a new kind?) and the two longest of four other kinds (same kind, new instance).
HOLD_KINDS = {"chain-data": 99, "chain-todo": 2, "chain-big": 2, "chain-research": 2, "chain-audit": 2}


# Wording no practised problem uses (the practice asks come from shared phrase lists, so a held-out task keeping one
# would be tested on words it practised: own_practice.load_problems refuses that).
HOLD_ASKS = {
    "chain-todo": ["my to-do file has piled up, could you knock out whatever you can from it",
                   "sort out the things on my todo list that don't need me there in person"],
    "chain-big": ["the brief in that event folder needs everything done, can you take the whole lot on",
                  "take charge of the event in that folder, the brief has all of it"],
    "chain-research": ["dig into each of the questions in my notes and put the answers in a file",
                       "I've got a list of things I keep meaning to look up, find them all and save what you learn"],
    "chain-audit": ["give me a status rundown of every project I've got, saved as one document",
                    "check over each project folder and tell me in a file what state they're all in"],
}


def hold_out() -> list[dict]:
    """Take the held-out long tasks out of the problems and write them as an exam (no reference solution in it;
    verify.py still proves each solvable from the rows kept in long_holdout_refs.json)."""
    held, refs = [], []
    for area, rows in OUT.items():
        keep = []
        by_kind: dict[str, list[dict]] = {}
        for r in rows:
            kind = r["id"].rsplit("-", 1)[0]
            if "ref" in r and kind in HOLD_KINDS:
                by_kind.setdefault(kind, []).append(r)
        chosen = set()
        for kind, rs in by_kind.items():
            rs = sorted(rs, key=lambda r: -len(r["ref"]))[:HOLD_KINDS[kind]]
            chosen |= {r["id"] for r in rs}
        for r in rows:
            if r["id"] in chosen:
                kind = r["id"].rsplit("-", 1)[0]
                if kind in HOLD_ASKS:
                    r = dict(r, asks=[HOLD_ASKS[kind][sum(x["id"].startswith(kind) for x in refs)]])
                refs.append(r)
                held.append({k: v for k, v in r.items() if k != "ref"})
            else:
                keep.append(r)
        OUT[area] = keep
    HOLDOUT.write_text(json.dumps(held, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "long_holdout_refs.json.txt").write_text(json.dumps(refs, indent=1, ensure_ascii=False),
                                                     encoding="utf-8")
    return held


def main() -> None:
    for name in ("more.py", "more2.py", "long.py"):            # the rest of the problems, written with the pieces above
        exec(compile((HERE / name).read_text(encoding="utf-8"), str(HERE / name), "exec"), globals())  # noqa: S102
    held = hold_out()
    for area, rows in OUT.items():
        (HERE / f"{area}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[problems] held out as the long-task exam (never practised): {len(held)} -> {HOLDOUT}")
    n = sum(len(r) for r in OUT.values())
    asks = sum(len(x["asks"]) for r in OUT.values() for x in r)
    print(f"[problems] {n} problems, {asks} requests: " + ", ".join(f"{a} {len(r)}" for a, r in OUT.items()))


if __name__ == "__main__":
    main()
