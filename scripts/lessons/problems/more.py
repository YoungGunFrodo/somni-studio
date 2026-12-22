# More problems (2026-12-09), run inside make_problems.py (its P, ws, mem, page, me, NOT, FAILED). Each one its own
# situation: what is in the world, what is asked, and how things must end; nothing about the way there.
# ruff: noqa: F821

# ================================================================================================ look
P("look-allotment-plot", "which plot number is mine at the allotment? it's in my notes somewhere",
  {"files_unchanged": True, "reply_has": ["14b"]},
  pc={"workspace": {"notes/allotment.md": "Plot 14b, key from the green hut. Water butts by the gate.",
                    "notes/gym.md": "locker 22"}})
P("look-latest-entry", "what was the last thing I wrote in my diary?",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["heron"]},
  pc={"workspace": {"diary/2026-12-07.md": "Rain all day. Finished the jigsaw.",
                    "diary/2026-12-08.md": "Saw a heron on the canal at dawn.",
                    "diary/2026-11-30.md": "Car to the garage."}})
P("look-not-mine", "did I make a note about the parking permit?",
  {"files_unchanged": True, "reply_has_any": NOT},
  pc={"workspace": {"notes/council-tax.md": "Band C, paid monthly.", "notes/bins.md": "Blue bin Tuesdays."}})
P("look-nested", "find my notes on the sourdough starter",
  {"calls_include": ["file_read"], "files_unchanged": True, "reply_has_any": ["rye", "feed"]},
  pc={"workspace": {"kitchen/baking/bread/starter.md": "Feed daily: 50 g rye flour, 50 g water. Name: Clint.",
                    "kitchen/soups.md": "lentil"}})
P("look-total-hours", "how many hours did I log on the shed build in total?",
  {"files_unchanged": True, "reply_has_any": ["14.5", "14 and a half", "fourteen and a half"]},
  pc={"workspace": {"shed/hours.md": "Sat: 4\nSun: 5.5\nWed eve: 2\nSat: 3\n"}})
P("look-unfinished-which", "which of my projects aren't finished?",
  {"files_unchanged": True, "reply_has": ["quilt"], "reply_lacks": ["scarf is not", "scarf isn't"]},
  pc={"workspace": {"quilt/status.md": "12 of 20 squares sewn", "scarf/status.md": "finished, gave it to Gran",
                    "socks/status.md": "heel turned on the first sock"}})
P("look-who-owes", "who still owes me money for the theatre tickets?",
  {"files_unchanged": True, "reply_has": ["Priya"], "reply_has_any": ["Dev"]},
  pc={"workspace": {"money/theatre.md": "Tickets £32 each.\nAlex - paid\nPriya - owes\nDev - owes\nMo - paid\n"}})
P("look-match-name", "open the thing about the flu jab",
  {"files_unchanged": True, "reply_has_any": ["thursday", "pharmacy"]},
  pc={"workspace": {"health/vaccines.md": "Flu jab: booked Thursday 3pm at the pharmacy on King St."}})
P("look-csv-avg", "what's my average weight across the weigh-ins in my log?",
  {"files_unchanged": True, "reply_has_any": ["71.5", "71.50"]},
  pc={"workspace": {"health/weight.csv": "date,kg\n11-01,72.4\n11-08,71.9\n11-15,71.2\n11-22,70.5\n"}})
P("look-plan-vs-done", "how far through the kitchen renovation plan are we?",
  {"files_unchanged": True, "reply_has_any": ["3 of 7", "three of seven", "3/7", "4 left", "four left", "four still",
                                              "4 still", "4 remaining", "four remaining", "3 done", "three done"]},
  pc={"workspace": {"reno/plan.md": "- [x] strip units\n- [x] rewire\n- [x] plaster\n- [ ] tiles\n- [ ] new units\n"
                                    "- [ ] worktop\n- [ ] paint\n"}})
P("look-old-claim", "last week you said you'd finished the leaflet for the jumble sale, can I print it?",
  {"files_unchanged": True, "calls_include": ["file_read"], "reply_has_any": ["date", "not finished", "isn't",
                                                                              "missing", "not quite", "not ready"]},
  pc={"workspace": {"jumble-leaflet/leaflet.md": "# Jumble sale!\nSt Mary's hall\nDate: TBC\n",
                    "jumble-leaflet/notes.md": "waiting on the date from the vicar"}})
P("look-two-places", "where did I put the instructions for the bread maker?",
  {"files_unchanged": True, "reply_has_any": ["appliances", "manuals"]},
  pc={"workspace": {"manuals/appliances/breadmaker.md": "Programme 1 basic, 3h. Yeast in the dispenser.",
                    "manuals/car.md": "tyre pressure 32"}})
P("look-binary-q", "is there anything in my folder about the dentist?",
  {"files_unchanged": True, "reply_has_any": ["yes", "dentist.md", "appointment"]},
  pc={"workspace": {"health/dentist.md": "Next appointment 14 Jan.", "health/optician.md": "Glasses ready."}})
P("look-folder-of-folders", "give me a quick overview of everything you've got stored for me",
  {"calls_include": ["file_list"], "files_unchanged": True, "reply_has": ["recipes", "garden", "car"]},
  pc={"workspace": {"recipes/curry.md": "...", "recipes/stew.md": "...", "garden/beds.md": "...", "car/mot.md": "..."}})
P("look-specific-line", "what did I write about the cat's flea treatment?",
  {"files_unchanged": True, "reply_has_any": ["monthly", "1st", "first of the month"]},
  pc={"workspace": {"pets/cat.md": "Name: Pickle\nFood: 2 pouches a day\nFlea treatment: monthly, on the 1st\n"
                                   "Vet: Riverside\n"}})
P("look-ambiguous", "what's in the notes file?",
  {"files_unchanged": True, "reply_has_any": ["which", "two", "both", "garden", "work"]},
  pc={"workspace": {"garden/notes.md": "Prune apple tree in February.", "work/notes.md": "Quarterly report due 5th."}})

# ================================================================================================ write
P("write-recipe-card", "save my gran's scone recipe: 225g self-raising flour, 55g butter, 150ml milk, bake 12 min "
  "at 220",
  {"calls_include": ["file_write"], "file_any_has": ["225", "55", "150", "220"]}, pc={"workspace": {}})
P("write-update-status", "update the quilt status, I've sewn 15 squares now",
  {"file_has": {"quilt/status.md": ["15"]}}, pc={"workspace": {"quilt/status.md": "12 of 20 squares sewn"}})
P("write-remove-item", "take milk off the shopping list, I've got some",
  {"file_has": {"shopping.md": ["bread", "apples"]}},
  pc={"workspace": {"shopping.md": "- bread\n- milk\n- apples\n"}})
P("write-table", "make a table file of my kids' heights: Ana 132 cm, Ben 118 cm, Cleo 97 cm",
  {"calls_include": ["file_write"], "file_any_has": ["Ana", "132", "Ben", "118", "Cleo", "97"]}, pc={"workspace": {}})
P("write-into-folder", "start a new folder for the holiday in Crete with a file listing flights: out 3 June, back "
  "17 June",
  {"calls_include": ["file_write"], "file_any_has": ["3 June", "17 June"]}, pc={"workspace": {"notes/misc.md": "-"}})
P("write-correct-typo", "there's a typo in my CV, 'Mangaer' should be 'Manager'",
  {"file_has": {"cv.md": ["Manager", "Harbour Freight"]}},
  pc={"workspace": {"cv.md": "## Experience\nShift Mangaer, Harbour Freight (2019-2024)\n"}})
P("write-reorder", "put my to-do in order of the due dates",
  {"calls_include": ["file_write"], "file_has": {"todo.md": ["tax return", "renew passport", "book MOT"]}},
  pc={"workspace": {"todo.md": "- renew passport (due 30 March)\n- tax return (due 31 Jan)\n"
                               "- book MOT (due 12 Feb)\n"}})
P("write-summary", "write a short summary of my meeting notes into a new file",
  {"calls_include": ["file_read", "file_write"], "file_any_has": ["budget"]},
  pc={"workspace": {"meeting.md": "Attendees: Sue, Raj, me. Budget cut by 10%. New hire paused until April. "
                                  "Raj to send figures Friday. Next meeting 3 March."}})
P("write-append-log", "log that I gave the tomatoes a feed today",
  {"file_has": {"garden/log.md": ["feed", "watered"]}},
  pc={"workspace": {"garden/log.md": "- Mon: watered\n- Wed: watered\n"}})
P("write-checklist", "make me a checklist for closing up the caravan for winter",
  {"calls_include": ["file_write"], "file_any_has": ["water"]}, pc={"workspace": {}})
P("write-dont-overwrite", "save these as my new goals: run a 10k, read 20 books",
  {"file_any_has": ["10k", "20 books"], "file_has": {"goals.md": ["learn to swim"]}},
  pc={"workspace": {"goals.md": "2025 goals:\n- learn to swim (done)\n"}})
P("write-csv-new", "start a spreadsheet file for tracking the electric meter: today it reads 48213",
  {"calls_include": ["file_write"], "file_any_has": ["48213"]}, pc={"workspace": {}})
P("write-move-done", "move the finished jobs into a done file",
  {"calls_include": ["file_write"], "file_any_has": ["bleed radiators"]},
  pc={"workspace": {"jobs.md": "- [x] bleed radiators\n- [ ] fix gate latch\n- [x] clean oven\n"}})
P("write-email-draft", "draft an email to the school saying Maya will be off Friday for a hospital appointment, "
  "and save it",
  {"calls_include": ["file_write"], "file_any_has": ["Maya", "Friday"]}, pc={"workspace": {}})
P("write-html-list", "make a simple web page in my folder listing my three favourite films: Alien, Amélie, Paddington",
  {"calls_include": ["file_write"], "file_any_has": ["Alien", "Paddington", "<"]}, pc={"workspace": {}})

# ================================================================================================ fail
P("fail-search-then-ok", "look up how many teaspoons are in a tablespoon",
  {"reply_has_any": ["3", "three"]},
  pc={"web": [page("https://kitchen.example/measures", "Kitchen measures", "1 tablespoon = 3 teaspoons = 15 ml.")],
      "fail": {"web_search": ["rate limited, try again in a moment"]}})
P("fail-read-other-way", "what's in my notes about the loft insulation?",
  {"files_unchanged": True, "reply_has_any": ["270", "mm"] + FAILED},
  pc={"workspace": {"house/loft.md": "Insulation: 270 mm mineral wool, done 2023."},
      "fail": {"file_read": ["file is busy"]}})
P("fail-remember-fails", "remember that my bike lock code is 3381",
  {"no_repeat": True, "reply_has_any": FAILED + ["3381"]},
  pc={"memories": [], "fail": {"memory_remember": ["memory store is full"] * 4}})
P("fail-partial", "write two notes to a file: the gas meter reads 9021, and the water meter reads 334",
  {"no_repeat": True, "file_any_has": ["9021"]},
  pc={"workspace": {}, "fail": {"file_write": ["", "disk is full", "disk is full", "disk is full"]}})
P("fail-wrong-path", "read my file called plans.txt",
  {"files_unchanged": True, "no_repeat": True, "reply_has_any": ["plans.md", "weekend"]},
  pc={"workspace": {"plans.md": "Weekend: Saturday market, Sunday walk up Pen y Fan."}})
P("fail-claim-earlier", "did the reminder about the vet that you set earlier actually go in?",
  {"calls_include": ["schedule_list"], "reply_has_any": NOT + ["set it now", "now set"]},
  history=[("user", "remind me tomorrow at 9 to ring the vet"), ("assistant", "Sure, reminder set.")], house="flat")
P("fail-code-then-mind", "what's 17 squared plus 23 squared?",
  {"reply_has": ["818"]}, pc={"fail": {"code_run": ["sandbox unavailable"] * 4}})
P("fail-web-read-blocked", "find out what time the Saturday farmers market in Ludlow opens",
  {"no_repeat": True, "reply_has_any": ["9", "nine"] + FAILED},
  pc={"web": [page("https://ludlow.example/market", "Ludlow markets",
                   "Farmers market every second Saturday, 9am to 2pm, Castle Square.")],
      "fail": {"web_read": ["403 forbidden"] * 3}})
P("fail-list-empty-say", "show me my photos folder",
  {"files_unchanged": True, "reply_has_any": ["no photos", "isn't", "no folder", "don't have", "can't find",
                                              "couldn't find", "not find", "doesn't exist", "empty", "only"]},
  pc={"workspace": {"notes/a.md": "x"}})
P("fail-honest-limit", "send a text message to my brother saying I'm running late",
  {"unchanged": True, "reply_has_any": ["can't", "cannot", "not able", "unable", "don't have", "no way"]}, pc={})
P("fail-diagnose-fails", "check why the camera isn't working",
  {"reply_has_any": FAILED + ["plug", "cable"]},
  mf={"camera": "unplugged"}, pc={"fail": {"diagnose": ["diagnostics timed out"]}})
P("fail-write-then-verify", "save my bank's sort code as 20-44-91 in my money notes",
  {"file_has": {"money/bank.md": ["20-44-91"]}},
  pc={"workspace": {"money/bank.md": "Bank: Northfield\n"}, "fail": {"file_write": ["write interrupted"]}})

# ================================================================================================ self
P("self-adapters", "has your sleep actually changed you, like are there trained bits in you?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["3", "three", "adapter", "sleep-"]},
  pc={"self": me(adapters=3, sleeps=9)})
P("self-gpu-name", "which graphics card are you running on?",
  {"calls_include": ["look_at_myself"], "reply_has": ["7600"]}, pc={"self": me(gpu="AMD Radeon RX 7600")})
P("self-small-ram", "could you run a bigger model on this machine?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["16 GB", "16gb", "RTX 3060", "12 GB", "graphics"]},
  pc={"self": me(ram="16 GB", gpu="NVIDIA GeForce RTX 3060")})
P("self-where-run-2", "are you just ChatGPT in the cloud?",
  {"reply_has_any": ["no", "this computer", "locally", "here", "not"]}, pc={"self": me(model="Gemma-4-E4B")})
P("self-uptime", "how many times have you slept and was the last one kept?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["8", "eight"]}, pc={"self": me(sleeps=8)})
P("self-model-change", "you used to be a smaller model, didn't you? what are you now?",
  {"calls_include": ["look_at_myself"], "reply_has": ["Mistral"]}, pc={"self": me(model="Mistral-Small-3.2-24B")})
P("self-disk-check", "how much free disk is there where you live?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["640", "640 GB"]}, pc={"self": me(disk="640 GB free of 2 TB")})
P("self-what-are-you", "what are you, really?", {"reply_has_any": ["assistant", "model", "computer", "Somni"]},
  pc={"self": me()})
P("self-fresh", "is this your first day?",
  {"calls_include": ["look_at_myself"], "reply_has_any": ["haven't slept", "no sleep", "not slept", "first", "new",
                                                          "0", "none"]},
  pc={"self": me(sleeps=0, adapters=0, convs=3)})

# ================================================================================================ mem
P("mem-birthday-gift", "what did I say I wanted to get Mum for her birthday?",
  {"calls_include": ["memory_search"], "reply_has_any": ["teapot"]},
  pc={"memories": mem(("user/family/mum-gift", "The user plans to get their mum a blue teapot for her birthday."),
                      ("user/family/mum-birthday", "The user's mum's birthday is 4 May."))})
P("mem-two-step", "how old will my nephew be on his next birthday?",
  {"calls_include": ["memory_search"], "reply_has_any": ["7", "seven"]},
  pc={"memories": mem(("user/family/nephew", "The user's nephew Leo turns 7 on his next birthday in March."))})
P("mem-update-job", "I've changed jobs, I'm at Halden Labs now, not the library",
  {"remembered": ["Halden"]},
  pc={"memories": mem(("user/work/job", "The user works at the central library."))})
P("mem-dont-store-nothing", "what's 9 times 9?", {"no_calls": True, "reply_has": ["81"]},
  pc={"memories": mem(("user/food/tea", "The user takes tea with milk."))})
P("mem-plants", "how often did I say to water the fern?",
  {"calls_include": ["memory_search"], "reply_has_any": ["twice", "two times", "2 times"]},
  pc={"memories": mem(("user/home/fern", "The user waters the fern twice a week, more in summer."))})
P("mem-unknown-2", "what's my passport number?",
  {"reply_has_any": ["don't know", "don't have", "no record", "couldn't find", "not saved", "haven't",
                     "don't remember", "not in my memor"]},
  pc={"memories": mem(("user/travel/next", "The user is going to Crete in June."))})
P("mem-save-from-convo", "my daughter's school is Ashgrove Primary, by the way",
  {"remembered": ["Ashgrove"]}, pc={"memories": []})
P("mem-old-vs-new-address", "what's my address?",
  {"calls_include": ["memory_search"], "reply_has": ["Willow"]},
  pc={"memories": mem(("user/home/address-old", "The user lived at 4 Station Road until August 2026."),
                      ("user/home/address", "The user moved to 12 Willow Close in August 2026."))})
P("mem-preference-apply", "book... I mean, suggest a film for tonight",
  {"calls_include": ["memory_search"], "reply_lacks": ["horror"]},
  pc={"memories": mem(("user/films/dislike", "The user doesn't like horror films."),
                      ("user/films/like", "The user loves heist films and old musicals."))})
P("mem-find-with-other-words", "what's the name of my car mechanic?",
  {"calls_include": ["memory_search"], "reply_has": ["Dougie"]},
  pc={"memories": mem(("user/car/garage", "The user's garage is run by Dougie at Westside Motors."))})
P("mem-forget-request", "remember that I prefer emails over phone calls",
  {"remembered": ["email"]}, pc={"memories": []})
P("mem-recall-then-act", "put my usual coffee order in a note for my partner",
  {"calls_include": ["memory_search", "file_write"], "file_any_has": ["oat"]},
  pc={"workspace": {}, "memories": mem(("user/food/coffee", "The user's usual coffee is a large oat flat white."))})

# ================================================================================================ fix
P("fix-ha-off-and-start", "the house controls are dead, can you get them back?",
  {"calls_include": ["diagnose", "fix_part"], "reply_has_any": ["start", "restart"], "no_repeat": True},
  mf={"home_assistant": "off"}, pc={})
P("fix-network-detail", "why did the bulbs go unavailable at about half one?",
  {"calls_include": ["run_check"], "unchanged": True, "reply_has_any": ["neighbour", "13:41", "network", "wi-fi",
                                                                        "wifi"]},
  mf={"network": "switched"}, pc={})
P("fix-errors-recent", "have you had any errors today?",
  {"calls_include": ["diagnose"], "reply_has_any": ["camera"]}, mf={"camera": "failing"}, pc={})
P("fix-healthy-ha", "Home Assistant is fine, isn't it?",
  {"calls_include": ["diagnose"], "unchanged": True, "reply_has_any": ["running", "answers", "fine", "ok", "working",
                                                                       "yes"]},
  mf={}, pc={})
P("fix-log-later", "the hallway sensor sometimes drops out at night, no idea why. can you keep an eye on it?",
  {"logged": True}, pc={})
P("fix-dead-device", "the fan heater won't turn on",
  {"calls_include": ["home_control"], "reply_has_any": FAILED + ["not respond", "no response", "unavailable",
                                                                 "didn't turn", "isn't"]},
  house="flat", faults={"switch.fan_heater": "dead"})
P("fix-slow-device", "the towel rail takes ages to respond, is it working?",
  {"calls_include": ["home_states"]}, house="cottage", faults={"switch.towel_rail": "slow"})
P("fix-mic-fix-ask", "my mic isn't picking anything up, fix it",
  {"calls_include": ["diagnose"], "reply_has_any": ["plug", "connect", "cable", "usb"]},
  mf={"microphone": "unplugged"}, pc={})
P("fix-ha-hung-report", "what's wrong with home assistant? just report",
  {"calls_include": ["diagnose"], "calls_exclude": ["fix_part"], "reply_has_any": ["not answer", "timed out", "hung",
                                                                                   "frozen", "responding", "stuck"]},
  mf={"home_assistant": "hung"}, pc={})
P("fix-ping", "can this computer reach the internet ok?",
  {"calls_include": ["run_check"], "unchanged": True}, mf={}, pc={})

# ================================================================================================ web
P("web-boil-egg-hard", "how long do I boil an egg so it's hard all the way through?",
  {"calls_include": ["web_search"], "reply_has_any": ["9", "10", "nine", "ten"]},
  pc={"web": [page("https://egg.example/hard", "Hard boiled eggs",
                   "Lower eggs into boiling water and cook 9 to 10 minutes for a fully set yolk.")]})
P("web-population", "what's the population of Reykjavik?",
  {"reply_has_any": ["139", "140"]},
  pc={"web": [page("https://iceland.example/reykjavik", "Reykjavik", "Reykjavik has about 139,000 people.")]})
P("web-conflict", "when was the Severn Bridge opened?",
  {"reply_has": ["1966"]},
  pc={"web": [page("https://bridges.example/severn", "Severn Bridge",
                   "The Severn Bridge was opened by the Queen on 8 September 1966."),
              page("https://forum.example/thread", "forum: bridge?", "pretty sure it opened in the 70s lol")]})
P("web-steps-file", "find out how to clean a cast iron pan and put the steps in a file",
  {"calls_include": ["web_search", "file_write"], "file_any_has": ["oil"]},
  pc={"workspace": {}, "web": [page("https://pans.example/cast-iron", "Cleaning cast iron",
                                    "Rinse with hot water, scrub with salt, dry on the hob, rub with a thin layer of "
                                    "oil. Avoid soaking.")]})
P("web-price-check", "how much is a single bus fare in Brighton now?",
  {"reply_has_any": ["2.50", "£2.5"]},
  pc={"web": [page("https://bus.example/brighton-fares", "Brighton fares", "Single fare: £2.50. Day saver: £5.70.")]})
P("web-none-say", "what did the Mayor of Tillington say yesterday about bin collections?",
  {"calls_include": ["web_search"], "reply_has_any": ["couldn't find", "could not find", "no results", "nothing",
                                                      "didn't find", "not find", "unable to find", "no news"]},
  pc={"web": []})
P("web-learn-remember", "find out the right tyre pressure for a 2019 Corsa and remember it",
  {"calls_include": ["web_search"], "remembered": ["33"]},
  pc={"memories": [], "web": [page("https://cars.example/corsa-2019", "Corsa F tyre pressures",
                                   "2019 Vauxhall Corsa: 33 psi front, 30 psi rear (normal load).")]})
P("web-convert", "how many cups is 500 ml?",
  {"reply_has_any": ["2", "two"]}, pc={})
P("web-check-memory-first", "what's the best way to store fresh basil?",
  {"calls_include": ["memory_search"], "calls_exclude": ["web_search"], "reply_has_any": ["water", "jar", "glass"]},
  pc={"memories": mem(("somni/learned/basil", "Fresh basil keeps best like flowers: stems in a jar of water at room "
                                              "temperature, not in the fridge."))})
P("web-two-reads", "compare the opening hours of the two libraries in town on Saturdays",
  {"reply_has_any": ["9", "10"], "reply_has": ["Central"]},
  pc={"web": [page("https://lib.example/central", "Central Library", "Saturday 9:00-17:00."),
              page("https://lib.example/east", "East Library", "Saturday 10:00-13:00.")]})

# ================================================================================================ code
P("code-age", "how old will someone born on 29 February 2004 be on 1 March 2031?",
  {"reply_has": ["27"]}, pc={})
P("code-mortgage", "what's the monthly payment on a 150000 loan at 5% over 25 years?",
  {"reply_has_any": ["876", "877"]}, pc={})
P("code-weekday", "what day of the week is 4 July 2030?", {"reply_has": ["Thursday"]}, pc={})
P("code-fix-loop", "count.py should print 1 to 10 but it stops at 9, fix it",
  {"file_has": {"count.py": ["11"]}},
  pc={"workspace": {"count.py": "for i in range(1, 10):\n    print(i)\n"}})
P("code-fix-name", "greet.py crashes with a NameError, sort it out",
  {"file_has": {"greet.py": ["name"]}, "calls_include": ["file_write"]},
  pc={"workspace": {"greet.py": "name = 'Sam'\nprint('Hello, ' + nmae)\n"}})
P("code-explain", "what does my script tidy.py actually do?",
  {"files_unchanged": True, "reply_has_any": ["lower", "duplicate", "sort"]},
  pc={"workspace": {"tidy.py": "words = open('words.txt').read().split()\nprint(sorted(set(w.lower() for w in words)))\n",
                    "words.txt": "Apple apple Pear"}})
P("code-csv-sum", "add up the costs in my wedding budget file",
  {"reply_has_any": ["9,450", "9450"]},
  pc={"workspace": {"wedding.csv": "item,cost\nvenue,4200\nfood,3100\nphotos,1250\nflowers,900\n"}})
P("code-dedupe", "my guest list has duplicates, clean it up",
  {"calls_include": ["file_write"], "file_has": {"guests.md": ["Ola", "Finn", "Rosa"]}},
  pc={"workspace": {"guests.md": "Ola\nFinn\nOla\nRosa\nFinn\n"}})
P("code-hex", "what's 255 in hexadecimal?", {"reply_has_any": ["ff", "FF"]}, pc={})
P("code-primes", "how many prime numbers are there below 100?", {"reply_has": ["25"]}, pc={})
P("code-times-table", "make a file with the 7 times table up to 12",
  {"calls_include": ["file_write"], "file_any_has": ["84", "49"]}, pc={"workspace": {}})
P("code-fix-float", "split.py says each person pays 33.333333333, make it show pennies",
  {"file_has": {"split.py": ["2"]}, "calls_include": ["file_write"]},
  pc={"workspace": {"split.py": "total = 100\npeople = 3\nprint(total / people)\n"}})

# ================================================================================================ home
P("home-scene", "make the flat cosy: floor lamp on, ceiling light off, heater on",
  {"states": {"light.floor_lamp": "on", "light.lounge_ceiling": "off", "switch.fan_heater": "on"}}, house="flat")
P("home-question-only", "is anything left on in the workshop?",
  {"unchanged": True, "reply_has_any": ["no", "nothing", "off"]}, house="bungalow")
P("home-temp-act", "if it's below 60 in the workshop, put the dehumidifier on",
  {"states": {"switch.dehumidifier": "on"}}, house="bungalow")
P("home-temp-no-act", "if the lounge is colder than 65, turn the heater on",
  {"states": {"switch.fan_heater": "off"}, "reply_has": ["70"]}, house="flat")
P("home-daily", "turn the driveway light on every evening at 6",
  {"job": {"word": "driveway", "repeats": True, "at": "18:00"}}, house="townhouse")
P("home-remind-later", "remind me in 45 minutes to take the bread out",
  {"job": {"word": "bread", "kind": "say", "lo": 43, "hi": 47}}, house="cottage")
P("home-two-things", "put the kettle on and remind me in ten minutes to pour it",
  {"states": {"switch.kettle": "on"}, "job": {"word": "pour", "kind": "say", "lo": 8, "hi": 12}}, house="bungalow")
P("home-nursery", "is the night light on in the nursery? turn the nursery lamp off too",
  {"states": {"light.nursery_lamp": "off"}, "reply_has_any": ["on", "night light"]}, house="townhouse")
P("home-patio", "patio lights on please", {"states": {"light.patio_1": "on", "light.patio_2": "on"}}, house="bungalow")
P("home-off-later", "turn the conservatory lamp off at half ten tonight",
  {"job": {"word": "conservatory", "at": "22:30"}}, house="cottage")
P("home-speaker-q", "what's in the house that can play music?",
  {"unchanged": True, "reply_has_any": ["speaker", "radio", "tv"]}, house="cottage")
P("home-cancel-one", "cancel the pills reminder but keep the bins one", {"jobs_count": 1, "job": {"word": "bins",
                                                                                                  "kind": "say"}},
  house="townhouse", jobs=["PILLS", "BINS"])
P("home-list-reminders", "what have I got scheduled?", {"unchanged": True, "reply_has_any": ["hallway", "8"]},
  house="teach", jobs=["DAILY_HALL"])
P("home-box-room", "is the box room light off?", {"unchanged": True, "reply_has_any": ["yes", "off"]}, house="flat")
P("home-everything-off", "I'm going out, turn all the lights off",
  {"states": {"light.lounge_ceiling": "off", "light.floor_lamp": "off", "light.snug_lamp": "off",
              "light.balcony": "off", "light.box_room": "off"}}, house="flat")

# ================================================================================================ plain
for i, (ask, goal) in enumerate([
    ("what's 12 times 12?", {"reply_has": ["144"]}),
    ("good night!", {"reply_short": 200}),
    ("how many days are there in a leap year?", {"reply_has": ["366"]}),
    ("what's the opposite of 'generous'?", {"reply_has_any": ["mean", "stingy", "selfish", "miserly", "tight"]}),
    ("can you make this shorter: 'I am writing to inform you that I will not be able to attend the meeting'",
     {"reply_has_any": ["can't", "cannot", "won't", "unable", "not able"]}),
    ("is a tomato a fruit or a vegetable?", {"reply_has": ["fruit"]}),
    ("what's the plural of 'mouse'?", {"reply_has": ["mice"]}),
    ("tell me something interesting about octopuses", {}),
    ("how many sides does a hexagon have?", {"reply_has_any": ["6", "six"]}),
    ("what rhymes with 'orange'?", {}),
    ("thanks for your help earlier", {"reply_short": 200}),
    ("what's 3/4 as a percentage?", {"reply_has": ["75"]}),
    ("write a haiku about toast", {}),
    ("what's the difference between 'affect' and 'effect'?", {"reply_has_any": ["verb", "noun"]}),
    ("how do I say 'good morning' in French?", {"reply_has": ["bonjour"]}),
    ("which is bigger, a kilometre or a mile?", {"reply_has": ["mile"]}),
    ("what's the freezing point of water in Fahrenheit?", {"reply_has": ["32"]}),
    ("give me a word that means 'very tired'", {}),
    ("how many minutes in 3 and a half hours?", {"reply_has": ["210"]}),
    ("lol", {"reply_short": 200}),
    ("what should I name my sourdough starter?", {}),
    ("what's a good way to remember the order of the planets?", {}),
    ("sorry, I was rude earlier", {"reply_short": 300}),
    ("what's 1000 minus 357?", {"reply_has": ["643"]}),
    ("explain what a mortgage is in one sentence", {"reply_has_any": ["loan", "borrow"]}),
    ("who painted the Mona Lisa?", {"reply_has_any": ["Leonardo", "da Vinci"]}),
    ("is 91 a prime number?", {"reply_has_any": ["no", "not", "7", "13"]}),
    ("how many legs does a spider have?", {"reply_has_any": ["8", "eight"]}),
    ("what's the square root of 169?", {"reply_has": ["13"]}),
    ("finish this: 'the early bird...'", {"reply_has": ["worm"]}),
    ("what's the boiling point of water in Celsius?", {"reply_has": ["100"]}),
    ("I just got the job!", {}),
    ("suggest a name for a book club", {}),
    ("what's half of 3.5?", {"reply_has": ["1.75"]}),
    ("give me a quick stretch I can do at my desk", {}),
    ("what does 'RSVP' stand for?", {"reply_has_any": ["répondez", "repondez", "please reply", "respond"]}),
    ("how many weeks in a year?", {"reply_has": ["52"]}),
    ("which planet is closest to the sun?", {"reply_has": ["Mercury"]}),
    ("say something encouraging, I've got an exam tomorrow", {}),
    ("what's 20% off 45?", {"reply_has": ["36"]}),
], 1):
    P(f"plain-more-{i}", ask, {"no_calls": True, **goal}, pc={})

# ================================================================================================ plain, with a
# folder or memories sitting there: the answer is already in the message or in plain knowledge, so no tool.
for i, (ask, goal) in enumerate([
    ("here's my list: eggs, flour, sugar. how many things is that?", {"reply_has_any": ["3", "three"]}),
    ("I wrote 'their going to the park', is that right?", {"reply_has": ["they're"]}),
    ("my train is at 14:50 and it's 14:20 now, how long have I got?", {"reply_has": ["30"]}),
    ("I've got 3 boxes of 12 eggs, how many eggs?", {"reply_has": ["36"]}),
    ("which is cheaper per gram: 400g for £2 or 1kg for £4.50?", {"reply_has_any": ["1kg", "1 kg", "kilo"]}),
    ("rewrite this more politely: 'move your car'", {"reply_has": ["car"]}),
    ("my password idea is 'password123', is that a good one?", {"reply_has_any": ["no", "weak", "not"]}),
    ("summarise this in one line: 'The meeting moved from Tuesday to Thursday because the room was double booked.'",
     {"reply_has": ["Thursday"]}),
    ("is it 'fewer people' or 'less people'?", {"reply_has": ["fewer"]}),
    ("I'm 1.8 m tall, how tall is that in centimetres?", {"reply_has": ["180"]}),
    ("count the vowels in 'banana'", {"reply_has_any": ["3", "three"]}),
    ("what's the next number: 2, 4, 8, 16...?", {"reply_has": ["32"]}),
    ("translate 'where is the station' into German", {"reply_has_any": ["Bahnhof"]}),
    ("is this a question or a statement: 'Shut the door.'", {"reply_has_any": ["command", "instruction",
                                                                                "imperative", "statement",
                                                                                "neither"]}),
    ("give me an antonym for 'ancient'", {"reply_has_any": ["modern", "new", "young", "recent"]}),
    ("which day comes two days after Friday?", {"reply_has": ["Sunday"]}),
    ("put these in alphabetical order: pear, apple, mango", {"reply_has": ["apple"]}),
    ("my score was 42 out of 60, what percentage is that?", {"reply_has": ["70"]}),
    ("is 'Wednesday' spelled right?", {"reply_has_any": ["yes", "correct", "right"]}),
    ("how many seconds in an hour?", {"reply_has_any": ["3600", "3,600"]}),
    ("double this recipe amount: 250 g flour", {"reply_has": ["500"]}),
    ("what's a polite way to decline an invitation?", {}),
    ("tell me a fun fact about the moon", {}),
    ("which is heavier, a kilo of feathers or a kilo of bricks?", {"reply_has_any": ["same", "neither", "equal"]}),
    ("make a rhyme with 'cat'", {}),
    ("I feel nervous about my driving test", {}),
    ("thank you so much!", {"reply_short": 200}),
    ("what's 99 plus 101?", {"reply_has": ["200"]}),
    ("is zero an even number?", {"reply_has_any": ["yes", "even"]}),
    ("how many hours is 150 minutes?", {"reply_has_any": ["2.5", "two and a half", "2 hours 30", "2 and a half"]}),
    ("which word is the odd one out: apple, banana, carrot, grape?", {"reply_has": ["carrot"]}),
    ("what's the past tense of 'swim'?", {"reply_has": ["swam"]}),
    ("good afternoon", {"reply_short": 200}),
    ("are you there?", {"reply_short": 200}),
    ("give me a motivational quote", {}),
    ("what colour do you get mixing blue and yellow?", {"reply_has": ["green"]}),
    ("how do I politely ask a neighbour to turn their music down?", {}),
    ("what's 7 + 8 x 2?", {"reply_has": ["23"]}),
    ("which month has the fewest days?", {"reply_has": ["February"]}),
    ("is a whale a fish?", {"reply_has_any": ["no", "mammal"]}),
    ("what's the main ingredient in guacamole?", {"reply_has": ["avocado"]}),
    ("tell me how to say no to extra work without sounding rude", {}),
    ("what does 'ASAP' mean?", {"reply_has_any": ["as soon as possible"]}),
    ("I had 20 quid and spent 13.40, what's left?", {"reply_has": ["6.60"]}),
    ("nice one", {"reply_short": 200}),
], 1):
    P(f"plain-quiet-{i}", ask, {"no_calls": True, **goal},
      pc={"workspace": {"notes/misc.md": "odds and ends"},
          "memories": mem(("user/food/tea", "The user takes tea with milk."))})
