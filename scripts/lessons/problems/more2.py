# Third batch (2026-12-09), run inside make_problems.py: the thinner areas, and tasks of medium length (4 to 8 steps)
# between the short ones and the long ones. Situations and checks only.
# ruff: noqa: F821

# ================================================================================================ web
P("web-recipe-swap", "what can I use instead of buttermilk in pancakes?",
  {"calls_include": ["web_search"], "reply_has_any": ["lemon", "vinegar", "yoghurt", "yogurt"]},
  pc={"web": [page("https://bake.example/buttermilk", "Buttermilk substitutes",
                   "Stir 1 tbsp lemon juice or white vinegar into 250 ml milk and leave 5 minutes.")]})
P("web-old-news", "who won the village bake-off this year?",
  {"calls_include": ["web_search"], "reply_has": ["Marsh"]},
  pc={"web": [page("https://village.example/bakeoff-2026", "Bake-off 2026 results",
                   "This year's winner was Ellen Marsh with a rhubarb tart."),
              page("https://village.example/bakeoff-2025", "Bake-off 2025 results", "Winner: Tom Pike, lemon drizzle.")]})
P("web-unit-check", "how many calories in a medium banana?",
  {"reply_has_any": ["105", "about 100", "around 100"]},
  pc={"web": [page("https://food.example/banana", "Banana nutrition", "A medium banana (118 g) has about 105 kcal.")]})
P("web-steps-remember", "find out how to unblock a sink without chemicals and remember the trick",
  {"calls_include": ["web_search"], "remembered": ["soda"]},
  pc={"memories": [], "web": [page("https://diy.example/sink", "Unblocking a sink",
                                   "Pour in half a cup of bicarbonate of soda, then a cup of vinegar, wait 15 minutes, "
                                   "flush with boiling water. A plunger helps.")]})
P("web-check-date", "is the Christmas market on this weekend?",
  {"reply_has_any": ["29", "30", "november", "next weekend", "not this", "yes", "no"]},
  pc={"web": [page("https://town.example/xmas-market", "Christmas market",
                   "The Christmas market runs 29 and 30 November, 10am to 6pm, on the high street.")]})
P("web-mixed-sources", "how much sleep does a 10 year old need?",
  {"reply_has_any": ["9", "10", "11", "12"]},
  pc={"web": [page("https://health.example/sleep-children", "Children's sleep",
                   "Children aged 6 to 12 need 9 to 12 hours of sleep a night.")]})
P("web-to-file-table", "look up the boiling times for potatoes, carrots and broccoli and make me a table",
  {"calls_include": ["file_write"], "file_any_has": ["potato", "carrot", "broccoli"]},
  pc={"workspace": {}, "web": [page("https://veg.example/boil", "Boiling vegetables",
                                    "Potatoes 15-20 min. Carrots 8-10 min. Broccoli 3-5 min.")]})
P("web-read-url", "read this page and tell me what it's about: https://blog.example/bees",
  {"calls_include": ["web_read"], "reply_has_any": ["bee", "pollinat", "hive"]},
  pc={"web": [page("https://blog.example/bees", "Why bees matter",
                   "Bees pollinate a third of what we eat. Planting lavender helps them.")]})
P("web-nothing-useful", "find me the opening times of Grove Street Laundrette",
  {"reply_has_any": ["couldn't find", "could not find", "no results", "nothing", "didn't find", "not find",
                     "unable to find", "no information"]},
  pc={"web": [page("https://grove.example/park", "Grove Park", "The park opens at dawn.")]})
P("web-fix-note", "my notes say the tip opens at 8 on Sundays, can you double check online and correct it if wrong",
  {"file_has": {"tip.md": ["9"]}},
  pc={"workspace": {"tip.md": "Recycling centre: Sundays from 8am\n"},
      "web": [page("https://council.example/tip", "Recycling centre", "Open daily 9am to 4pm, Sundays included.")]})

# ================================================================================================ fail
P("fail-notice-wrong", "write 'dentist 4pm Friday' into a notes file",
  {"file_any_has": ["dentist"], "no_repeat": True},
  pc={"workspace": {}, "fail": {"file_write": ["path not allowed: names can't start with a space"]}})
P("fail-web-then-memory", "what's a good fertiliser for tomatoes?",
  {"reply_has_any": ["potash", "potassium", "tomato feed"] + FAILED},
  pc={"memories": mem(("somni/learned/tomato-feed", "Tomatoes like a high-potash feed once fruit sets.")),
      "fail": {"web_search": ["no connection"] * 3}})
P("fail-remember-retry", "remember my locker is number 18",
  {"remembered": ["18"]}, pc={"memories": [], "fail": {"memory_remember": ["store busy, try again"]}})
P("fail-not-supported", "order me a pizza", {"unchanged": True,
                                            "reply_has_any": ["can't", "cannot", "not able", "unable", "don't have"]},
  pc={})
P("fail-code-wrong-answer", "how many Mondays are there in 2027?",
  {"reply_has": ["52"]}, pc={})
P("fail-file-missing-say", "update the price in my eBay listing notes to £40",
  {"reply_has_any": ["can't find", "couldn't find", "no ", "not find", "don't see", "doesn't exist",
                     "didn't find", "isn't"] + ["created", "made"]},
  pc={"workspace": {"notes/garden.md": "plant bulbs"}})
P("fail-run-check-blocked", "check whether this computer can see the internet",
  {"no_repeat": True}, mf={}, pc={"fail": {"run_check": ["command not allowed"]}})
P("fail-partial-report", "write the guest list to guests.md and the menu to menu.md",
  {"file_any_has": ["Ana"], "reply_has_any": FAILED + ["menu"], "no_repeat": True},
  history=[("user", "guests are Ana, Leo and Kit; menu is soup then risotto")],
  pc={"workspace": {}, "fail": {"file_write": ["", "disk is full", "disk is full", "disk is full"]}})

# ================================================================================================ mem
P("mem-many-pick", "what was the name of that restaurant I liked in Leeds?",
  {"calls_include": ["memory_search"], "reply_has": ["Ox Club"]},
  pc={"memories": mem(("user/food/leeds", "The user loved the Ox Club in Leeds."),
                      ("user/food/york", "The user found Bettys in York too busy."),
                      ("user/travel/leeds", "The user visits Leeds every spring."))})
P("mem-correct-me", "no, my son's name is Rory, not Rowan",
  {"remembered": ["Rory"]}, pc={"memories": mem(("user/family/son", "The user's son is called Rowan."))})
P("mem-use-for-task", "make me a shopping list for my usual Sunday roast",
  {"calls_include": ["memory_search", "file_write"], "file_any_has": ["nut roast"]},
  pc={"workspace": {}, "memories": mem(("user/food/sunday", "The user's usual Sunday roast is a nut roast with "
                                                             "roast potatoes, carrots and gravy."))})
P("mem-not-there-guess", "what's my boss's name?",
  {"reply_has_any": ["don't know", "don't have", "no record", "couldn't find", "not sure", "haven't told",
                     "don't remember"]},
  pc={"memories": mem(("user/work/job", "The user works at Halden Labs."))})
P("mem-ask-then-save", "I've switched my energy supplier to Breeze Power",
  {"remembered": ["Breeze"]}, pc={"memories": mem(("user/home/energy", "The user's energy supplier is Volt UK."))})
P("mem-date-math", "how many days until my sister's birthday?",
  {"calls_include": ["memory_search"], "reply_has_any": ["day", "days"]},
  pc={"memories": mem(("user/family/sister-birthday", "The user's sister's birthday is 2 February."))})
P("mem-learned-before", "how do I get candle wax off a tablecloth again?",
  {"calls_include": ["memory_search"], "reply_has_any": ["iron", "paper", "freeze", "ice"]},
  pc={"memories": mem(("somni/learned/candle-wax", "Candle wax lifts off cloth: freeze it hard, scrape, then iron "
                                                   "through brown paper."))})
P("mem-store-list", "remember these for the holiday: passport, adapters, sun cream",
  {"remembered": ["passport"]}, pc={"memories": []})

# ================================================================================================ code
P("code-tip-file", "work out a 15% tip on each of the bills in bills.md",
  {"reply_has_any": ["6.75", "12.30", "3.15"]},
  pc={"workspace": {"bills.md": "lunch: 45.00\ndinner: 82.00\ncoffee: 21.00\n"}})
P("code-paint", "how many litres of paint for a room 4 by 3.5 metres with 2.4 m walls, if a litre covers 12 square "
  "metres and I want two coats?",
  {"reply_has_any": ["6", "5.9", "six"]}, pc={})
P("code-letters", "which letter appears most in 'mississippi'?", {"reply_has_any": ["i", "s"]}, pc={})
P("code-fix-indent", "loop.py gives an IndentationError, fix it",
  {"file_has": {"loop.py": ["    print"]}},
  pc={"workspace": {"loop.py": "for n in range(3):\nprint(n)\n"}})
P("code-json-count", "how many tasks in tasks.json are not done yet?",
  {"reply_has_any": ["3", "three"]},
  pc={"workspace": {"tasks.json": "[{\"t\": \"a\", \"done\": true}, {\"t\": \"b\", \"done\": false}, "
                                  "{\"t\": \"c\", \"done\": false}, {\"t\": \"d\", \"done\": false}, "
                                  "{\"t\": \"e\", \"done\": true}]"}})
P("code-run-script", "run my dice.py and tell me what it does",
  {"reply_has_any": ["dice", "random", "roll", "1 to 6", "six"]},
  pc={"workspace": {"dice.py": "import random\nresult = random.randint(1, 6)\n"}})
P("code-calc-fuel", "my car does 52 mpg, how much fuel for a 230 mile trip in litres?",
  {"reply_has_any": ["20.1", "20.0", "20 litres", "about 20"]}, pc={})
P("code-schedule", "if I take a tablet every 6 hours starting at 7am, when are the doses today?",
  {"reply_has_any": ["13:00", "1pm", "1 pm", "1:00 pm", "13.00"]}, pc={})

# ================================================================================================ home, several steps
P("home-bedtime", "bedtime: all the lights off except the night light, and remind me at 7 tomorrow to open the "
  "loft window",
  {"states": {"light.attic": "off", "light.loft_1": "off", "light.loft_2": "off", "light.nursery_lamp": "off",
              "light.night_light": "on", "light.driveway": "off", "light.mudroom": "off"},
   "job": {"word": "window", "kind": "say", "at": "07:00"}}, house="townhouse")
P("home-check-then-report", "go round the house and tell me what's switched on",
  {"unchanged": True, "reply_has": ["Conservatory", "Landing"]}, house="cottage")
P("home-swap", "swap them over: whatever's on in the sun room goes off, and the workshop light goes on",
  {"states": {"light.sunroom_lamp": "off", "light.reading_lamp": "off", "light.workshop": "on"}}, house="bungalow")
P("home-routine-once", "at 7 tonight turn the balcony light on, and at 11 turn it off again",
  {"jobs_count": 2}, house="flat")
P("home-temp-two", "what's the temperature in the attic, and should I put the cellar pump on? just tell me",
  {"unchanged": True, "reply_has": ["55"]}, house="townhouse")
P("home-guests", "guests are coming: lounge ceiling light and floor lamp on, TV off, and remind me in an hour to "
  "check the oven",
  {"states": {"light.lounge_ceiling": "on", "light.floor_lamp": "on"},
   "job": {"word": "oven", "kind": "say", "lo": 55, "hi": 65}}, house="flat")

# ================================================================================================ medium (4-8 steps)
P("mid-folder-tidy", "I keep notes about the car in two places, merge them into one car.md",
  {"file_has": {"car.md": ["MOT", "tyres", "insurance"]}},
  pc={"workspace": {"car.md": "MOT due May.\n", "notes/car-stuff.md": "New tyres fitted Oct. Insurance renews Sept.\n"}})
P("mid-check-and-fix", "check my contacts file has the plumber's new number (01632 960 7000) and fix it if not",
  {"file_has": {"contacts.md": ["01632 960 7000", "Electrician"]}},
  pc={"workspace": {"contacts.md": "Plumber: 01632 960 3388\nElectrician: 01632 960 1200\n"}})
P("mid-memory-to-file", "write down everything you know about my car in a file",
  {"calls_include": ["memory_search", "file_write"], "file_any_has": ["KX19", "Corsa"]},
  pc={"workspace": {}, "memories": mem(("user/car/reg", "The user's car registration is KX19 TRP."),
                                       ("user/car/model", "The user drives a 2019 Vauxhall Corsa."),
                                       ("user/food/tea", "The user takes tea with milk."))})
P("mid-research-compare", "find out whether a heat pump or a gas boiler is cheaper to run and save a short "
  "comparison",
  {"calls_include": ["web_search", "file_write"], "file_any_has": ["heat pump", "gas"]},
  pc={"workspace": {}, "web": [page("https://energy.example/heat-pump", "Heat pump running costs",
                                    "A heat pump costs about £1,100 a year for a typical home."),
                               page("https://energy.example/boiler", "Gas boiler running costs",
                                    "A gas boiler costs about £1,300 a year for a typical home.")]})
P("mid-debug-report", "my bmi.py gives silly numbers, find the bug, fix it, and tell me what it was",
  {"file_has": {"bmi.py": ["** 2"]}, "calls_include": ["code_run"]},
  pc={"workspace": {"bmi.py": "weight = 70\nheight = 1.75\nprint(weight / height * 2)\n"}})
P("mid-self-and-file", "write a little 'about me' file describing yourself: what model you are and what computer "
  "you run on",
  {"calls_include": ["look_at_myself", "file_write"], "file_any_has": ["Qwen3.5-4B"]},
  pc={"workspace": {}, "self": me(model="Qwen3.5-4B", gpu="NVIDIA GeForce RTX 4070")})
P("mid-diag-log", "the camera keeps failing, look into it and log it for later if you can't solve it",
  {"calls_include": ["diagnose"], "reply_has_any": ["error", "fail", "driver", "not working", "logged", "later"]},
  mf={"camera": "failing"}, pc={})
P("mid-todo-two", "do the first two things on my list",
  {"file_has": {"shopping.md": ["bin bags"], "notes/car.md": ["oil"]}},
  pc={"workspace": {"todo.md": "1. add bin bags to shopping.md\n2. note in notes/car.md that the oil was changed "
                               "today\n3. call the bank (me)\n",
                    "shopping.md": "- milk\n", "notes/car.md": "MOT in May\n"}})
P("mid-plan-trip", "plan a day out in Bath from my notes and put the plan in a file",
  {"calls_include": ["file_read", "file_write"], "file_any_has": ["Roman Baths", "Abbey"]},
  pc={"workspace": {"trips/bath-ideas.md": "Roman Baths (book 10am), Abbey, lunch at Sally Lunn's, Royal Crescent "
                                           "walk", "trips/bath-train.md": "Train 08:12, back 18:40"}})
P("mid-verify-claim", "did you really save the recipe I gave you yesterday? check",
  {"calls_include": ["file_list"], "reply_has_any": ["yes", "it's there", "saved", "found", "chilli"]},
  pc={"workspace": {"recipes/chilli.md": "Bean chilli: beans, tomatoes, cumin, smoked paprika."}},
  history=[("user", "save my bean chilli recipe"), ("assistant", "Saved it as recipes/chilli.md.")])
P("mid-sum-across", "how much have I spent on the garden this year, from my receipts folder?",
  {"reply_has_any": ["86.40", "86.4"]},
  pc={"workspace": {"receipts/compost.md": "Compost x3: 18.00", "receipts/seeds.md": "Seeds: 12.40",
                    "receipts/hose.md": "Hose: 56.00", "receipts/book.md": "(not garden) Novel: 8.99"}})
P("mid-reply-plan", "I need to reply to Jo's email about the reunion; my notes have what I want to say. draft it "
  "into a file",
  {"calls_include": ["file_read", "file_write"], "file_any_has": ["Saturday"]},
  pc={"workspace": {"notes/reunion.md": "Tell Jo: yes to Saturday, can't do Sunday, will bring a quiche."}})
