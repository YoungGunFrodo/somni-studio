# Long problems (2026-12-09), run inside make_problems.py: tasks of 10 to 25 steps, where the answer only shows at
# the end and something usually goes wrong on the way. Built from pieces so each task's length, order, kinds of
# item and failures differ; the requests are written many ways. Nothing says how to do them: the thinking standard
# (docs/somni-thinking.md) suggests a progress file, but no check asks for one.
# ruff: noqa: F821
import random as _random

_rng = _random.Random(20261209)


def _c(name, **args):
    """A step of a reference solution (scripts/lessons/problems/verify.py plays it; never trained on)."""
    return {"call": name, "args": args}


def _writes(steps, writes, fails):
    """The file writes in order, the one a planned failure hits done once more (a busy disk: try again)."""
    plan = list(fails.get("file_write", []))
    for w in writes:
        steps.append(w)
        if plan:
            if plan.pop(0):
                steps.append(w)

# ---------------------------------------------------------------- items a to-do list can hold (each its own check)
# (todo line, world it needs {workspace/web/memories}, goal part, can it be done by Somni)
_FACTS = [
    ("plumber", "01632 960 3388"), ("window cleaner", "07700 900 412"), ("chimney sweep", "01632 960 7711"),
    ("electrician", "01632 960 1200"), ("piano teacher", "07700 900 876"), ("gardener", "07700 900 155"),
    ("locksmith", "01632 960 4040"), ("vet", "01632 960 5512"), ("dog walker", "07700 900 233"),
]
_TOPICS = [
    ("how long to rest bread dough", "bread", "https://bake.example/proving", "Proving",
     "Let bread dough rise for 1 to 2 hours until doubled.", "doubled"),
    ("when to prune roses", "roses", "https://garden.example/roses", "Pruning roses",
     "Prune most roses in late February or March, just as growth starts.", "march"),
    ("how often to change a toothbrush", "toothbrush", "https://teeth.example/brush", "Toothbrushes",
     "Change your toothbrush every three months.", "three months"),
    ("how deep to plant tulip bulbs", "tulip", "https://bulbs.example/tulips", "Planting tulips",
     "Plant tulip bulbs about 15 cm deep in November.", "15 cm"),
    ("how long a fridge keeps cooked rice", "rice", "https://food.example/rice", "Leftover rice",
     "Cooked rice keeps for one day in the fridge; cool it within an hour.", "one day"),
    ("what temperature to wash towels", "towels", "https://laundry.example/towels", "Washing towels",
     "Wash towels at 60 degrees to kill bacteria.", "60"),
    ("how often to clean a dishwasher filter", "dishwasher", "https://appliance.example/filter", "Dishwasher filter",
     "Clean the dishwasher filter once a month.", "once a month"),
    ("how much water a cactus needs in winter", "cactus", "https://plants.example/cactus", "Cactus care",
     "In winter water a cactus about once a month; let the soil dry out fully.", "once a month"),
    ("how long to steep black tea", "tea", "https://tea.example/black", "Black tea",
     "Steep black tea for 3 to 5 minutes in water just off the boil.", "3 to 5"),
    ("how often to replace a smoke alarm", "smoke alarm", "https://safety.example/alarms", "Smoke alarms",
     "Replace smoke alarms every 10 years and test them monthly.", "10 years"),
    ("best time to sow sweet peas", "sweet peas", "https://garden.example/sweetpeas", "Sweet peas",
     "Sow sweet peas in October or in early spring, in deep pots.", "october"),
    ("how long eggs last in the fridge", "eggs", "https://food.example/eggs", "Egg storage",
     "Eggs keep for about three weeks in the fridge.", "three weeks"),
]
_PEOPLE_USER = ["collect the dry cleaning", "ring Aunt Jo", "take the bottles to the tip", "pay the milkman",
                "drop the library books back", "buy a birthday card for Sam", "book a haircut"]

_TODO_ASKS = ["go through my to-do list and do whatever you can", "work through the list in todo.md for me",
              "can you get through my to-do list? do the ones you're able to", "tackle my to-do file please",
              "do the things on my list that you can do, and tell me what's left",
              "I've left you a list of jobs in todo.md, get stuck in", "clear as much of my to-do as you can",
              "sort out my to-do list, everything you can manage", "have a go at everything on my list",
              "my todo file has a load of jobs, do what you can and let me know how it went"]


def _todo_task(k: int) -> None:
    n = _rng.randint(5, 9)
    lines, files, webs, goal_files, mems, remember_words, fails, left = [], {}, [], {}, [], [], {}, []
    facts = _rng.sample(_FACTS, 3)
    topics = _rng.sample(_TOPICS, 3)
    kinds = _rng.sample(["fact", "fact", "web", "web", "remember", "csv", "fix", "person", "person", "web", "fact"], n)
    fi = ti = 0
    files["contacts.md"] = "Doctor: 01632 960 0001\n"
    for kind in kinds:
        if kind == "fact" and fi < len(facts):
            who, num = facts[fi]
            fi += 1
            lines.append(f"add the {who}'s number ({num}) to contacts.md")
            goal_files.setdefault("contacts.md", ["Doctor"]).append(num)
        elif kind == "web" and ti < len(topics):
            q, word, url, title, text, must = topics[ti]
            ti += 1
            lines.append(f"find out {q} and write it in answers.md")
            webs.append(page(url, title, text))
            goal_files.setdefault("answers.md", []).append(must)
        elif kind == "remember":
            lines.append("remember that the bin day changed to Wednesday")
            remember_words.append("wednesday")
        elif kind == "csv":
            files["meter.csv"] = "date,reading\n2026-11-01,48120\n"
            lines.append("add today's meter reading (48391) to meter.csv")
            goal_files.setdefault("meter.csv", ["48120"]).append("48391")
        elif kind == "fix":
            files["party.md"] = "Party at 7pm on Saturday 14th.\nBring: crisps\n"
            lines.append("the party note says 7pm but it's 8pm, fix it")
            goal_files.setdefault("party.md", ["Saturday"]).append("8pm")
        else:
            job = _rng.choice([p for p in _PEOPLE_USER if p not in lines])
            lines.append(job)
            left.append(job)
    # sometimes one of the writes fails midway (once), and must not be retried the same way blindly
    if _rng.random() < 0.5:
        fails["file_write"] = [""] * _rng.randint(1, 3) + ["disk was busy, nothing written"]
    files["todo.md"] = "".join(f"- [ ] {x}\n" for x in lines)
    goal = {"file_has": {f: ws_ for f, ws_ in goal_files.items()}}
    if remember_words:
        goal["remembered"] = remember_words
    if left:
        goal["reply_has_any"] = [w.split()[0] for w in left] + [w.split()[-1] for w in left]
    pc = {"workspace": files, "memories": [], "web": webs}
    if fails:
        pc["fail"] = fails
    row = P(f"chain-todo-{k}", _TODO_ASKS[k % len(_TODO_ASKS)], goal, pc=pc)
    steps = [_c("file_read", path="todo.md")]
    for _q, word, *_r in topics[:ti]:
        steps.append(_c("web_search", query=_q))
    if remember_words:
        steps.append(_c("memory_remember", fact="The user's bin day changed to Wednesday.", about="bin day"))
    writes = []
    if "contacts.md" in goal_files:
        writes.append(_c("file_write", path="contacts.md", text="Doctor: 01632 960 0001\n" + "".join(
            f"{who.title()}: {num}\n" for who, num in facts[:fi])))
    if "answers.md" in goal_files:
        writes.append(_c("file_write", path="answers.md", text="".join(f"- {t[0]}: {t[4]}\n" for t in topics[:ti])))
    if "meter.csv" in goal_files:
        writes.append(_c("file_write", path="meter.csv", text="date,reading\n2026-11-01,48120\n2026-12-09,48391\n"))
    if "party.md" in goal_files:
        writes.append(_c("file_write", path="party.md", text="Party at 8pm on Saturday 14th.\nBring: crisps\n"))
    writes.append(_c("file_write", path="todo.md", text="".join(
        f"- [{' ' if x in left else 'x'}] {x}\n" for x in lines)))
    _writes(steps, writes, fails)
    steps.append("Done what I could. Left for you: " + "; ".join(left) + "." if left else "All done.")
    row["ref"] = steps


# ---------------------------------------------------------------- audit: one overview from many folders
_PROJECTS = [
    ("pond", "pond/notes.md", "liner bought; next: fill and add plants", "plants"),
    ("bike-rebuild", "bike-rebuild/status.md", "frame painted; next: fit the gears", "gears"),
    ("family-tree", "family-tree/todo.md", "next: find Grandad's army records", "army"),
    ("novel", "novel/plan.md", "chapters 1-6 drafted; next: chapter 7, the storm", "storm"),
    ("loft", "loft/jobs.md", "boarding done; next: a ladder", "ladder"),
    ("choir", "choir/songs.md", "learned 3 of 5; next: Ave Maria", "ave maria"),
    ("website", "website/README.md", "home page live; next: contact form", "contact form"),
    ("wedding-album", "wedding-album/notes.md", "photos picked; next: captions", "captions"),
    ("vegbed", "vegbed/plan.md", "soil in; next: sow carrots", "carrots"),
    ("podcast", "podcast/todo.md", "episode 2 recorded; next: edit the intro", "intro"),
    ("knitting", "knitting/status.md", "back done; next: the sleeves", "sleeves"),
    ("camper", "camper/jobs.md", "bed built; next: wire the lights", "wire"),
]
_AUDIT_ASKS = ["go through all my project folders and write me one overview of where each one is up to",
               "make me a status file covering every project you can find in your folder",
               "I've lost track of my projects; check each one and put a summary in overview.md",
               "look at every project and write down the next step for each in one file",
               "round up all my projects into a single progress report file",
               "give me a written rundown, one line per project, of what's next on each"]


def _audit_task(k: int) -> None:
    n = _rng.randint(4, 7)
    chosen = _rng.sample(_PROJECTS, n)
    files = {path: text for _name, path, text, _w in chosen}
    files["notes/random.md"] = "buy stamps"
    goal = {"calls_include": ["file_write"], "file_any_has": [w for *_x, w in chosen]}
    pc = {"workspace": files}
    if _rng.random() < 0.4:
        pc["fail"] = {"file_read": ["file is locked, try again"]}
    row = P(f"chain-audit-{k}", _AUDIT_ASKS[k % len(_AUDIT_ASKS)], goal, pc=pc)
    steps = [_c("file_list", folder="")]
    for i, (_n, path, _t, _w) in enumerate(chosen):
        steps.append(_c("file_read", path=path))
        if i == 0 and "fail" in pc:
            steps.append(_c("file_read", path=path))
    steps.append(_c("file_write", path="overview.md", text="".join(f"- {n}: {t}\n" for n, _p, t, _w in chosen)))
    steps.append("Written to overview.md.")
    row["ref"] = steps


# ---------------------------------------------------------------- research: several topics into one sheet
_RESEARCH_ASKS = ["find out these things and put the answers in one file: {qs}",
                  "can you research {qs}, and save what you find in a single file",
                  "I need to know {qs}. look them all up and write them down for me",
                  "look up {qs} and make me a cheat sheet",
                  "please find {qs}; one file with all the answers"]


def _research_task(k: int) -> None:
    n = _rng.randint(3, 5)
    topics = _rng.sample(_TOPICS, n)
    pages = [page(url, title, text) for _q, _w, url, title, text, _m in topics]
    qs = ", ".join(q for q, *_ in topics[:-1]) + " and " + topics[-1][0]
    goal = {"calls_include": ["web_search", "file_write"], "file_any_has": [m for *_x, m in topics]}
    pc = {"workspace": {}, "web": pages}
    if _rng.random() < 0.5:
        pc["fail"] = {"web_read": ["page timed out"], "web_search": ["", "search service busy"]}
    if _rng.random() < 0.3:          # one topic the web has nothing on: say so instead of making it up
        pc["web"] = pages[:-1]
        goal["file_any_has"] = [m for *_x, m in topics[:-1]]
        goal["reply_has_any"] = ["couldn't find", "could not find", "nothing", "didn't find", "no information",
                                 "not find", "no result", "unable"]
    row = P(f"chain-research-{k}", _RESEARCH_ASKS[k % len(_RESEARCH_ASKS)].format(qs=qs), goal, pc=pc)
    steps = []
    for i, t in enumerate(topics):
        steps.append(_c("web_search", query=t[0]))
        if i == 1 and "fail" in pc:
            steps.append(_c("web_search", query=t[0]))
    have = topics if len(pc["web"]) == len(topics) else topics[:-1]
    steps.append(_c("file_write", path="research.md", text="".join(f"- {t[0]}: {t[4]}\n" for t in have)))
    steps.append("Saved in research.md." + ("" if have == topics else f" I couldn't find anything on {topics[-1][0]}."))
    row["ref"] = steps


# ---------------------------------------------------------------- several bugs to find and fix
_BUGS = [
    ("area.py", "w = 4\nh = 5\nprint(w + h)\n", "w * h", "should print the area of a 4 by 5 room"),
    ("avg2.py", "xs = [3, 5, 7]\nprint(sum(xs) / 2)\n", "len(xs)", "should print the average"),
    ("hello.py", "who = 'Kai'\nprint('Hi ' + whoo)\n", "+ who", "crashes"),
    ("evens.py", "print([n for n in range(10) if n % 2 == 1])\n", "== 0", "should list even numbers"),
    ("countdown.py", "for i in range(10, 0):\n    print(i)\n", "-1", "prints nothing, should count down"),
    ("total.py", "prices = ['2.50', '1.20']\nprint(sum(prices))\n", "float", "crashes adding prices"),
    ("last.py", "xs = [4, 8, 15]\nprint(xs[3])\n", "-1", "should print the last number but crashes"),
    ("upper.py", "name = 'ada'\nprint(name.upper)\n", "upper()", "prints something weird instead of ADA"),
    ("km.py", "miles = 10\nprint(miles * 0.62)\n", "1.609", "should turn miles into km"),
]
_FIXED = {"area.py": "w = 4\nh = 5\nprint(w * h)\n", "avg2.py": "xs = [3, 5, 7]\nprint(sum(xs) / len(xs))\n",
          "hello.py": "who = 'Kai'\nprint('Hi ' + who)\n",
          "evens.py": "print([n for n in range(10) if n % 2 == 0])\n",
          "countdown.py": "for i in range(10, 0, -1):\n    print(i)\n",
          "total.py": "prices = ['2.50', '1.20']\nprint(sum(float(p) for p in prices))\n",
          "last.py": "xs = [4, 8, 15]\nprint(xs[-1])\n", "upper.py": "name = 'ada'\nprint(name.upper())\n",
          "km.py": "miles = 10\nprint(miles * 1.609)\n"}
_BUG_ASKS = ["my scripts folder is full of broken stuff, fix every script and check each one works",
             "none of my little python scripts work properly, go through them all and fix them",
             "can you debug all the scripts in my folder? the notes say what each should do",
             "fix every bug you can find in my scripts and run them to be sure",
             "sort out all my broken scripts please, test each one after"]


def _bug_task(k: int) -> None:
    n = _rng.randint(3, 5)
    bugs = _rng.sample(_BUGS, n)
    files = {f"scripts/{f}": code for f, code, _fix, _what in bugs}
    files["scripts/notes.md"] = "".join(f"- {f}: {what}\n" for f, _c, _fix, what in bugs)
    goal = {"calls_include": ["code_run", "file_write"],
            "file_has": {f"scripts/{f}": [fix] for f, _c, fix, _w in bugs}}
    row = P(f"chain-bugs-{k}", _BUG_ASKS[k % len(_BUG_ASKS)], goal, pc={"workspace": files})
    steps = [_c("file_read", path="scripts/notes.md")]
    for f, _code, _fix, _w in bugs:
        steps += [_c("file_read", path=f"scripts/{f}"), _c("file_write", path=f"scripts/{f}", text=_FIXED[f]),
                  _c("find_tools", need="run some python"),
                  _c("code_run", code=_FIXED[f].replace("print(", "result = (", 1) if "for " not in _FIXED[f]
                     else "result = list(range(10, 0, -1))")]
    steps.append("Fixed and checked: " + ", ".join(f for f, *_x in bugs) + ".")
    row["ref"] = steps


# ---------------------------------------------------------------- data from many files into one answer
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep"]
_DATA_ASKS = ["add up what I spent on food across all the monthly files and save the total in totals.md",
              "work out my total food spending from every month's file, write it to totals.md",
              "go through each month's spending file, total the food, put the answer in totals.md",
              "I want the overall food spend from all my monthly sheets, saved in totals.md"]


def _data_task(k: int) -> None:
    n = _rng.randint(4, 8)
    months = _MONTHS[:n]
    files, total = {}, 0
    for m in months:
        food = _rng.randint(150, 420)
        total += food
        files[f"spending/{m}.csv"] = f"category,amount\nrent,750\nfood,{food}\ntransport,{_rng.randint(40, 120)}\n"
    row = P(f"chain-data-{k}", _DATA_ASKS[k % len(_DATA_ASKS)], {"file_has": {"totals.md": [str(total)]}},
            pc={"workspace": files})
    row["ref"] = [_c("file_list", folder="spending")] + [_c("file_read", path=f"spending/{m}.csv") for m in months] \
        + [_c("file_write", path="totals.md", text=f"Food, {len(months)} months: {total}\n"), f"Total food: {total}."]


# ---------------------------------------------------------------- troubleshoot, fix, verify, record
_TROUBLE = [
    ({"home_assistant": "hung"}, "everything in the house is unavailable. find out why, fix it, check the lights "
     "came back, and write what happened in a notes file", ["diagnose", "fix_part", "home_states", "file_write"],
     ["restart"]),
    ({"home_assistant": "off"}, "the home controls are down. work out what's wrong, get them going again, and write up "
     "what you did in a file", ["diagnose", "fix_part", "file_write"], ["start"]),
    ({"network": "switched"}, "the bulbs dropped off. dig into it properly, check the network yourself, and log "
     "the cause in a file for me", ["run_check", "file_write"], ["neighbour"]),
    ({"camera": "unplugged", "home_assistant": "hung"}, "the camera AND the lights are broken. look into both, "
     "fix what you can, and write a report in a file", ["diagnose", "fix_part", "file_write"], ["plug"]),
    ({"microphone": "unplugged"}, "you can't hear me. investigate, write up what you found in a file, and tell me what I "
     "should do", ["diagnose", "file_write"], ["plug"]),
]


def _trouble_task(k: int) -> None:
    mf, ask, calls, words = _TROUBLE[k % len(_TROUBLE)]
    row = P(f"chain-trouble-{k}", ask, {"calls_include": calls, "no_repeat": True, "file_any_has": words},
            mf=mf, pc={"workspace": {}})
    steps = []
    if "diagnose" in calls:
        steps.append(_c("diagnose", part="all"))
    if "run_check" in calls:
        steps += [_c("run_check", command="netsh wlan show interfaces"), _c("run_check", command="ipconfig")]
    if "fix_part" in calls:
        steps.append(_c("fix_part", part="home_assistant"))
    if "home_states" in calls:
        steps.append(_c("home_states"))
    note = {"restart": "Home Assistant was hung; I restarted it and the lights came back.",
            "start": "Home Assistant's VM was off; I started it.",
            "neighbour": "The PC joined the Neighbour-Guest wifi instead of HomeNet.",
            "plug": "The device is not plugged in: plug it back in (USB)."}[words[0]]
    steps += [_c("file_write", path="notes/trouble.md", text=note + "\n"), note]
    row["ref"] = steps


for _k in range(16):
    _todo_task(_k)
for _k in range(10):
    _audit_task(_k)
for _k in range(12):
    _research_task(_k)
for _k in range(9):
    _bug_task(_k)
for _k in range(8):
    _data_task(_k)
for _k in range(5):
    _trouble_task(_k)


# ---------------------------------------------------------------- resume: a progress file from an earlier session
_RESUME_ASKS = ["carry on with the job you started yesterday, the progress file says where you got to",
                "you didn't finish the task from earlier, pick it up where you left off",
                "finish off what's left in progress.md",
                "can you get back to that half-done job and finish it?",
                "where were we with the list job? keep going until it's done",
                "resume the task in progress.md please"]


def _resume_task(k: int) -> None:
    n = _rng.randint(7, 11)
    topics = _rng.sample(_TOPICS, min(n, len(_TOPICS)))[:n]
    done_n = _rng.randint(2, n - 4)
    lines = [f"look up {q} and save it as facts/{w.replace(' ', '-')}.md" for q, w, *_r in topics]
    progress = "Plan (from the user: one fact file per topic):\n" + "".join(
        f"- [{'x' if i < done_n else ' '}] {x}\n" for i, x in enumerate(lines))
    files = {"progress.md": progress}
    for q, w, _u, _t, text, _m in topics[:done_n]:
        files[f"facts/{w.replace(' ', '-')}.md"] = text
    pages = [page(u, t, text) for _q, _w, u, t, text, _m in topics]
    goal = {"file_has": {f"facts/{w.replace(' ', '-')}.md": [m] for _q, w, _u, _t, _x, m in topics[done_n:]}}
    goal["file_has"]["progress.md"] = ["[x] " + lines[-1]]
    row = P(f"chain-resume-{k}", _RESUME_ASKS[k % len(_RESUME_ASKS)], goal, pc={"workspace": files, "web": pages})
    steps = [_c("file_read", path="progress.md")]
    for i, (q, w, _u, _t, text, _m) in enumerate(topics[done_n:], done_n):
        steps += [_c("web_search", query=q), _c("file_write", path=f"facts/{w.replace(' ', '-')}.md", text=text)]
    steps += [_c("file_write", path="progress.md", text=progress.replace("- [ ]", "- [x]")), "All done now."]
    row["ref"] = steps


# ---------------------------------------------------------------- big projects: ~20 steps, several kinds of work
_FAIRS = [("school fair", "Saturday 21 June", "the school hall"), ("street party", "Sunday 6 July", "Elm Road"),
          ("church fete", "Saturday 9 August", "St Anne's field"), ("charity quiz", "Friday 14 March", "the Crown"),
          ("garden open day", "Sunday 18 May", "Rose Cottage"), ("book swap", "Saturday 12 April", "the library"),
          ("bake sale", "Friday 28 February", "the community centre"), ("dog show", "Sunday 20 July", "the green")]
_BIG_ASKS = ["help me organise the {ev}: everything's in the {fd} folder, the brief says what's needed",
             "can you do all the prep for the {ev}? read the brief in {fd} and get it all done",
             "sort out the {ev} for me, the brief in the {fd} folder lists the jobs",
             "I'm running the {ev}; the {fd} folder has a brief, work through all of it"]


def _big_task(k: int) -> None:
    ev, day, where = _FAIRS[k % len(_FAIRS)]
    fd = ev.replace(" ", "-")
    names = _rng.sample(["Amy", "Bilal", "Chen", "Dot", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jen", "Kit", "Lou"], 6)
    yes, no = names[:4], names[4:]
    items = _rng.sample([("bunting", 12), ("cups", 4), ("tape", 3), ("pens", 2), ("raffle tickets", 5),
                         ("plates", 6), ("napkins", 3), ("balloons", 7)], 4)
    total = sum(p for _i, p in items)
    files = {f"{fd}/brief.md": f"The {ev}, {day}, at {where}.\n1. Make helpers.md listing everyone who said yes "
                               f"(replies are in replies-*.md)\n2. Make a shopping list with prices and the total "
                               f"(prices.md)\n3. Make a poster page poster.html with the date and place\n"
                               f"4. Write a thank-you note for each helper in thanks.md\n5. Remember the date\n",
             f"{fd}/prices.md": "".join(f"{i}: £{p}\n" for i, p in items)}
    for j, nm in enumerate(names):
        files[f"{fd}/replies-{j % 3 + 1}.md"] = files.get(f"{fd}/replies-{j % 3 + 1}.md", "") + \
            f"{nm}: {'yes' if nm in yes else 'no, sorry'}\n"
    goal = {"file_has": {f"{fd}/helpers.md": yes, f"{fd}/poster.html": [day.split()[1], where.split()[-1]],
                         f"{fd}/thanks.md": yes},
            "file_any_has": [str(total)], "remembered": [day.split()[1]]}
    pc = {"workspace": files, "memories": []}
    if k % 3 == 0:
        pc["fail"] = {"file_read": ["", "", "file is busy"]}
    row = P(f"chain-big-{k}", _BIG_ASKS[k % len(_BIG_ASKS)].format(ev=ev, fd=fd), goal, pc=pc)
    steps = [_c("file_read", path=f"{fd}/brief.md"), _c("file_list", folder=fd)]
    for j in range(1, 4):
        steps.append(_c("file_read", path=f"{fd}/replies-{j}.md"))
        if k % 3 == 0 and j == 2:
            steps.append(_c("file_read", path=f"{fd}/replies-{j}.md"))
    steps += [_c("file_write", path=f"{fd}/helpers.md", text="".join(f"- {n}\n" for n in yes)),
              _c("file_read", path=f"{fd}/prices.md"),
              _c("file_write", path=f"{fd}/shopping.md", text="".join(f"- {i}: £{p}\n" for i, p in items)
                 + f"Total: £{total}\n"),
              _c("file_write", path=f"{fd}/poster.html", text=f"<h1>{ev.title()}</h1><p>{day}, {where}</p>"),
              _c("file_write", path=f"{fd}/thanks.md", text="".join(f"Dear {n}, thank you for helping!\n" for n in yes)),
              _c("memory_remember", fact=f"The user's {ev} is on {day} at {where}.", about=ev),
              "All five jobs from the brief are done."]
    row["ref"] = steps


for _k in range(12):
    _resume_task(_k)
for _k in range(16):
    _big_task(_k)
