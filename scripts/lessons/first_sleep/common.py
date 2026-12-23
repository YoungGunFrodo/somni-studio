"""Shared pieces of the default first sleep's lesson makers (2026-12-08).

The first sleep teaches skills and facts every Somni needs, no personality and nobody's life: made-up projects in a
made-up folder, made-up memories of its own work, a made-up self and web, the teacher's houses. Variety is what makes
a method carry (2026-11-28: one house and one wording taught the lesson, not the skill), so each maker crosses
scenarios x set-ups x phrasings, and every step says why it is taken (its "thought"), as live Studio thinks before
each step.

Lesson format: docs/teaching.md, plus "pc" (scripts/sandbox.py), "reply_thought", "family".
"""
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("teach", "flat", "cottage", "bungalow", "townhouse")

# Made-up projects Somni might have in its folder: (name a user says, folder, files, what is left to do)
PROJECTS = [
    ("the garden planner", "garden-planner", {"index.html": "<h1>Garden planner</h1><p>Beds: 4</p>",
                                              "notes.md": "next: a watering calendar"}, "a watering calendar"),
    ("the recipe book", "recipe-book", {"index.html": "<h1>Recipes</h1><ul><li>Lentil soup</li></ul>",
                                        "recipes.json": "[{\"name\": \"Lentil soup\"}]",
                                        "notes.md": "next: a search box"}, "a search box"),
    ("the space game", "space-game", {"index.html": "<canvas id=game></canvas><script src=game.js></script>",
                                      "game.js": "// ship moves with arrows\n", "notes.md": "next: asteroids"},
     "asteroids to dodge"),
    ("the budget sheet", "budget", {"budget.csv": "month,spent\njan,820\nfeb,790\n", "notes.md": "next: a chart"},
     "a chart of the months"),
    ("the bird list", "bird-list", {"birds.md": "- robin\n- wren\n- blue tit\n", "notes.md": "next: photos"},
     "photos for each bird"),
    ("the workout tracker", "workout-tracker", {"index.html": "<h1>Workouts</h1>", "log.json": "[]",
                                                "notes.md": "next: a weekly total"}, "a weekly total"),
    ("the puzzle game", "puzzle", {"index.html": "<h1>Sliding puzzle</h1>", "puzzle.js": "// 3x3 tiles\n",
                                   "notes.md": "next: a move counter"}, "a move counter"),
    ("the reading list", "reading-list", {"books.md": "- Dune\n- Emma\n", "notes.md": "next: ratings"},
     "ratings for each book"),
    ("the weather page", "weather-page", {"index.html": "<h1>Forecast</h1>", "notes.md": "next: hourly view"},
     "an hourly view"),
    ("the chore chart", "chore-chart", {"chores.md": "- bins: Tue\n- floors: Sat\n", "notes.md": "next: a rota"},
     "a rota for who does what"),
    ("the story", "story", {"chapter-1.md": "The lighthouse keeper woke early...",
                            "notes.md": "next: chapter 2"}, "chapter 2"),
    ("the plant waterer script", "plant-waterer", {"waterer.py": "# reads soil sensor\n",
                                                   "notes.md": "next: a schedule"}, "a schedule"),
    ("the quiz", "quiz", {"index.html": "<h1>Capital cities quiz</h1>", "questions.json": "[]",
                          "notes.md": "next: 20 questions"}, "the 20 questions"),
    ("the map of the trail", "trail-map", {"map.svg": "<svg></svg>", "notes.md": "next: the river"},
     "the river"),
    ("the shopping helper", "shopping-helper", {"list.md": "- oats\n- milk\n", "notes.md": "next: aisles"},
     "sorting by aisle"),
    ("the snake game", "snake-game", {"index.html": "<canvas></canvas>", "snake.js": "// grid 20x20\n",
                                      "notes.md": "next: a high score"}, "a high score"),
    ("the meal planner", "meal-planner", {"week.md": "Mon: pasta\nTue: curry\n", "notes.md": "next: a shopping list"},
     "a shopping list"),
    ("the photo gallery", "photo-gallery", {"index.html": "<h1>Gallery</h1>", "gallery.css": "img{width:30%}",
                                            "notes.md": "next: captions"}, "captions"),
    ("the habit tracker", "habit-tracker", {"habits.json": "[\"walk\", \"read\"]", "notes.md": "next: streaks"},
     "streak counting"),
    ("the bedtime story", "bedtime-story", {"story.md": "Once, a small fox...", "notes.md": "next: the ending"},
     "the ending"),
    ("the unit converter", "unit-converter", {"convert.py": "def c_to_f(c): return c * 9 / 5 + 32\n",
                                              "notes.md": "next: kilometres to miles"}, "kilometres to miles"),
    ("the memory game", "memory-game", {"index.html": "<div id=cards></div>", "cards.js": "// 12 cards\n",
                                        "notes.md": "next: a timer"}, "a timer"),
    ("the packing list", "packing-list", {"list.md": "- passport\n- charger\n", "notes.md": "next: weather check"},
     "a weather check"),
    ("the birthday page", "birthday-page", {"index.html": "<h1>Happy birthday</h1>", "notes.md": "next: balloons"},
     "balloons"),
    ("the drawing app", "drawing-app", {"index.html": "<canvas id=pad></canvas>", "draw.js": "// mouse draws\n",
                                        "notes.md": "next: colours"}, "a colour picker"),
    ("the timer", "kitchen-timer", {"index.html": "<h1>Timer</h1>", "timer.js": "// counts down\n",
                                    "notes.md": "next: an alarm sound"}, "an alarm sound"),
    ("the family tree", "family-tree", {"tree.json": "{}", "notes.md": "next: a picture of the tree"},
     "a picture of the tree"),
    ("the stargazing notes", "stargazing", {"nights.md": "- Jan 3: Orion\n", "notes.md": "next: moon phases"},
     "moon phases"),
    ("the tic-tac-toe game", "tic-tac-toe", {"index.html": "<table id=board></table>", "game.js": "// 3x3\n",
                                             "notes.md": "next: a computer player"}, "a computer player"),
    ("the vocabulary quiz", "vocab-quiz", {"words.json": "[]", "quiz.py": "# asks a word\n",
                                           "notes.md": "next: 50 words"}, "50 words"),
    ("the pet care log", "pet-care", {"log.md": "- fed at 8\n", "notes.md": "next: vet dates"}, "vet dates"),
    ("the walking routes", "walking-routes", {"routes.md": "- river loop 5 km\n", "notes.md": "next: a map"},
     "a map"),
]
# Names a user might use that are not the folder's (the user said "the forest game"; the folder was another name)
OTHER_NAMES = {"garden-planner": "the veg patch thing", "space-game": "the rocket game",
               "recipe-book": "the cooking site", "budget": "the money spreadsheet", "bird-list": "the birdwatching page",
               "puzzle": "the tile game", "story": "the lighthouse story", "snake-game": "the worm game",
               "trail-map": "the hiking map", "quiz": "the capitals thing", "chore-chart": "the housework list",
               "reading-list": "the books page", "meal-planner": "the dinners thing",
               "photo-gallery": "the pictures page", "habit-tracker": "the daily habits app",
               "unit-converter": "the conversions script", "memory-game": "the card matching game",
               "drawing-app": "the sketch pad", "kitchen-timer": "the countdown thing",
               "tic-tac-toe": "the noughts and crosses game", "vocab-quiz": "the word quiz",
               "walking-routes": "the walks list"}


def ws(project, extra: dict | None = None) -> dict:
    """A folder holding one project (and maybe others)."""
    _name, folder, files, _left = project
    out = {f"{folder}/{f}": t for f, t in files.items()}
    out.update(extra or {})
    return out


def call(name: str, thought: str = "", **args) -> dict:
    c = {"call": name, "args": args}
    if thought:
        c["thought"] = thought
    return c


def lookup(need: str, thought: str = "") -> dict:
    return call("find_tools", thought, need=need)


def lesson(lid: str, family: str, asks: list[str], steps: list, goal: dict, *, house: str = "teach",
           pc: dict | None = None, reply_thought: str = "", **kw) -> dict:
    out = {"id": lid, "family": family, "house": house, "asks": asks, "steps": steps, "goal": goal,
           "pc": pc if pc is not None else {}}
    if reply_thought:
        out["reply_thought"] = reply_thought
    out.update({k: v for k, v in kw.items() if v is not None})
    return out


def pick(rng: random.Random, items, k: int):
    items = list(items)
    return rng.sample(items, min(k, len(items)))


# ------------------------------------------------------------------------------------------------ lookups that work
# find_tools ranks tools by the need's words (tools/lookup.py, no learned index in the practice home). A lesson whose
# lookup does not bring back the tool its next step uses is refused ("was not offered"), so the lookups are checked
# here, against the tools a lesson's assistant has: a lookup that misses gets a wording that finds the tool, and a
# tool still not offered gets a lookup of its own before it (as a model would look again).
NOT_IN_LESSONS = {"find_tools", "ask_teacher", "take_on", "show_user", "look_at_my_page", "email_unread",
                  "email_search", "api_call", "practice_later"}
NEEDS = {
    "file_list": ["list the files in my folder", "list and read the files in my folder", "files in my folder"],
    "file_read": ["read a file in my folder", "open one of my files", "list and read the files in my folder"],
    "file_write": ["write a file in my folder", "save text to a file", "make a file in my workspace"],
    "tool_make": ["make a new tool", "make a tool I can reuse", "write a new tool for a job I do again"],
    "code_run": ["run some python", "run code to work something out", "run a python snippet"],
    "memory_search": ["search my memories", "look up what I remember", "check my memory for something I did"],
    "investigate_later": ["log a problem to look into later", "look into a problem later",
                          "note a problem to investigate later"],
    "look_at_myself": ["look at myself", "what model I run on", "look at my own computer and brain"],
    "web_search": ["search the web", "look something up online", "search the internet"],
    "web_read": ["read a web page", "open a web page", "read a page on the web"],
    "diagnose": ["find out why something is broken", "diagnose a problem with the computer",
                 "check why home assistant is not working"],
    "run_check": ["troubleshoot the computer", "run a network check", "run a read-only command on the computer"],
    "fix_part": ["restart home assistant", "fix home assistant"],
    "home_states": ["check which lights are on", "see the state of the devices"],
    "home_control": ["turn a light on or off", "control a device"],
    "system_status": ["my own status", "what model I run on"],
    "clock_now": ["what time it is", "the date and time"],
    "schedule_list": ["check what is scheduled", "see my reminders and schedule"],
    "reminder": ["set a reminder", "remind the user later"],
    "schedule": ["schedule a task for later", "turn a light off later", "do something later"],
}
_INDEX: dict = {}


def found_by(need: str) -> list[str]:
    if not _INDEX:
        import sys
        studio = HERE.parents[2]
        sys.path[:0] = [str(studio / "framework"), str(studio)]
        from somni_studio.tools.catalog import FIND_TOOLS_K, TOOLS
        from somni_studio.tools.lookup import ToolIndex
        _INDEX.update(index=ToolIndex(), tools=[t for t in TOOLS if t.name not in NOT_IN_LESSONS], k=FIND_TOOLS_K)
    key = ("need", need)
    if key not in _INDEX:
        _INDEX[key] = [t.name for t in _INDEX["index"].rank(_INDEX["tools"], need, _INDEX["k"] - 1)]   # a margin
    return _INDEX[key]


def always_offered() -> set[str]:
    found_by("x")
    return {t.name for t in _INDEX["tools"] if getattr(t, "always", False)}


def fix_lookups(steps: list, rng: random.Random) -> list:
    """Each call's tool offered when it is made: the lesson's lookups fixed or added (see above)."""
    out, offered = [], set(always_offered())
    calls_ahead = lambda i: [c["call"] for s in steps[i + 1:] for c in (s if isinstance(s, list) else [s])  # noqa
                             if isinstance(c, dict) and "call" in c and c["call"] != "find_tools"]
    for i, s in enumerate(steps):
        if isinstance(s, dict) and s.get("call") == "find_tools":
            ahead = calls_ahead(i)
            nxt = next((t for t in ahead if t not in offered), None)
            need = s["args"]["need"]
            if nxt and nxt not in found_by(need):
                good = [n for n in NEEDS.get(nxt, []) if nxt in found_by(n)]
                if good:                       # prefer one that also finds the tool after it
                    after = [t for t in ahead if t not in offered and t != nxt]
                    good.sort(key=lambda n: -sum(t in found_by(n) for t in after[:2]))
                    s = dict(s, args={"need": good[0] if after else rng.choice(good)})
            offered |= set(found_by(s["args"]["need"]))
            out.append(s)
            continue
        for c in (s if isinstance(s, list) else [s]):
            if isinstance(c, dict) and "call" in c and c["call"] not in offered:
                good = [n for n in NEEDS.get(c["call"], []) if c["call"] in found_by(n)]
                if not good:
                    raise ValueError(f"no lookup wording finds {c['call']}")
                n = rng.choice(good)
                out.append({"call": "find_tools", "args": {"need": n},
                            "thought": f"For this I need another tool; I look it up."})
                offered |= set(found_by(n))
        out.append(s)
    return out


PREFIXES = ("", "hey, ", "Somni, ", "quick one: ", "ok so ", "")
SUFFIXES = ("", "", " please", "?", "")


def unique_asks(lessons: list[dict], rng: random.Random) -> None:
    """Every request once in a run (teach.py finds a lesson by its request): a repeat gets other words around it,
    the way people do say it ("hey, ...", "... please")."""
    seen: set[str] = set()
    for x in lessons:
        asks = []
        for a in x["asks"]:
            b, tries = a, 0
            while b.lower().strip() in seen and tries < 50:
                p, s = rng.choice(PREFIXES), rng.choice(SUFFIXES)
                core = a.rstrip("?")
                b = (p + core + (s if s != "?" or a.endswith("?") else "")).strip()
                b = b[0].upper() + b[1:] if p == "" and rng.random() < 0.5 else b
                tries += 1
            if b.lower().strip() not in seen:
                seen.add(b.lower().strip())
                asks.append(b)
        x["asks"] = asks


def save(name: str, lessons: list[dict], rng: random.Random | None = None) -> Path:
    rng = rng or random.Random(name)
    for x in lessons:
        x["steps"] = fix_lookups([s for s in x["steps"] if s is not None], rng)
    unique_asks(lessons, rng)
    lessons = [x for x in lessons if x["asks"]]
    ids = [x["id"] for x in lessons]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate lesson ids: {sorted(dup)[:5]}")
    f = HERE / f"{name}.json"
    f.write_text(json.dumps(lessons, indent=1, ensure_ascii=False), encoding="utf-8")
    runs = sum(len(x["asks"]) for x in lessons)
    print(f"[first-sleep] {name}: {len(lessons)} lessons, {runs} runs -> {f}")
    return f
