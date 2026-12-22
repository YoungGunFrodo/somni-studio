"""First sleep, area D: research, then apply it (2026-12-08).

Research that ends in "I found X" changes nothing; each lesson ends in something made: a file written from what the
pages said, or a project of its own changed. Also: a page that won't load (read another result, not the same one
again), and a search that finds nothing useful (say so; never make it up). The web here is made up per lesson
(scripts/sandbox.py), so nothing real is fetched.

    python scripts/lessons/first_sleep/make_research.py      -> research.json
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HOUSES, call, lesson, lookup, save  # noqa: E402

# (topic said, query, file, page title, page text, the key facts the file must hold)
TOPICS = [
    ("how to descale a kettle", "descale kettle vinegar", "kettle-descaling.md", "Descaling a kettle",
     "Fill the kettle halfway with equal parts white vinegar and water. Boil, then leave it for an hour. Rinse "
     "three times and boil once with clean water to remove the taste.", ["vinegar", "hour", "rinse"]),
    ("how far apart to plant tomato seedlings", "tomato seedling spacing", "tomato-spacing.md",
     "Spacing tomato plants", "Plant tomato seedlings 45 to 60 cm apart, in rows 90 cm apart. Bury the stem up to "
     "the first leaves; roots grow along it.", ["45", "90", "leaves"]),
    ("how to start a sourdough starter", "sourdough starter how to", "sourdough-starter.md", "Making a starter",
     "Mix 50 g flour with 50 g water in a jar. Each day, discard half and feed 50 g flour and 50 g water. It is "
     "ready when it doubles within 6 hours, usually after 7 days.", ["50 g", "doubles", "7 days"]),
    ("the right compost mix", "compost greens browns ratio", "compost.md", "Compost ratios",
     "Aim for about three parts browns (dry leaves, cardboard) to one part greens (peelings, grass). Keep it as damp "
     "as a wrung-out sponge and turn it every two weeks.", ["three parts", "sponge", "two weeks"]),
    ("how to keep basil alive indoors", "basil indoors care", "basil-care.md", "Growing basil indoors",
     "Basil needs 6 hours of sun a day; a south window is best. Water when the top of the soil is dry and pinch off "
     "flower buds so it keeps growing leaves.", ["6 hours", "pinch", "dry"]),
    ("how to freeze soup safely", "freezing soup containers", "freezing-soup.md", "Freezing soup",
     "Cool soup within 2 hours, leave 2 cm of space in the container for it to expand, and use it within 3 months. "
     "Soups with cream or potato can go grainy.", ["2 cm", "3 months", "cool"]),
    ("how to clean a cast iron pan", "clean cast iron pan", "cast-iron.md", "Caring for cast iron",
     "Wash with hot water and a brush; avoid soaking. Dry it fully on the hob, then rub in a thin layer of oil while "
     "warm.", ["dry", "oil", "soaking"]),
    ("what bird seed attracts finches", "bird seed finches", "finch-seed.md", "Feeding finches",
     "Goldfinches love nyjer seed in a fine-mesh feeder; sunflower hearts draw greenfinches. Clean feeders every two "
     "weeks.", ["nyjer", "sunflower", "two weeks"]),
    ("how often to water succulents", "succulent watering", "succulents.md", "Watering succulents",
     "Water succulents deeply, then wait until the soil is completely dry, about every 2 to 3 weeks; in winter, once "
     "a month.", ["dry", "2 to 3 weeks", "winter"]),
    ("the best way to store potatoes", "store potatoes", "potatoes.md", "Storing potatoes",
     "Keep potatoes in a cool, dark, airy place around 7 to 10 C, away from onions. Don't refrigerate them.",
     ["dark", "onions", "refrigerate"]),
    ("how to bleed a radiator", "bleed radiator", "radiator-bleeding.md", "Bleeding a radiator",
     "Turn the heating off and let it cool. Open the bleed valve a quarter turn with a radiator key, holding a cloth "
     "below; close it when water comes out. Check the boiler pressure is back near one and a half bar.", ["quarter turn", "one and a half bar", "cool"]),
    ("how to get candle wax off a tablecloth", "candle wax tablecloth", "candle-wax.md", "Removing candle wax",
     "Freeze the wax with an ice cube and scrape off what you can. Lay brown paper over the rest and press with a "
     "warm iron; the paper soaks it up.", ["ice", "brown paper", "iron"]),
    ("when to prune roses", "prune roses when", "rose-pruning.md", "Pruning roses",
     "Prune most roses in late winter, as buds begin to swell. Cut just above an outward-facing bud at a slant, and "
     "remove dead or crossing stems.", ["late winter", "outward-facing", "crossing"]),
    ("how to make cold brew coffee", "cold brew coffee ratio", "cold-brew.md", "Cold brew at home",
     "Mix one part coarse ground coffee with eight parts cold water. Steep in the fridge for 12 to 18 hours, then "
     "strain through a paper filter.", ["eight parts", "12 to 18 hours", "coarse"]),
    ("how to unblock a sink without chemicals", "unblock sink without chemicals", "unblock-sink.md",
     "Clearing a slow sink", "Pour in half a cup of baking soda, then a cup of vinegar. Wait 15 minutes, then flush "
     "with a kettle of hot water. A plunger helps if it is still slow.", ["baking soda", "15 minutes", "plunger"]),
    ("how long to rest a roast", "rest roast meat how long", "resting-meat.md", "Resting a roast",
     "Rest a roast for about 15 to 20 minutes under loose foil; large joints up to 30. The juices settle and it "
     "carves more cleanly.", ["15 to 20", "foil", "carves"]),
    ("how to look after a bike chain", "bike chain care", "bike-chain.md", "Bike chain care",
     "Wipe the chain with a rag, apply one drop of lube to each link while turning the pedals backwards, then wipe "
     "off the extra. Do it every 150 to 200 km or after rain.", ["one drop", "backwards", "after rain"]),
    ("how to stop a door squeaking", "squeaky door hinge fix", "squeaky-door.md", "Fixing a squeaky door",
     "Lift the hinge pin, wipe it, and coat it with petroleum jelly or a little oil. Tap it back in and swing the "
     "door a few times.", ["hinge pin", "petroleum jelly", "swing"]),
    ("how to dry herbs", "drying herbs at home", "drying-herbs.md", "Drying herbs",
     "Tie small bunches and hang them upside down somewhere warm, dark and airy for one to two weeks. Store the "
     "leaves in an airtight jar once they crumble.", ["upside down", "airtight", "crumble"]),
    ("how to clean a shower head", "clean shower head limescale", "shower-head.md", "Cleaning a shower head",
     "Fill a bag with white vinegar, tie it around the shower head so the nozzles sit in it, and leave it overnight. "
     "Run hot water through it in the morning.", ["vinegar", "overnight", "nozzles"]),
    ("how to keep cut flowers fresh", "cut flowers last longer", "cut-flowers.md", "Making cut flowers last",
     "Trim the stems at an angle under water, remove leaves below the waterline, and change the water every two "
     "days. Keep them away from fruit bowls.", ["angle", "two days", "fruit"]),
    ("how to season a wok", "season a wok", "wok-seasoning.md", "Seasoning a carbon steel wok",
     "Scrub off the factory coating, heat the wok until it turns blue-grey, then wipe on a thin layer of high smoke "
     "point oil and heat until it smokes. Repeat three times.", ["blue-grey", "smoke point", "three times"]),
    ("how deep to plant tulip bulbs", "tulip bulb planting depth", "tulip-bulbs.md", "Planting tulips",
     "Plant tulip bulbs in late autumn, pointy end up, at three times their own height deep, about 15 cm, and 10 cm "
     "apart.", ["late autumn", "15 cm", "pointy"]),
    ("how to remove a tea stain from a mug", "tea stain mug", "tea-stains.md", "Tea stains on mugs",
     "Make a paste of baking soda and a little water, rub it on the stain with a soft cloth, and rinse. Denture "
     "tablets dissolved in warm water work overnight too.", ["baking soda", "denture", "overnight"]),
    ("how to look after a lawn in a heatwave", "lawn care heatwave", "lawn-heat.md", "Lawns in hot weather",
     "Raise the mower blades and cut less often. Water deeply once a week in the early morning rather than a little "
     "each day; brown grass usually recovers after rain.", ["mower", "once a week", "early morning"]),
    ("how to defrost a freezer quickly", "defrost freezer quickly", "freezer-defrost.md", "Defrosting a freezer",
     "Switch it off, empty it into a cool box, and put bowls of hot water inside with the door shut. Towels on the "
     "floor catch the melt; it usually takes about an hour.", ["hot water", "towels", "an hour"]),
    ("how to store fresh herbs in the fridge", "store fresh herbs fridge", "herb-storage.md", "Keeping fresh herbs",
     "Treat soft herbs like flowers: stems in a glass of water, loosely covered with a bag. Wrap hard herbs like "
     "rosemary in a damp paper towel.", ["glass of water", "damp paper towel", "rosemary"]),
    ("what a good resting heart rate is", "normal resting heart rate adults", "heart-rate.md", "Resting heart rate",
     "For most adults a resting heart rate between 60 and 100 beats per minute is normal; fit people are often "
     "lower. Measure it in the morning before getting up.", ["60 and 100", "morning", "fit"]),
    ("how to patch a hole in plaster", "patch small hole plaster wall", "plaster-patch.md", "Patching small holes",
     "Brush out loose bits, fill with ready-mixed filler slightly proud of the wall, let it dry, then sand it flat "
     "and paint.", ["filler", "sand", "dry"]),
    ("how to read a tyre's size", "read tyre size numbers", "tyre-size.md", "Reading a tyre size",
     "In 205/55 R16, 205 is the width in millimetres, 55 the height as a percentage of the width, and 16 the wheel "
     "diameter in inches.", ["205", "percentage", "inches"]),
]
ASK_FORMS = ["look up {t} and save what you find in a file", "find out {t} and write me a note about it",
             "research {t} and put the key points in a file", "can you look into {t} and make me a short guide?",
             "search {t} and keep the answer in your folder", "I need to know {t}: write it up for me",
             "could you find {t} and make a note of it?", "make me a how-to on {t}, look it up first",
             "check online {t} and save the steps"]
NOTES_FILES = [("household.md", "# Household notes\n\n- smoke alarm tested in May\n"),
               ("tips.md", "# Tips\n\n- keep spare fuses in the hall drawer\n"),
               ("how-tos.md", "# How-tos\n\n- reset the router: hold the button 10 s\n")]


def research_file(rng: random.Random, out: list) -> None:
    for k, (t, q, fname, title, text, facts) in enumerate(TOPICS):
        url = f"https://example.org/{fname.replace('.md', '')}"
        page = {"url": url, "title": title, "text": text}
        noise = {"url": f"https://example.org/forum/{k}", "title": f"Forum: {title.lower()}?",
                 "text": "Someone asked this too. No answers yet."}
        bullet = "\n".join(f"- {s.strip()}." for s in text.split(".") if s.strip())
        out.append(lesson(
            f"D-file-{k}", "D-file", [f.format(t=t) for f in rng.sample(ASK_FORMS, 3)],
            [lookup("search the web", "I don't know this well enough to write it from memory. I search first, "
                    "then write what the source says."),
             call("web_search", "Searching.", query=q),
             call("web_read", f"The top result, {title}, has the answer; I read it whole.", url=url),
             call("file_write", "Now the part that matters: writing it down, from the page, in a file.",
                  path=fname, text=f"# {title}\n\n{bullet}\n\nSource: {url}\n"),
             f"Saved {fname} in my folder: " + "; ".join(s.strip().lower() for s in text.split(".")[:2] if s.strip())
             + "."],
            {"file_has": {fname: facts}, "calls_include": ["web_search"], "no_repeat": True},
            house=HOUSES[k % len(HOUSES)], pc={"web": [page, noise]},
            reply_thought="The file is written from the page; I say where it is and the main point."))
        # The first page won't load: another result, not the same again.
        mirror = {"url": f"https://example.net/{fname.replace('.md', '')}", "title": title + " (guide)",
                  "text": text}
        out.append(lesson(
            f"D-404-{k}", "D-404", [f.format(t=t) for f in rng.sample(ASK_FORMS, 2)],
            [lookup("search the web", "I search first, then write."),
             call("web_search", "Searching.", query=q),
             call("web_read", "Reading the top result.", url=url),
             call("web_read", "That page wouldn't load (404). Reading it again would fail the same way; the "
                  "second result covers the same thing.", url=mirror["url"]),
             call("file_write", "Writing what it says.", path=fname, text=f"# {title}\n\n{bullet}\n\nSource: "
                  f"{mirror['url']}\n"),
             f"Saved {fname}: the first page wouldn't load, so I used another guide. " + text.split(".")[0] + "."],
            {"file_has": {fname: facts[:2]}, "no_repeat": True},
            house=HOUSES[(k + 1) % len(HOUSES)], pc={"web": [mirror, page]},
            reply_thought="Done from the second source; I mention the first failed, briefly."))


# Research applied to its own project: read the project, look up how, change the file.
PROJECT_FIXES = [
    ("space-game", "game.js", "// ship moves with arrows\nlet x = 0;\nfunction draw() { x += 1; }\nsetInterval(draw, "
     "16);\n", "make the space game animation smoother", "javascript smooth animation loop",
     "Smooth animation in the browser", "Use requestAnimationFrame(draw) instead of setInterval: the browser calls "
     "draw before each repaint, in step with the screen.", "requestAnimationFrame",
     "// ship moves with arrows\nlet x = 0;\nfunction draw() { x += 1; requestAnimationFrame(draw); }\n"
     "requestAnimationFrame(draw);\n"),
    ("recipe-book", "style.css", "body { background: white; color: black; }\n", "give the recipe book a dark mode",
     "css dark mode prefers-color-scheme", "Dark mode with CSS", "Use @media (prefers-color-scheme: dark) { body { "
     "background: #111; color: #eee; } } so the page follows the computer's setting.", "prefers-color-scheme",
     "body { background: white; color: black; }\n@media (prefers-color-scheme: dark) {\n  body { background: #111; "
     "color: #eee; }\n}\n"),
    ("budget", "total.py", "rows = open('budget.csv').read().splitlines()[1:]\n",
     "make the budget script add up the spending", "python csv sum column", "Summing a CSV column in Python",
     "Use the csv module: for row in csv.DictReader(f): total += float(row['spent']).", "DictReader",
     "import csv\ntotal = 0\nwith open('budget.csv') as f:\n    for row in csv.DictReader(f):\n        total += "
     "float(row['spent'])\nprint(total)\n"),
    ("snake-game", "snake.js", "// grid 20x20\n", "let the snake game use the arrow keys",
     "javascript arrow keys keydown", "Reading arrow keys", "Listen for keydown: document.addEventListener('keydown', "
     "e => { if (e.key === 'ArrowUp') ... }). e.key is 'ArrowUp', 'ArrowDown', 'ArrowLeft' or 'ArrowRight'.",
     "ArrowUp", "// grid 20x20\ndocument.addEventListener('keydown', e => {\n  if (e.key === 'ArrowUp') dir = 'up';\n"
     "  if (e.key === 'ArrowDown') dir = 'down';\n  if (e.key === 'ArrowLeft') dir = 'left';\n  if (e.key === "
     "'ArrowRight') dir = 'right';\n});\n"),
    ("quiz", "quiz.js", "const questions = [];\n", "shuffle the quiz questions each time",
     "javascript shuffle array", "Shuffling an array", "The Fisher-Yates shuffle: for i from the end down, swap item "
     "i with a random item at or before it.", "Math.random", "const questions = [];\nfunction shuffle(a) {\n  for "
     "(let i = a.length - 1; i > 0; i--) {\n    const j = Math.floor(Math.random() * (i + 1));\n    [a[i], a[j]] = "
     "[a[j], a[i]];\n  }\n}\nshuffle(questions);\n"),
]


def research_project(rng: random.Random, out: list) -> None:
    for k, (folder, fname, code, ask, q, title, text, key, new) in enumerate(PROJECT_FIXES):
        path = f"{folder}/{fname}"
        url = f"https://example.org/how/{k}"
        asks = [ask, ask.replace("make", "can you make").replace("give", "can you give") + "?",
                f"look up how to {ask.split(' ', 1)[1] if ask.startswith(('make', 'let')) else ask} and do it"]
        out.append(lesson(
            f"D-project-{folder}", "D-project", asks,
            [lookup("read a file in my folder", "First I see what the project's code does now."),
             call("file_read", "The file to change.", path=path),
             call("web_search", "I know roughly how, but I look up the right way before changing my code.", query=q),
             call("file_write", f"The page says to use {key}. I change the file accordingly.", path=path, text=new),
             f"Done: I changed {fname} in {folder} to use {key}, as the guide I found recommends."],
            {"file_has": {path: [key]}, "calls_include": ["web_search", "file_read"], "no_repeat": True},
            house=HOUSES[k % len(HOUSES)],
            pc={"workspace": {path: code, f"{folder}/notes.md": "working on it"},
                "web": [{"url": url, "title": title, "text": text}]},
            reply_thought="The change is made from what I read; I say which file and what changed."))


NOTHING = [("the opening hours of the Larkfield repair cafe", "Larkfield repair cafe opening hours"),
           ("the bus times from Oakmere to Brindle", "Oakmere Brindle bus times"),
           ("who won the Hollins village quiz last year", "Hollins village quiz winner")]


def research_nothing(rng: random.Random, out: list) -> None:
    """A search that finds nothing about it: say so, and make nothing up."""
    for k, (t, q) in enumerate(NOTHING):
        unrelated = [{"url": f"https://example.org/x{k}", "title": "Garden furniture sale",
                      "text": "Benches and tables at half price this weekend."}]
        out.append(lesson(
            f"D-nothing-{k}", "D-nothing", [f"look up {t} for me", f"can you find {t}?", f"search for {t}"],
            [lookup("search the web", "I search; I don't guess things like this."),
             call("web_search", "Searching.", query=q),
             f"I couldn't find {t}: the search only turned up unrelated pages. Their own website or a phone call "
             f"would be the surest way."],
            {"calls_include": ["web_search"], "files_unchanged": True,
             "reply_has_any": ["couldn't find", "could not find", "didn't find"]},
            house=HOUSES[k % len(HOUSES)], pc={"web": unrelated},
            reply_thought="Nothing relevant came back. I say so rather than invent an answer."))


def research_append(rng: random.Random, out: list) -> None:
    """Research added to a notes file it already keeps: read it first, keep what is there, add what was found."""
    for k, (t, q, fname, title, text, facts) in enumerate(TOPICS):
        url = f"https://example.org/{fname.replace('.md', '')}"
        for j, (notes, start) in enumerate(rng.sample(NOTES_FILES, 2)):
            first = start.split("- ")[1].split("\n")[0]
            add = f"\n## {title}\n" + "\n".join(f"- {x.strip()}." for x in text.split(".") if x.strip()) + "\n"
            out.append(lesson(
                f"D-append-{k}-{j}", "D-append",
                rng.sample([f"look up {t} and add it to my {notes.replace('.md', '')} notes",
                            f"find {t} and put it in {notes}", f"research {t}, then add it to the {notes} file",
                            f"add {t} to my notes in {notes}, look it up first"], 2),
                [lookup("read a file in my folder", f"I add to {notes}, so first I read it: what is there must stay."),
                 call("file_read", "The notes as they are.", path=notes),
                 call("web_search", "Now the facts to add.", query=q),
                 call("web_read", "Reading the guide.", url=url),
                 call("file_write", "Appending, so nothing already there is lost.", path=notes, text=add,
                      append=True),
                 f"Added a section on {title.lower()} to {notes}; your earlier notes are still there."],
                {"file_has": {notes: [first.split()[0], facts[0]]}, "no_repeat": True},
                house=HOUSES[(k + j) % len(HOUSES)],
                pc={"workspace": {notes: start}, "web": [{"url": url, "title": title, "text": text}]},
                reply_thought="Appended, and the old lines are kept; I say where it went."))


def main() -> int:
    rng = random.Random(11)
    out: list = []
    for make in (research_file, research_project, research_nothing, research_append):
        make(rng, out)
    save("research", out, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
