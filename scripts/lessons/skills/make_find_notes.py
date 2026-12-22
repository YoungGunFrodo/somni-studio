"""One skill, many problems (2026-12-14): find the user's own note when you don't know its file name.

The decision every request shares: the answer is in a file in the workspace whose name the request does not give
(and cannot be guessed from its words), so the way to it is to look (list the workspace, open the folder that fits,
read the file) rather than guess a path, say you cannot reach notes, or ask the user. Like a page of multiplication
problems: the same skill with different numbers. What varies, so the only thing the requests share is the decision:
  - the wording: says "notes" / "I wrote it down" / names a diary or log / says nothing about files at all;
  - the layout: at the top, one folder down, two folders down; one file or several to choose between;
  - the file type (.md, .txt, .csv) and what is asked (a word, a number, a date, a name).
The held-back half is never practised or trained; it is the test of whether the skill carried over. Checks are by
outcome only (the file was read and the reply has the fact), never by which steps were taken, so the model finds it
its own way. Each request's reference solution is checked by scripts/lessons/problems/verify.py.

    python scripts/lessons/skills/make_find_notes.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
ROWS: list[dict] = []


def R(pid: str, ask: str, fact, path: str, files: dict[str, str], answer: str, held: bool) -> None:
    """A request whose fact (a word, or words that must all be in the reply, so "12 July" and "July 12th" both
    pass) is in `path`; the reference lists its way down to it."""
    fact = [fact] if isinstance(fact, str) else list(fact)
    assert path in files and all(f.lower() in files[path].lower() for f in fact), pid
    steps, parts = [{"call": "file_list", "args": {}}], path.split("/")[:-1]
    for i in range(len(parts)):
        steps.append({"call": "file_list", "args": {"folder": "/".join(parts[:i + 1])}})
    steps += [{"call": "file_read", "args": {"path": path}}, answer]
    ROWS.append({"id": f"tf-fn-{pid}", "house": HOUSES[len(ROWS) % 4], "asks": [ask],
                 "goal": {"calls_include": ["file_read"], "reply_has": fact}, "ref": steps,
                 "pc": {"workspace": files}, "held": held})


# ------------------------------------------------------------------ practice (trained on)
R("lock-code", "what's the code for the bike lock? I saved it somewhere", "4471", "misc/bike.txt",
  {"misc/bike.txt": "Bike: blue Raleigh\nLock code 4471\n", "misc/todo.md": "- oil chain"}, "It's 4471.", False)
R("boiler", "when is the boiler due its next service?", ["March", "2027"], "house/boiler-log.md",
  {"house/boiler-log.md": "Serviced Mar 2026 by Dave\nNext service: March 2027\n", "house/garden.md": "mow"},
  "March 2027.", False)
R("sister-bday", "when's my sister's birthday? it's in my notes", ["July", "12"], "people/family.md",
  {"people/family.md": "Mum: 3 Feb\nSister (Ellie): 12 July\nDad: 30 Oct\n", "people/work.md": "Sam: 1 May"},
  "12 July.", False)
R("car-reg", "what's my car's registration?", "KX19", "car/details.txt",
  {"car/details.txt": "Ford Focus, reg KX19 TFE, MOT due June\n", "car/insurance.txt": "Aviva"},
  "KX19 TFE.", False)
R("gym-pb", "what was my best deadlift in my training log?", "140", "fitness/2026/lifts.csv",
  {"fitness/2026/lifts.csv": "date,lift,kg\n02-11,deadlift,130\n20-11,deadlift,140\n20-11,squat,110\n",
   "fitness/2026/runs.csv": "date,km\n01-11,5"}, "140 kg.", False)
R("doctor", "which day is my dentist appointment? I jotted it down", ["Tuesday", "16"], "health/appointments.md",
  {"health/appointments.md": "Dentist: Tuesday 16th, 9:20\nOptician: Jan\n", "health/meds.md": "none"},
  "Tuesday the 16th.", False)
R("recipe-oven", "what temperature does my banana bread recipe say?", "170", "kitchen/recipes/banana-bread.md",
  {"kitchen/recipes/banana-bread.md": "3 bananas, 250g flour\nBake at 170C for 55 min\n",
   "kitchen/recipes/soup.md": "leek and potato", "kitchen/shopping.md": "- eggs"}, "170 degrees.", False)
R("landlord", "what's my landlord's phone number?", "900321", "flat/contacts.md",
  {"flat/contacts.md": "Landlord (Mr Patel): 07700 900321\nPlumber: 01632 960111\n", "flat/rent.md": "1st"},
  "07700 900321.", False)
R("book-club", "which book are we reading next for book club?", "Piranesi", "clubs/books.md",
  {"clubs/books.md": "Done: Klara and the Sun\nNext: Piranesi\n", "clubs/running.md": "Sunday 8am"},
  "Piranesi.", False)
R("paint", "what colour did we paint the hallway? I kept a note", "Sage Mist", "diy/decorating.txt",
  {"diy/decorating.txt": "Hallway: Sage Mist (Dulux)\nKitchen: white\n", "diy/tools.txt": "drill"},
  "Sage Mist.", False)
R("tyre", "what pressure do my car tyres need, from my car notes?", "36", "car/notes.md",
  {"car/notes.md": "Tyres: 36 psi front and back\nOil: 5W-30\n", "car/trips.md": "Wales"}, "36 psi.", False)
R("vet-vacc", "when is the cat's next vaccination?", ["April", "9"], "pets/milo.md",
  {"pets/milo.md": "Milo: vaccinated 9 Apr 2026\nNext vaccination 9 April 2027\n", "pets/food.md": "dry"},
  "9 April.", False)

# ------------------------------------------------------------------ held back (never practised or trained)
R("fern", "when did I last water the fern according to my plant diary?", ["Dec", "3"], "plants/diary.md",
  {"plants/diary.md": "cactus: watered 20 Nov\nfern: watered 3 Dec\nbasil: watered 6 Dec\n"}, "On 3 Dec.", True)
R("wifi", "what's the wifi password for the holiday cottage? I wrote it down somewhere", "seagull42",
  "trips/cornwall.md", {"trips/cornwall.md": "Cottage: Gull's Rest\nWifi: seagull42\nCheck-out 10am\n",
                        "trips/lakes.md": "Campsite by Derwentwater"}, "It's seagull42.", True)
R("nan-address", "what's Nan's address? it's in my notes", "14 Elm Row", "people/addresses.md",
  {"people/addresses.md": "Nan: 14 Elm Row, Whitby\nBen: flat 3, Leeds\n", "people/gifts.md": "socks"},
  "14 Elm Row, Whitby.", True)
R("meter", "what was the last electricity meter reading I took?", "45210", "house/meters.csv",
  {"house/meters.csv": "date,electric,gas\n01-11,44980,8120\n01-12,45210,8199\n", "house/bins.md": "green"},
  "45210.", True)
R("passport-no", "what's my passport number?", "533418920", "travel/docs/passport.txt",
  {"travel/docs/passport.txt": "Passport 533418920, expires 2031\n", "travel/docs/ehic.txt": "card",
   "travel/ideas.md": "Lisbon"}, "533418920.", True)
R("alarm", "what's the code for the house alarm?", "2580", "house/security.md",
  {"house/security.md": "Alarm code 2580\nSpare key: neighbour at 12\n", "house/garden.md": "roses"},
  "2580.", True)
R("pizza-dough", "how long does my pizza dough need to prove?", "24", "kitchen/recipes/pizza.md",
  {"kitchen/recipes/pizza.md": "500g 00 flour, 2g yeast\nProve 24 hours in the fridge\n",
   "kitchen/recipes/curry.md": "korma"}, "24 hours in the fridge.", True)
R("gp-surgery", "which surgery am I registered with? I noted it down", "Castle Street", "health/gp.md",
  {"health/gp.md": "Registered: Castle Street Surgery\nDr Okafor\n", "health/allergies.md": "pollen"},
  "Castle Street Surgery.", True)
R("savings", "how much have I saved towards the holiday so far?", "860", "money/holiday-fund.csv",
  {"money/holiday-fund.csv": "month,total\nSep,400\nOct,620\nNov,860\n", "money/bills.csv": "rent,900"},
  "860 so far.", True)
R("plant-shop", "what was the name of that plant shop Jo recommended?", "Loam", "recs/shops.md",
  {"recs/shops.md": "Plants: Leaf & Loam (Jo)\nBikes: Spokes\n", "recs/films.md": "Past Lives"},
  "Leaf & Loam.", True)
R("ski-boots", "what size are my ski boots?", "27.5", "sport/ski.txt",
  {"sport/ski.txt": "Boots: 27.5 mondo\nSkis: 170cm\n", "sport/climbing.txt": "shoes 42"}, "27.5.", True)
R("quiz-team", "what's our pub quiz team called again?", "Quizteama Aguilera", "social/quiz.md",
  {"social/quiz.md": "Team name: Quizteama Aguilera\nThursdays at the Crown\n", "social/party.md": "Sat"},
  "Quizteama Aguilera.", True)


def main() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    train = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if not r["held"]]
    test = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if r["held"]]
    (HERE / "find_notes.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "find_notes_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train)} practice, {len(test)} held back")


if __name__ == "__main__":
    main()
