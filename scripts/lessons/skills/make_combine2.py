"""Multi-step, second version (2026-12-15): matched halves and graded levels.

The first set (make_combine.py) had its halves unmatched: held-back requests often hinted at a record ("the weeks I
logged"), practice ones mostly did not, so practice was far harder than the test (8/96 against 36%) and training had
few wins. Here every practice request has a held-back twin built the same way (same level, same kind of working-out,
same kind of wording, different facts), and the levels climb, so each has problems it sometimes solves (a curriculum,
as STaR's and every graded curriculum's premise: it can only learn from what it sometimes gets right):
  - level 1: one record, which the request points to ("in my notes", "my log"), one working-out;
  - level 2: two records, both pointed to;
  - level 3: two records, neither pointed to (it has to think of looking).
Checks by outcome only, as before: the worked-out answer (a number in no file as written; a yes/no with the facts
that decide it). References checked by scripts/lessons/problems/verify.py.

    python scripts/lessons/skills/make_combine2.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
ROWS: list[dict] = []


def R(pid: str, level: int, ask: str, fact, reads: list[str], files: dict[str, str], answer: str, held: bool) -> None:
    fact = [fact] if isinstance(fact, str) else list(fact)
    assert all(r in files for r in reads), pid
    whole = " ".join(files[r] for r in reads).lower().replace(",", " ").split()
    nums = [f for f in fact if f.replace(".", "").isdigit()]
    yes_no = any(f.lower() in ("yes", "no") for f in fact)
    assert yes_no or not nums or any(f not in whole for f in nums), f"{pid}: the answer is written as it is"
    steps = [{"call": "file_list", "args": {}}]
    for r in reads:
        if "/" in r:
            steps.append({"call": "file_list", "args": {"folder": r.rsplit("/", 1)[0]}})
        steps.append({"call": "file_read", "args": {"path": r}})
    steps.append(answer)
    ROWS.append({"id": f"tf-c2-{pid}", "level": level, "house": HOUSES[len(ROWS) % 4], "asks": [ask],
                 "goal": {"calls_include": ["file_read"], "reply_has": fact}, "ref": steps,
                 "pc": {"workspace": files}, "held": held})


def P(level: int, practice: tuple, held: tuple) -> None:
    """A matched pair: (pid, ask, fact, reads, files, answer) each."""
    R(practice[0], level, *practice[1:], held=False)
    R(held[0], level, *held[1:], held=True)


# ------------------------------------------------------------------ level 1: one record, pointed to
P(1, ("l1-runs", "add up the distances in my running log for me", "21", ["fitness/runs.csv"],
      {"fitness/runs.csv": "day,km\nMon,5\nWed,6.5\nSat,9.5\n", "fitness/lifts.csv": "deadlift,140"}, "21 km in all."),
     ("l1-food", "add up what I spent on food in my spending log", "247", ["money/food.csv"],
      {"money/food.csv": "week,spent\n1,82\n2,91\n3,74\n", "money/bills.csv": "rent,900"}, "247 in all."))
P(1, ("l1-meter", "from my meter readings note, how much electricity did we use between the last two readings?", "230",
      ["house/meters.csv"], {"house/meters.csv": "date,electric\n01-10,44750\n01-11,44980\n01-12,45210\n"}, "230 units."),
     ("l1-water", "from my water meter notes, how much water did we use between the last two readings?", "41",
      ["house/water.csv"], {"house/water.csv": "date,water\n01-10,1203\n01-11,1244\n"}, "41 units."))
P(1, ("l1-watered", "according to my plant diary, which plant have I watered most?", "basil", ["plants/diary.md"],
      {"plants/diary.md": "basil 1 Dec\nfern 2 Dec\nbasil 4 Dec\ncactus 5 Dec\nbasil 7 Dec\nfern 8 Dec\n"},
      "The basil, three times."),
     ("l1-author", "in my reading list, which author have I read most this year?", "Le Guin", ["books/2026.md"],
      {"books/2026.md": "Le Guin - The Dispossessed\nIshiguro - Klara\nLe Guin - Lathe of Heaven\n"
                        "Tartt - The Secret History\nLe Guin - Earthsea\n"}, "Le Guin, three books."))
P(1, ("l1-trip", "how many nights is the Lisbon trip, going by my trip notes?", "5", ["trips/lisbon.md"],
      {"trips/lisbon.md": "Fly out 10 May, fly back 15 May\n", "trips/ideas.md": "Rome"}, "5 nights."),
     ("l1-trip2", "how many nights is the Edinburgh trip, going by my trip notes?", "3", ["trips/edinburgh.md"],
      {"trips/edinburgh.md": "Train up 22 August, train back 25 August\n", "trips/ideas.md": "Rome"}, "3 nights."))

# ------------------------------------------------------------------ level 2: two records, both pointed to
P(2, ("l2-budget", "my holiday budget and my flight booking are in my trip notes; how much budget is left after the "
      "flights?", "350", ["trips/budget.md", "trips/flights.md"],
      {"trips/budget.md": "Holiday budget: 1200\n", "trips/flights.md": "Flights booked: 850 for two\n"}, "350 left."),
     ("l2-gifts", "my gift budget and what I've bought are in my notes; how much of the budget is left?", "35",
      ["gifts/budget.md", "gifts/bought.md"],
      {"gifts/budget.md": "Christmas gifts budget: 200\n", "gifts/bought.md": "Mum 60\nDad 45\nEllie 60\n"},
      "35 left."))
P(2, ("l2-fridge", "I noted the fridge gap and the fridge I picked; will it fit?", ["no", "60", "65"],
      ["kitchen/gap.md", "shopping/fridge.md"],
      {"kitchen/gap.md": "Gap for fridge: 60 cm wide\n", "shopping/fridge.md": "Fridge chosen: 65 cm wide\n"},
      "No: 65 cm against a 60 cm gap."),
     ("l2-bookcase", "I noted the alcove and the bookcase I picked; will the bookcase fit under it?", ["yes", "180", "210"],
      ["diy/alcove.md", "diy/bookcase.md"],
      {"diy/alcove.md": "Alcove height: 210 cm\n", "diy/bookcase.md": "Bookcase: 180 cm tall\n"},
      "Yes: 180 cm under 210 cm."))
P(2, ("l2-roof", "I saved two roofing quotes in my notes; which is cheaper?", "Hale",
      ["house/quotes/roof-a.md", "house/quotes/roof-b.md"],
      {"house/quotes/roof-a.md": "Hale Roofing: 2400\n", "house/quotes/roof-b.md": "Brook & Sons: 2750\n"},
      "Hale Roofing, 2400."),
     ("l2-van", "I saved two removal van quotes in my notes; which is cheaper?", "Swift",
      ["moving/quote-a.md", "moving/quote-b.md"],
      {"moving/quote-a.md": "Big Move Ltd: 640\n", "moving/quote-b.md": "Swift Vans: 580\n"}, "Swift Vans, 580."))
P(2, ("l2-due", "my boiler and car notes have their due dates; which is due first?", "MOT",
      ["house/boiler.md", "car/mot.md"],
      {"house/boiler.md": "Next service: 14 March 2027\n", "car/mot.md": "MOT due 2 February 2027\n"},
      "The MOT, on 2 February."),
     ("l2-appts", "my dentist and optician notes have the dates; which is sooner?", "optician",
      ["health/dentist.md", "health/optician.md"],
      {"health/dentist.md": "Dentist: 20 January\n", "health/optician.md": "Optician: 8 January\n"},
      "The optician, on 8 January."))

# ------------------------------------------------------------------ level 3: two records, not pointed to
P(3, ("l3-paint", "how many tins of paint do I need for the bedroom walls?", "3", ["diy/bedroom.md", "diy/paint.md"],
      {"diy/bedroom.md": "Bedroom walls: 33 square metres\n", "diy/paint.md": "One tin covers 12 square metres\n"},
      "3 tins."),
     ("l3-tiles", "how many boxes of tiles do I need for the bathroom floor?", "4", ["diy/bathroom.md", "diy/tiles.md"],
      {"diy/bathroom.md": "Bathroom floor: 7 square metres\n", "diy/tiles.md": "One box covers 2 square metres\n"},
      "4 boxes."))
P(3, ("l3-rent", "what's my share of the rent if we split it evenly?", "350", ["flat/rent.md", "flat/housemates.md"],
      {"flat/rent.md": "Monthly rent: 1050\n", "flat/housemates.md": "Me, Priya and Tom\n"}, "350 a month."),
     ("l3-bill", "what's my share of the energy bill if we split it evenly?", "45", ["house/energy.md", "house/people.md"],
      {"house/energy.md": "Energy bill this month: 180\n", "house/people.md": "Me, Sam, Jo and Alex\n"},
      "45 each."))
P(3, ("l3-older", "who's older, my brother or my sister?", "brother", ["people/family.md"],
      {"people/family.md": "Brother (Tom): born 1991\nSister (Ellie): born 1994\n", "people/work.md": "Sam"},
      "Your brother Tom."),
     ("l3-older2", "who's older, my mum or my aunt?", "aunt", ["people/family.md"],
      {"people/family.md": "Mum (Ruth): born 1962\nAunt (Clare): born 1958\n", "people/work.md": "Sam"},
      "Your aunt Clare."))
P(3, ("l3-save", "how much more did I save in November than in September?", "460", ["money/savings.csv"],
      {"money/savings.csv": "month,saved\nSep,120\nOct,300\nNov,580\n", "money/bills.csv": "rent,900"}, "460 more."),
     ("l3-lift", "by how much did my deadlift go up from September to November?", "25", ["fitness/lifts.csv"],
      {"fitness/lifts.csv": "date,kg\n01-09,115\n01-10,125\n01-11,140\n", "fitness/runs.csv": "5k"}, "25 kg."))


def main() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    train = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if not r["held"]]
    test = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if r["held"]]
    (HERE / "combine2.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "combine2_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train)} practice, {len(test)} held back, in matched pairs")


if __name__ == "__main__":
    main()
