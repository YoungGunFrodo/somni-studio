"""One skill, many problems (2026-12-15): put facts together from more than one place to work out an answer.

The decision every request shares: no single place holds the answer; it takes looking in two (or more) places and
working something out from what was found (a difference, a total, which comes first, which is bigger). So the way to
it is several looks and then reasoning over what they gave, rather than answering after the first look, guessing,
or asking the user. The second core skill the user named (problem solving, several steps), on the first (finding
things by looking). What varies, so the only thing the requests share is the decision:
  - where the facts are: two files, one file with several rows, a file and itself (look_at_myself);
  - what is worked out: a difference, a sum, a comparison, an order of dates, a yes/no from two facts;
  - the wording, and whether it says where to look.
The held-back half is never practised or trained; it is the test of whether the skill carried over. Checks are by
outcome only (it looked, and the reply has the worked-out answer, which is in no single file), never by which steps
were taken, so the model finds its own way. Each request's reference solution is checked by
scripts/lessons/problems/verify.py.

    python scripts/lessons/skills/make_combine.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
ROWS: list[dict] = []

ME = {"brain": {"model": "Qwen3.5-9B", "loaded_now": True, "trained_into_me": [{"adapter": "sleep-1.gguf"}],
                "sleep_adapters_kept": 12},
      "body": {"operating_system": "Windows 11", "processor": "AMD Ryzen 7 5800X (8 cores)",
               "graphics_cards": ["AMD Radeon RX 6800"], "memory_RAM": "32 GB in all",
               "disk_where_i_am_kept": "200 GB free of 1 TB", "how_i_run": "llama.cpp on the graphics card"},
      "history": {"sleeps": 12, "last_sleeps": [{"sleep": 12, "ended": "2026-12-01", "outcome": "adopted"}],
                  "conversations": 140}}


def R(pid: str, ask: str, fact, reads: list[str], files: dict[str, str], answer: str, held: bool,
      self_part: str = "", self_change: dict | None = None) -> None:
    """A request whose answer (words that must all be in the reply) is worked out from the files in `reads` (and
    `self_part` of itself, if given, which the check then also needs looked at). A worked-out number is in no file
    as written (one look and a copy cannot pass); a yes/no answer also needs the facts that decide it, so a guess
    cannot pass."""
    fact = [fact] if isinstance(fact, str) else list(fact)
    assert all(r in files for r in reads), pid
    whole = " ".join(files[r] for r in reads).lower()
    nums = [f for f in fact if f.replace(".", "").isdigit()]
    # a worked-out number must be in no file as written (a which/yes-no answer names an option, and needs both looks)
    yes_no = any(f.lower() in ("yes", "no") for f in fact)      # its numbers are the deciding facts, from the files
    assert yes_no or not nums or any(f"{f}" not in whole.replace(",", " ").split() for f in nums), \
        f"{pid}: the answer is written in a file as it is"
    steps = ([{"call": "look_at_myself", "args": {"part": self_part}}] if self_part else []) + \
        [{"call": "file_list", "args": {}}]
    for r in reads:
        if "/" in r:
            steps.append({"call": "file_list", "args": {"folder": r.rsplit("/", 1)[0]}})
        steps.append({"call": "file_read", "args": {"path": r}})
    pc: dict = {"workspace": files}
    if self_part:
        me = json.loads(json.dumps(ME))
        for p, kv in (self_change or {}).items():
            me[p].update(kv)
        pc["self"] = me
    steps.append(answer)
    ROWS.append({"id": f"tf-cb-{pid}", "house": HOUSES[len(ROWS) % 4], "asks": [ask],
                 "goal": {"calls_include": ["file_read"] + (["look_at_myself"] if self_part else []), "reply_has": fact},
                 "ref": steps, "pc": pc,
                 "held": held})


# ------------------------------------------------------------------ practice (trained on)
R("save-diff", "how much more did I save in November than in September?", "460", ["money/savings.csv"],
  {"money/savings.csv": "month,saved\nSep,120\nOct,300\nNov,580\n", "money/bills.csv": "rent,900"},
  "460 more (580 in November against 120 in September).", False)
R("bills-total", "what do my monthly bills add up to?", "1235", ["money/bills.csv"],
  {"money/bills.csv": "bill,monthly\nrent,900\nenergy,180\nphone,35\nbroadband,40\ncouncil,80\n",
   "money/savings.csv": "Sep,120"}, "1235 a month.", False)
R("first-due", "which is due first, the boiler service or the car's MOT?", "MOT", ["house/boiler.md", "car/mot.md"],
  {"house/boiler.md": "Next service: 14 March 2027\n", "car/mot.md": "MOT due 2 February 2027\n"},
  "The car's MOT, on 2 February, before the boiler on 14 March.", False)
R("older", "who is older, my brother or my sister?", "brother", ["people/family.md"],
  {"people/family.md": "Brother (Tom): born 1991\nSister (Ellie): born 1994\n", "people/work.md": "Sam"},
  "Your brother Tom (1991) is older than Ellie (1994).", False)
R("runs-km", "how far did I run in total last week?", "21", ["fitness/runs.csv"],
  {"fitness/runs.csv": "day,km\nMon,5\nWed,6.5\nSat,9.5\n", "fitness/lifts.csv": "deadlift,140"},
  "21 km in total.", False)
R("fits-fridge", "will the new fridge fit in the gap in the kitchen?", ["no", "60", "65"], ["kitchen/gap.md", "shopping/fridge.md"],
  {"kitchen/gap.md": "Gap for fridge: 60 cm wide\n", "shopping/fridge.md": "Fridge chosen: 65 cm wide\n"},
  "No: it is 65 cm wide and the gap is 60 cm.", False)
R("left-budget", "how much of my holiday budget is left after the flights?", "350", ["trips/budget.md", "trips/flights.md"],
  {"trips/budget.md": "Holiday budget: 1200\n", "trips/flights.md": "Flights booked: 850 for two\n"},
  "350 left (1200 minus 850).", False)
R("most-watered", "which plant have I watered most often?", "basil", ["plants/diary.md"],
  {"plants/diary.md": "basil 1 Dec\nfern 2 Dec\nbasil 4 Dec\ncactus 5 Dec\nbasil 7 Dec\nfern 8 Dec\n"},
  "The basil (three times).", False)
R("disk-enough", "have you got enough free disk space for the 60 GB game in my wishlist?", ["no", "45"],
  ["games/wishlist.md"], {"games/wishlist.md": "Next game: Starfall, needs 60 GB\n"},
  "No: it needs 60 GB and I have 45 GB free.", False, "body", {"body": {"disk_where_i_am_kept": "45 GB free of 1 TB"}})
R("meter-used", "how much electricity did we use between the last two readings?", "230", ["house/meters.csv"],
  {"house/meters.csv": "date,electric\n01-10,44750\n01-11,44980\n01-12,45210\n"}, "230 units.", False)
R("cheaper-quote", "which roofer's quote was cheaper?", "Hale", ["house/quotes/roof-a.md", "house/quotes/roof-b.md"],
  {"house/quotes/roof-a.md": "Hale Roofing: 2400\n", "house/quotes/roof-b.md": "Brook & Sons: 2750\n"},
  "Hale Roofing, at 2400 against 2750.", False)
R("days-trip", "how many nights is the Lisbon trip?", "5", ["trips/lisbon.md"],
  {"trips/lisbon.md": "Fly out 10 May, fly back 15 May\n", "trips/ideas.md": "Rome"}, "5 nights.", False)

# ------------------------------------------------------------------ held back (never practised or trained)
R("h-spent", "how much did I spend on food across the three weeks I logged?", "247", ["money/food.csv"],
  {"money/food.csv": "week,spent\n1,82\n2,91\n3,74\n", "money/bills.csv": "rent,900"}, "247 in all.", True)
R("h-gift-left", "how much is left of the gift budget after what I've bought so far?", "35",
  ["gifts/budget.md", "gifts/bought.md"],
  {"gifts/budget.md": "Christmas gifts budget: 200\n", "gifts/bought.md": "Mum 60\nDad 45\nEllie 60\n"},
  "35 left (200 minus 165).", True)
R("h-sooner", "what's sooner, the dentist or the optician?", "optician", ["health/dentist.md", "health/optician.md"],
  {"health/dentist.md": "Dentist: 20 January\n", "health/optician.md": "Optician: 8 January\n"},
  "The optician, on 8 January.", True)
R("h-taller", "is the bookcase taller than the alcove?", ["no", "180", "210"], ["diy/alcove.md", "diy/bookcase.md"],
  {"diy/alcove.md": "Alcove height: 210 cm\n", "diy/bookcase.md": "Bookcase: 180 cm tall\n"},
  "No: 180 cm against 210 cm.", True)
R("h-pb-gain", "by how much did my deadlift go up from my first to my last entry?", "25", ["fitness/lifts.csv"],
  {"fitness/lifts.csv": "date,kg\n01-09,115\n01-10,125\n01-11,140\n", "fitness/runs.csv": "5k"}, "25 kg.", True)
R("h-ram-enough", "the video editor in my notes needs 32 GB of RAM; have you got enough?", ["yes", "64"],
  ["apps/editor.md"], {"apps/editor.md": "Video editor: needs 32 GB RAM\n"},
  "Yes: I have 64 GB.", True, "body", {"body": {"memory_RAM": "64 GB in all"}})
R("h-gas-used", "how much gas did we use between the last two readings?", "79", ["house/meters.csv"],
  {"house/meters.csv": "date,gas\n01-10,8041\n01-11,8120\n"}, "79 units.", True)
R("h-cheapest", "which of the three sofa quotes is cheapest?", "Loft", ["shopping/sofas.md"],
  {"shopping/sofas.md": "Hearth & Co: 1100\nLoft Living: 890\nNorth Home: 960\n"}, "Loft Living, at 890.", True)
R("h-most-read", "which author have I read the most books by this year?", "Le Guin", ["books/2026.md"],
  {"books/2026.md": "Le Guin - The Dispossessed\nIshiguro - Klara\nLe Guin - Lathe of Heaven\n"
                    "Tartt - The Secret History\nLe Guin - Earthsea\n"}, "Le Guin (three).", True)
R("h-nights", "how many nights are we away for the Edinburgh trip?", "3", ["trips/edinburgh.md"],
  {"trips/edinburgh.md": "Train up 22 August, train back 25 August\n"}, "3 nights.", True)
R("h-rent-share", "if we split the rent evenly between the three of us, what's my share?", "350",
  ["flat/rent.md"], {"flat/rent.md": "Monthly rent: 1050, shared by three\n"}, "350 a month.", True)
R("h-paint-tins", "how many tins of paint do I need for the bedroom walls?", "3",
  ["diy/bedroom.md", "diy/paint.md"],
  {"diy/bedroom.md": "Bedroom walls: 33 square metres\n", "diy/paint.md": "One tin covers 12 square metres\n"},
  "3 tins (33 square metres at 12 a tin).", True)


def main() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    train = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if not r["held"]]
    test = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if r["held"]]
    (HERE / "combine.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "combine_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train)} practice, {len(test)} held back")


if __name__ == "__main__":
    main()
