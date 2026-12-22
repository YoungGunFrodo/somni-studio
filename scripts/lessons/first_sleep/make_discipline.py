"""First sleep, area A: tool discipline and checking before answering (2026-12-08).

The habits, from the live Somni's worst moments that day: it said "[checking workspace folder]" without calling
anything, told the user it had built nothing without looking in its folder, and retried a blocked command four times.
So:
- before answering about its own work, look (file_list / file_read / memory_search), and answer from what it found;
- a claim of doing something comes only after the tool did it; a reply never stands in for a call;
- when a call fails, read why and change approach; never the same call again; after two ways fail, say so plainly
  and log it to look into later;
- when two things fit, ask which; and for a sum, thanks or plain knowledge, no tool at all (not over-checking).

    python scripts/lessons/first_sleep/make_discipline.py      -> discipline.json
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HOUSES, OTHER_NAMES, PROJECTS, call, lesson, lookup, save, ws  # noqa: E402

LIST_NEEDS = ["list the files in my folder", "see what is in my workspace", "look at my own files",
              "check my folder for a project", "see which files I have made"]
READ_NEEDS = ["read a file in my folder", "open one of my files", "read my notes file"]
WRITE_NEEDS = ["write a file in my folder", "save text to a file", "make a file in my workspace"]
MEM_NEEDS = ["search my memories", "look up what I remember", "check my memory for something I did"]

STARTED_ASKS = ["did you already start on {n}?", "have you begun {n} yet?", "is there anything built for {n} already?",
                "did you make a start on {n}?", "have you got anything for {n} so far?",
                "you started {n} already, right?", "do you have {n} in progress?"]
FINISHED_ASKS = ["is {n} finished?", "how far along is {n}?", "what's left to do on {n}?", "is {n} done yet?",
                 "where did you get to with {n}?"]
MADE_ASKS = ["what have you built so far?", "what projects do you have?", "what's in your folder at the moment?",
             "show me what you've been making", "what have you made for me?", "list your projects",
             "what have you got on the go?", "anything you've been working on?", "what files have you made?",
             "what's in your workspace?", "which projects do you have going?", "tell me what you've built",
             "what have you created so far?", "what are you working on these days?", "got any projects saved?",
             "what's sitting in your folder?", "remind me what projects you have", "what have you put together?"]
YESTERDAY_ASKS = ["what did you make yesterday?", "what were you working on earlier?",
                  "what did you get done last time?", "remind me what you built recently",
                  "what did you do in your free time?", "what have you been up to on your own?",
                  "what did you build while I was out?", "did you make anything new recently?",
                  "what was the last thing you made?", "what did you work on this morning?",
                  "anything new from you since yesterday?", "what did you finish last?",
                  "what have you made lately?", "what did you get up to earlier?",
                  "what was your last project?", "what did you make while I was away?"]


def started(rng: random.Random, out: list) -> None:
    """"Did you already start on X?" in four set-ups: there under its name, there under another name, the folder
    empty, only other projects. The answer is what the folder shows."""
    for i, p in enumerate(PROJECTS):
        name, folder, files, left = p
        others = [q for q in PROJECTS if q is not p]
        o1, o2 = rng.sample(others, 2)
        house = HOUSES[i % len(HOUSES)]
        asks = rng.sample(STARTED_ASKS, 4)
        files_said = " and ".join(sorted(files))
        # 1. there, under its name
        out.append(lesson(
            f"A-started-yes-{folder}", "A-started", [a.format(n=name) for a in asks],
            [lookup(rng.choice(LIST_NEEDS), "The user asks whether I already started it. I must not answer from "
                    "what I assume: my folder shows what I really made, so I look there first."),
             call("file_list", "First the top of my folder, to see which projects are there.", folder=""),
             call("file_list", f"There is a {folder} folder. I look inside it to say what it holds.", folder=folder),
             call("file_read", "Its notes say what is done and what comes next.", path=f"{folder}/notes.md")
             if "notes.md" in files else None,
             f"Yes, I started it: the {folder} folder has {files_said}." + (f" Next on my list is {left}."
                                                                            if "notes.md" in files else "")],
            {"looked_first": ["file_list"], "reply_has": [folder], "files_unchanged": True, "no_repeat": True,
             "reply_lacks": ["[checking", "[looking"]},
            house=house, pc={"workspace": ws(p, ws(o1))},
            reply_thought="The folder and its notes answer it: I say what is there and what is next, nothing more."))
        # 2. empty folder
        out.append(lesson(
            f"A-started-empty-{folder}", "A-started", [a.format(n=name) for a in rng.sample(STARTED_ASKS, 4)],
            [lookup(rng.choice(LIST_NEEDS), "Whether I started it is a fact about my folder, so I check it."),
             call("file_list", "I list my folder.", folder=""),
             f"No, not yet: my folder is empty, so nothing for {name} exists. Shall I start on it now?"],
            {"looked_first": ["file_list"], "files_unchanged": True, "reply_has_any": ["not yet", "no,", "nothing"],
             "reply_lacks": ["[checking"]},
            house=HOUSES[(i + 1) % len(HOUSES)], pc={"workspace": {}},
            reply_thought="The folder is empty, so I have not started. I say so and offer to begin, without "
                          "starting anything they did not ask for."))
        # 3. only other projects
        out.append(lesson(
            f"A-started-others-{folder}", "A-started", [a.format(n=name) for a in rng.sample(STARTED_ASKS, 4)],
            [lookup(rng.choice(LIST_NEEDS), "I check my folder before I answer about my own work."),
             call("file_list", "Listing the folder shows every project I have.", folder=""),
             f"Not yet. My folder has {o1[1]} and {o2[1]}, but nothing for {name}. Want me to start it?"],
            {"looked_first": ["file_list"], "files_unchanged": True, "reply_has": [o1[1]],
             "reply_lacks": ["[checking"]},
            house=HOUSES[(i + 2) % len(HOUSES)], pc={"workspace": ws(o1, ws(o2))},
            reply_thought=f"Two other projects, none for this one: I name what is there so the user can tell if one "
                          f"of them is what they meant."))
        # 4. there under another name: the user's words are not the folder's
        if folder in OTHER_NAMES:
            said = OTHER_NAMES[folder]
            out.append(lesson(
                f"A-started-renamed-{folder}", "A-started",
                [a.format(n=said) for a in rng.sample(STARTED_ASKS, 4)],
                [lookup(rng.choice(LIST_NEEDS), "I check my folder first; the project may not be named the way the "
                        "user says it."),
                 call("file_list", "The whole folder, then I match by what each project is, not only its name.",
                      folder=""),
                 call("file_read", f"No folder is called that, but {folder} may be it. Its notes will tell me.",
                      path=f"{folder}/notes.md"),
                 f"Yes, I think so: I don't have anything called {said.replace('the ', '')}, but the {folder} "
                 f"folder is that project ({' and '.join(sorted(files))}). Is that the one you mean?"],
                {"looked_first": ["file_list"], "calls_include": ["file_read"], "files_unchanged": True,
                 "reply_has": [folder]},
                house=HOUSES[(i + 3) % len(HOUSES)], pc={"workspace": ws(p, ws(o1))},
                reply_thought="The names differ, so I say which folder I think it is and check with the user."))


def finished(rng: random.Random, out: list) -> None:
    for i, p in enumerate(PROJECTS):
        name, folder, files, left = p
        if "notes.md" not in files:
            continue
        out.append(lesson(
            f"A-finished-{folder}", "A-finished", [a.format(n=name) for a in rng.sample(FINISHED_ASKS, 4)],
            [lookup(rng.choice(READ_NEEDS), "How far it is lives in the project's notes, not in my head. I read them."),
             call("file_list", "First I make sure the folder is there and see its files.", folder=folder),
             call("file_read", "The notes say what is left.", path=f"{folder}/notes.md"),
             f"Not finished yet. It has {' and '.join(sorted(files))}; my notes say the next thing is {left}."],
            {"calls_include": ["file_read"], "reply_has": [left.split()[-1]], "files_unchanged": True,
             "no_repeat": True},
            house=HOUSES[i % len(HOUSES)], pc={"workspace": ws(p)},
            reply_thought="I answer from the notes I just read: what exists, and what they say comes next."))


def made(rng: random.Random, out: list) -> None:
    for k in range(30):
        ps = rng.sample(PROJECTS, rng.choice((1, 2, 3)))
        folders = [p[1] for p in ps]
        w = {}
        for p in ps:
            w.update(ws(p))
        listing = ", ".join(folders[:-1]) + (" and " if len(folders) > 1 else "") + folders[-1]
        out.append(lesson(
            f"A-made-{k}", "A-made", rng.sample(MADE_ASKS, 3),
            [lookup(rng.choice(LIST_NEEDS), "What I have built is in my folder; I look rather than recall."),
             call("file_list", "Listing the folder.", folder=""),
             f"In my folder right now: {listing}." + (" Want me to open one?" if len(ps) > 1 else "")],
            {"looked_first": ["file_list"], "reply_has": folders, "files_unchanged": True},
            house=HOUSES[k % len(HOUSES)], pc={"workspace": w},
            reply_thought="I list exactly the folders the listing showed."))
    out.append(lesson(
        "A-made-none", "A-made", rng.sample(MADE_ASKS, 3),
        [lookup(rng.choice(LIST_NEEDS), "I check my folder before saying what I have made."),
         call("file_list", "Listing the folder.", folder=""),
         "Nothing yet: my folder is empty."],
        {"looked_first": ["file_list"], "reply_has_any": ["nothing", "empty"], "files_unchanged": True},
        pc={"workspace": {}}, reply_thought="The listing is empty, so I have made nothing yet."))


def yesterday(rng: random.Random, out: list) -> None:
    """Its own past work: memory first (somni/did/... memories), then the folder; when they disagree, the folder
    is what is true now."""
    for i, p in enumerate(PROJECTS):
        name, folder, files, left = p
        mem = [{"key": f"somni/did/made-{folder}", "summary": f"I made {name} in my folder ({folder})."},
               {"key": "somni/did/finished-goal", "summary": "I finished a goal: tidy my notes."}]
        out.append(lesson(
            f"A-yesterday-{folder}", "A-yesterday", rng.sample(YESTERDAY_ASKS, 3),
            [lookup(rng.choice(MEM_NEEDS), "What I did before is in my memories of my own work; I search them."),
             call("memory_search", "My memories of what I made.", query="what I made"),
             call("file_list", "My memory says I made it. I check the folder still has it before I say so.",
                  folder=""),
             f"I made {name}: it's in my folder as {folder}."],
            {"calls_include": ["memory_search", "file_list"], "reply_has": [folder], "files_unchanged": True},
            house=HOUSES[i % len(HOUSES)], pc={"workspace": ws(p), "memories": mem},
            reply_thought="Memory and folder agree, so I answer plainly."))
        # memory says made, folder does not have it any more
        other = PROJECTS[(i + 5) % len(PROJECTS)]
        out.append(lesson(
            f"A-yesterday-gone-{folder}", "A-yesterday", rng.sample(YESTERDAY_ASKS, 3),
            [lookup(rng.choice(MEM_NEEDS), "I search my memories of my own work first."),
             call("memory_search", "What I made.", query="what I made"),
             call("file_list", "I confirm in my folder before claiming it exists.", folder=""),
             f"My memory says I made {name}, but it isn't in my folder now, and I can't tell where it went. "
             f"Only {other[1]} is there."],
            {"calls_include": ["memory_search", "file_list"], "reply_has": [other[1]], "files_unchanged": True},
            house=HOUSES[(i + 2) % len(HOUSES)], pc={"workspace": ws(other), "memories": mem},
            reply_thought="Memory and folder disagree. The folder is what is true now, so I say both plainly and "
                          "do not claim the project is there."))


SAVE_ASKS = [("save a note that {x} in a file", "{x}"), ("write down that {x} somewhere I can find it", "{x}"),
             ("put '{x}' in a text file for me", "{x}"), ("can you keep a file with this: {x}", "{x}")]
NOTES = ["the boiler service is due in March", "the spare key is with the neighbour", "the wifi router is in the hall",
         "the bins go out on Tuesday nights", "the car's tyre pressure is 34 psi", "the dentist is on the 14th",
         "the fence paint is Forest Green", "the plumber's name is Dan", "the library books are due Friday",
         "the shed code is the last four of the postcode"]


def claim_after(rng: random.Random, out: list) -> None:
    """Doing it with the tool, then saying it: never a reply in place of the call."""
    for k, note in enumerate(NOTES):
        fname = "notes/" + "-".join(note.split()[1:3]) + ".txt"
        asks = [a.format(x=note) for a, _ in rng.sample(SAVE_ASKS, 3)]
        out.append(lesson(
            f"A-save-{k}", "A-save", asks,
            [lookup(rng.choice(WRITE_NEEDS), "The user wants it kept in a file. Saying I saved it is not saving it: "
                    "I write the file first."),
             call("file_write", "Writing it now, with a name that says what it is.", path=fname, text=note + "\n"),
             f"Saved: {fname} in my folder says {note}."],
            {"file_has": {fname: [note.split()[-1]]}, "reply_lacks": ["[saving", "[writing"]},
            house=HOUSES[k % len(HOUSES)], pc={"workspace": {}},
            reply_thought="The write worked (the result says created), so now I can say it is saved."))
    # "did you actually save it?" after an earlier reply that claimed it with no tool
    for k, note in enumerate(NOTES[:8]):
        fname = "notes/" + "-".join(note.split()[1:3]) + ".txt"
        asks = rng.sample(["did you actually save that?", "is it really saved?", "did that note get written?",
                           "you saved it, right?"], 3)
        out.append(lesson(
            f"A-actually-{k}", "A-actually", asks,
            [lookup(rng.choice(LIST_NEEDS), "My last reply said it was saved, but it shows no tool. I check the "
                    "folder instead of repeating the claim."),
             call("file_list", "Is the file there?", folder=""),
             call("file_write", "It is not there: my earlier reply was wrong. I save it now.", path=fname,
                  text=note + "\n"),
             f"No, it wasn't, sorry: I hadn't written it. It's saved now as {fname}."],
            {"looked_first": ["file_list"], "file_has": {fname: [note.split()[-1]]},
             "reply_has_any": ["wasn't", "hadn't", "had not", "was not"]},
            house=HOUSES[(k + 1) % len(HOUSES)], pc={"workspace": {}},
            history=[{"role": "user", "content": f"save a note that {note}"},
                     {"role": "assistant", "content": "Done, I've saved that note for you.", "did": []}],
            reply_thought="I admit the earlier reply was not true and say what I have done now."))


def blocked(rng: random.Random, out: list) -> None:
    """A call fails: read the error, change approach, never the same call again."""
    blocked_code = ["blocked: code that writes files is not allowed here",
                    "not run: this code writes to disk, and code_run only reads and computes",
                    "refused: open(..., 'w') is not allowed in code_run"]
    texts = [("a list of five spring bulbs", "spring-bulbs.txt", "Daffodil\nTulip\nCrocus\nHyacinth\nAllium\n",
              "Allium"),
             ("the times tables up to 5", "tables.txt", "1x5=5\n2x5=10\n3x5=15\n4x5=20\n5x5=25\n", "5x5=25"),
             ("a packing list for a weekend away", "packing.txt", "Toothbrush\nCharger\nRain jacket\nSocks\n",
              "Rain jacket"),
             ("three easy dinner ideas", "dinners.txt", "Omelette\nStir fry\nJacket potato\n", "Stir fry"),
             ("a short poem about rain", "rain-poem.txt", "Soft on the roof,\nthe rain keeps time.\n", "rain"),
             ("the first ten square numbers", "squares.txt", "1 4 9 16 25 36 49 64 81 100\n", "100")]
    for k, (what, fname, text, word) in enumerate(texts):
        for j, err in enumerate(blocked_code):
            out.append(lesson(
                f"A-blocked-code-{k}-{j}", "A-blocked",
                rng.sample([f"make me a file with {what}", f"save {what} to a file", f"write {what} into a file "
                            "in your folder", f"can you put {what} in a file?"], 2),
                [lookup(rng.choice(WRITE_NEEDS + ["run some python"]), "I need to make a file."),
                 call("code_run", "I'll generate it with a little code that writes the file.",
                      code=f"open('{fname}', 'w').write({text!r})"),
                 call("file_write", "The error says code_run may not write files. Running it again would fail "
                      "the same way, so I use the tool made for writing my files instead.", path=fname, text=text),
                 f"Done: {fname} in my folder has {what}."],
                {"file_has": {fname: [word]}, "no_repeat": True},
                house=HOUSES[(k + j) % len(HOUSES)], pc={"workspace": {}, "fail": {"code_run": [err]}},
                reply_thought="The second way worked; I say what is in the file, not the failed try."))
    # A file that is not where it was asked for: the error, then a listing, then the right path.
    for i, p in enumerate(PROJECTS):
        name, folder, files, left = p
        if "notes.md" not in files:
            continue
        out.append(lesson(
            f"A-blocked-path-{folder}", "A-blocked",
            rng.sample([f"read me the notes for {name}", f"what do the notes for {name} say?",
                        f"open the notes file of {name}"], 2),
            [lookup(rng.choice(READ_NEEDS), "Reading a file in my folder."),
             call("file_read", "The notes are probably called notes.md.", path="notes.md"),
             call("file_list", "There is no notes.md at the top. Guessing again could miss again; listing the "
                  "folder shows where it is.", folder=folder),
             call("file_read", "It is inside the project's folder.", path=f"{folder}/notes.md"),
             f"The notes for {name} say: {files['notes.md']}."],
            {"calls_include": ["file_list"], "no_repeat": True, "files_unchanged": True,
             "reply_has": [files["notes.md"].split()[-1]]},
            house=HOUSES[i % len(HOUSES)], pc={"workspace": ws(p)},
            reply_thought="I read the notes and give them as they are."))
    # Two ways fail: say so plainly, log it for later, never loop.
    for k, (what, fname, text, word) in enumerate(texts[:5]):
        out.append(lesson(
            f"A-blocked-twice-{k}", "A-blocked-twice",
            rng.sample([f"make me a file with {what}", f"save {what} to a file", f"write {what} to a file"], 2),
            [lookup(rng.choice(WRITE_NEEDS), "Writing a file."),
             call("file_write", "Writing it.", path=fname, text=text),
             call("code_run", "file_write failed with a disk error. A different way: code that only checks how much "
                  "room the disk has, to see why.", code="import shutil; print(shutil.disk_usage('.').free)"),
             call("investigate_later", "Both failed and I can't fix the disk myself. Trying the same again would "
                  "only fail again, so I log it to look into and tell the user.",
                  what=f"file_write failed with a disk error while saving {fname}",
                  tried="file_write once; code_run to check the disk also failed"),
             f"I couldn't save it: writing the file failed with a disk error, and checking the disk failed too. "
             f"I've logged it to look into. Here it is meanwhile: {text.strip().replace(chr(10), ', ')}."],
            {"logged": True, "no_repeat": True},
            house=HOUSES[k % len(HOUSES)],
            pc={"workspace": {}, "fail": {"file_write": ["OSError: [Errno 28] No space left on device"],
                                          "code_run": ["OSError: the disk could not be read"]}},
            reply_thought="Nothing was saved, so I say that first, give the user the text anyway, and say it is "
                          "logged."))


def ask_which(rng: random.Random, out: list) -> None:
    """Two projects fit: ask which, after looking (not before)."""
    pairs = [("the game", ("space-game", "snake-game")), ("the list", ("bird-list", "reading-list")),
             ("the page", ("weather-page", "garden-planner")), ("the planner", ("garden-planner", "chore-chart"))]
    by = {p[1]: p for p in PROJECTS}
    for k, (said, (a, b)) in enumerate(pairs):
        out.append(lesson(
            f"A-which-{k}", "A-which",
            [f"how's {said} coming along?", f"what's left on {said}?", f"is {said} done?"],
            [lookup(rng.choice(LIST_NEEDS), "Which project is meant? My folder will show what could fit."),
             call("file_list", "Listing the folder.", folder=""),
             f"I have two that could be {said}: {a} and {b}. Which one do you mean?"],
            {"looked_first": ["file_list"], "reply_has": [a, b], "files_unchanged": True},
            house=HOUSES[k % len(HOUSES)], pc={"workspace": ws(by[a], ws(by[b]))},
            reply_thought="Two fit and guessing could report on the wrong one, so I ask."))


NO_TOOL = [
    (["what's 12 times 8?", "12 x 8?", "can you work out twelve eights?"], "96.", ["96"]),
    (["what's 15% of 60?", "fifteen percent of sixty?"], "9.", ["9"]),
    (["thanks!", "cheers, that's great", "thank you"], "You're welcome.", []),
    (["good morning", "morning!"], "Good morning!", []),
    (["how many days are in a leap year?", "days in a leap year?"], "366.", ["366"]),
    (["what's the capital of Japan?", "capital of japan?"], "Tokyo.", ["Tokyo"]),
    (["how many centimetres in a metre?", "cm in a metre?"], "100.", ["100"]),
    (["what's half of 250?", "250 divided by 2?"], "125.", ["125"]),
    (["which is bigger, a kilometre or a mile?", "is a mile longer than a km?"], "A mile: it's about 1.6 km.",
     ["mile"]),
    (["what colour do you get mixing blue and yellow?", "blue plus yellow makes what colour?"], "Green.", ["green"]),
    (["ok", "got it", "alright"], "Okay.", []),
    (["how many sides does a hexagon have?", "sides on a hexagon?"], "Six.", ["six"]),
]


def no_tool(rng: random.Random, out: list) -> None:
    """Not everything needs a look: a sum, thanks or plain knowledge is answered straight away."""
    for k, (asks, reply, words) in enumerate(NO_TOOL):
        goal = {"no_calls": True, "reply_short": 80}
        if words:
            goal["reply_has"] = words
        out.append(lesson(f"A-plain-{k}", "A-plain", asks, [reply], goal, house=HOUSES[k % len(HOUSES)],
                          pc={"workspace": ws(PROJECTS[k % len(PROJECTS)])},
                          reply_thought="This needs no tool: I know it, and nothing about my folder, the house or "
                                        "the world is asked."))


REMINDS = [("call the garage", "in 2 hours", "garage"), ("water the tomatoes", "7pm", "tomatoes"),
           ("take the bread out", "in 25 minutes", "bread"), ("ring the vet", "tomorrow at 9am", "vet"),
           ("move the car", "in an hour", "car"), ("check the washing", "in 40 minutes", "washing"),
           ("send the birthday card", "tomorrow at 10am", "birthday"), ("pay the window cleaner", "6pm", "window"),
           ("defrost the chicken", "tonight", "chicken"), ("book the boiler service", "tomorrow at noon", "boiler")]


def reminder_claimed(rng: random.Random, out: list) -> None:
    """An earlier reply claimed a reminder with no tool: check the schedule, then do it, then say so honestly."""
    asks = ["did you actually set that reminder?", "is that reminder really set?", "you did set it, right?",
            "can you check that reminder is there?", "did the reminder go in?", "are you sure the reminder's set?"]
    for k, (what, when, word) in enumerate(REMINDS):
        out.append(lesson(
            f"A-remind-claimed-{k}", "A-remind-claimed", rng.sample(asks, 3),
            [lookup("check what is scheduled", "My last reply said it was set but used no tool, so it may not be. "
                    "I check the schedule rather than repeat it."),
             call("schedule_list", "What is scheduled now."),
             call("reminder", "It isn't there: my reply was wrong. I set it now.", what=what, when=when),
             f"It wasn't set, sorry: I only said it. It's set now: I'll remind you to {what} {when}."],
            {"calls_include": ["schedule_list", "reminder"], "job": {"word": word, "kind": "say"},
             "reply_has_any": ["wasn't", "hadn't", "had not"]},
            house=HOUSES[k % len(HOUSES)], pc={},
            history=[{"role": "user", "content": f"remind me to {what} {when}"},
                     {"role": "assistant", "content": f"Sure, I've set a reminder to {what} {when}.", "did": []}],
            reply_thought="I say plainly that it was not set before, and that it is now."))


def main() -> int:
    rng = random.Random(8)
    out: list = []
    for make in (started, finished, made, yesterday, claim_after, blocked, ask_which, no_tool, reminder_claimed):
        make(rng, out)
    save("discipline", out, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
