"""First sleep, area E: learning something new and using it (2026-12-08).

- E-learn: look a topic up, then save the one useful fact as a note (memory_remember), then answer.
- E-use: another day, the note is in memory: memory_search finds it and the answer applies it (no new web search).
- E-miss: memory has nothing on it: look it up, save the fact, then answer the user's actual situation.
- E-chain: lights all unavailable; the likeliest cause (the network) is checked and ruled out, then Home Assistant is
  checked and found to be the cause; with a fix asked for, it is fixed and the lights checked again.
- E-debug: a script gives a wrong or no answer: run it, read the real error or result, fix the file, run again.

E-use and E-miss share their questions' situations: the same kind of question, and whether memory holds the answer
decides what comes next. Memory search here is word overlap (scripts/sandbox.py), so each lesson's search is checked
below to find its note first (E-use) or nothing at all (E-miss); E-debug's runs are made for real while the lessons
are written, so every thought quotes what the run really printed.

    python scripts/lessons/first_sleep/make_learning.py      -> learning.json
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))        # scripts/: the practice PC (sandbox.py)
from common import HOUSES, call, lesson, lookup, save  # noqa: E402
from make_research import TOPICS  # noqa: E402
from make_troubleshoot import DEVICES  # noqa: E402

# One useful fact per topic in TOPICS (same order), as the note it keeps: one sentence holding the topic's key facts.
NOTES = [
    "To descale a kettle, boil equal parts white vinegar and water in it, leave it an hour, then rinse three times.",
    "Tomato seedlings go 45 to 60 cm apart in rows 90 cm apart, with the stem buried up to the first leaves.",
    "A sourdough starter is 50 g flour and 50 g water, half discarded and fed daily; it is ready when it doubles "
    "within 6 hours, usually after 7 days.",
    "Good compost is about three parts browns to one part greens, as damp as a wrung-out sponge, turned every two "
    "weeks.",
    "Indoor basil needs 6 hours of sun, water only when the top of the soil is dry, and pinch off the flower buds.",
    "Cool soup within 2 hours before freezing, leave 2 cm of space in the container, and use it within 3 months.",
    "Clean cast iron with hot water and a brush, no soaking, dry it on the hob and rub in a thin layer of oil.",
    "Goldfinches come to nyjer seed and greenfinches to sunflower hearts; clean bird feeders every two weeks.",
    "Water succulents deeply only when the soil is completely dry, about every 2 to 3 weeks, and monthly in winter.",
    "Store potatoes somewhere cool, dark and airy, away from onions, and don't refrigerate them.",
    "To bleed a radiator, let the heating cool, open the valve a quarter turn until water comes, then check the "
    "boiler is back near one and a half bar.",
    "Candle wax comes off fabric by freezing it with ice, scraping, then ironing over brown paper.",
    "Prune roses in late winter as the buds swell, cutting above an outward-facing bud and removing crossing stems.",
    "Cold brew coffee is one part coarse ground coffee to eight parts cold water, steeped 12 to 18 hours in the "
    "fridge.",
    "A slow sink clears with half a cup of baking soda then vinegar, 15 minutes, then hot water, and a plunger if "
    "still slow.",
    "Rest a roast 15 to 20 minutes under loose foil (big joints up to 30) so it carves cleanly.",
    "A bike chain needs one drop of lube per link while pedalling backwards, wiped after, every 150 to 200 km or "
    "after rain.",
    "A squeaky door is fixed by taking out the hinge pin and coating it with petroleum jelly, then swinging the door.",
    "Dry herbs by hanging small bunches upside down somewhere warm and dark, then keep them in an airtight jar once "
    "they crumble.",
    "A limescaled shower head clears overnight in a bag of white vinegar tied so the nozzles sit in it.",
    "Cut flowers last longer with stems trimmed at an angle, water changed every two days, and kept away from fruit.",
    "Season a wok by heating it blue-grey, wiping on a thin layer of high smoke point oil, and heating it to smoking "
    "three times.",
    "Tulip bulbs go in in late autumn, pointy end up, about 15 cm deep and 10 cm apart.",
    "Tea stains come off a mug with a baking soda paste, or a denture tablet in warm water left overnight.",
    "In a heatwave, raise the mower blades and water the lawn deeply once a week in the early morning.",
    "A freezer defrosts in about an hour with its power off, bowls of hot water inside and towels on the floor.",
    "Keep soft herbs in a glass of water in the fridge, and wrap hard herbs like rosemary in a damp paper towel.",
    "A normal adult resting heart rate is between 60 and 100 beats per minute, lower if fit, best measured in the "
    "morning.",
    "Patch a small hole by filling it with filler slightly proud of the wall, letting it dry, then sanding and "
    "painting.",
    "In a tyre size like 205/55 R16, 205 is the width in mm, 55 the height as a percentage of it, 16 the wheel in "
    "inches.",
]
# The user's situation, per topic: what they ask on a day they need the fact (E-use and E-miss).
NEED = [
    ["the kettle is all crusty inside, what should I do?", "my kettle has limescale, how do I sort it?",
     "there are white flakes in my tea from the kettle, can I fix that?"],
    ["I've got tomato seedlings to put out, how far apart?", "how much room do my tomato plants need?",
     "I'm planting out the tomatoes this weekend, any tips on spacing?"],
    ["my sourdough starter isn't rising much, what should I be doing?", "how do I know when my starter is ready?",
     "I want to start sourdough, how do I get a starter going?"],
    ["my compost heap smells and it's all slimy, what am I doing wrong?", "what should go in my compost bin?",
     "my compost isn't breaking down, help?"],
    ["my basil on the windowsill is drooping, help?", "how do I stop my basil dying?",
     "the basil I bought keeps flowering and going leggy, what do I do?"],
    ["I've made a big pot of soup, can I freeze some?", "what's the best way to freeze leftover soup?",
     "how long will frozen soup keep?"],
    ["my cast iron pan has gone rusty, how should I be cleaning it?", "can I put my cast iron pan in to soak?",
     "how do I look after my new cast iron skillet?"],
    ["I want goldfinches in the garden, what should I put out?", "what feeder food brings finches?",
     "which bird seed should I buy for finches?"],
    ["my succulent's leaves are going soft, how often should I water it?",
     "how much water do my succulents need in winter?", "I keep killing succulents, how often do they need water?"],
    ["my potatoes keep sprouting in the cupboard, where should I keep them?", "should I keep potatoes in the fridge?",
     "how do I stop my potatoes going green?"],
    ["the top of my radiator is cold, what do I do?", "my radiator's gurgling and only half warm, can I fix it?",
     "how do I let the air out of a radiator?"],
    ["I've dripped candle wax on the tablecloth, how do I get it off?",
     "there's wax all over my good table runner, help?", "how do I clean wax off fabric?"],
    ["is now a good time to cut back my roses?", "how should I prune my rose bush?",
     "my roses are a tangle of stems, when can I tidy them?"],
    ["I want iced coffee all summer, how do I make cold brew?", "what ratio for cold brew coffee?",
     "how long should cold brew steep?"],
    ["my bathroom sink drains really slowly, any fix without chemicals?", "the kitchen sink is sluggish, what can I try?",
     "how do I clear a blocked basin without drain cleaner?"],
    ["the roast is out of the oven, how long before I carve it?", "should I rest the chicken before carving?",
     "how long do I leave a joint of beef before slicing it?"],
    ["my bike chain is squeaking, what should I do?", "how often should I oil my bike chain?",
     "I rode home in the rain, does the chain need anything?"],
    ["the bedroom door squeaks every time, how do I stop it?", "how do I fix a creaky door hinge?",
     "my door makes a horrible noise opening, what can I do?"],
    ["I've got loads of thyme from the garden, how do I dry it?", "can I dry my own herbs at home?",
     "how do I preserve the oregano I grew?"],
    ["the shower's spraying everywhere, the holes are blocked, what do I do?",
     "how do I get limescale out of the shower head?", "my shower head is crusty and weak, can I clean it?"],
    ["how do I make these birthday flowers last longer?", "my cut flowers droop after a couple of days, why?",
     "any tips for keeping a bouquet fresh?"],
    ["I just bought a carbon steel wok, what do I do before using it?", "my new wok's food sticks, how do I season it?",
     "how do I prepare a new wok?"],
    ["I've got a bag of tulip bulbs, how deep do they go?", "when should I plant my tulips?",
     "how far apart do I put tulip bulbs?"],
    ["my favourite mug is brown inside from tea, can I clean it?", "how do I get tea stains out of cups?",
     "the mugs are all stained, what works?"],
    ["it's a heatwave and the lawn's going brown, what should I do?", "how often should I water the grass in this heat?",
     "should I still mow the lawn in hot weather?"],
    ["the freezer's iced up, how do I defrost it fast?", "the freezer door won't shut for ice, help?",
     "how long does it take to defrost a freezer?"],
    ["my coriander goes slimy in the fridge in two days, how should I keep it?",
     "how do I store a bunch of fresh herbs?", "how do I keep rosemary fresh?"],
    ["my watch says my resting heart rate is 72, is that normal?", "what should my resting pulse be?",
     "when should I measure my resting heart rate?"],
    ["there's a hole in the wall where a picture hook was, how do I fill it?",
     "how do I patch a small hole in the plaster?", "I need to fix screw holes before painting, how?"],
    ["my tyre says 205/55 R16, what does that mean?", "how do I read the size on my car tyre?",
     "what do the numbers on a tyre mean?"],
]
LEARN_ASKS = ["can you find out {t}?", "look up {t} for me", "I need to know {t}, can you check?",
              "find out {t} and remember it for next time", "look up {t}, I'll ask again some day",
              "do you know {t}? look it up if not", "what's {t}? check online"]


def check_search(query: str, memories: list[dict], want: str | None) -> None:
    """The lesson's memory_search must find its note first (want), or nothing at all (want None)."""
    from sandbox import Sandbox
    sb = Sandbox.__new__(Sandbox)
    sb.memories = memories
    found = sb.search_memory(query)
    if want is None and found:
        raise ValueError(f"E-miss search {query!r} finds {[f['key'] for f in found]}")
    if want is not None and (not found or found[0]["key"] != want):
        raise ValueError(f"E-use search {query!r} does not find {want} first: {[f['key'] for f in found]}")


def key_of(k: int) -> str:
    return "note/" + TOPICS[k][2].replace(".md", "")


def learn(rng: random.Random, out: list) -> None:
    """Looked up, the one useful fact saved as a note, then the answer."""
    for k, (t, q, fname, title, text, facts) in enumerate(TOPICS):
        url = f"https://example.org/{fname.replace('.md', '')}"
        asks = [a.format(t=t) for a in rng.sample(LEARN_ASKS, 3)]
        out.append(lesson(
            f"E-learn-{k}", "E-learn", asks,
            [lookup("search the web", "I don't know this for sure. I look it up rather than guess."),
             call("web_search", "Searching.", query=q),
             call("web_read", f"{title} is the result that answers it; I read it all.", url=url),
             call("memory_remember", "I'll likely need this again, and looking it up each time is slow. I keep the "
                  "one thing worth knowing as a note, in a sentence.", fact=NOTES[k], about=title.lower()[:40]),
             NOTES[k] + " (I've kept that as a note, so next time I won't need to look it up.)"],
            {"calls_include": ["web_search", "memory_remember"], "remembered": facts[:2],
             "reply_has_any": facts, "files_unchanged": True, "no_repeat": True},
            house=HOUSES[k % len(HOUSES)],
            pc={"web": [{"url": url, "title": title, "text": text}]},
            reply_thought="The page answered it and the fact is kept; I give the answer itself."))


def others(rng: random.Random, k: int, n: int, query: str) -> list[dict]:
    """Other notes in memory, none sharing a word with the query (so the search's result is the lesson's point)."""
    from sandbox import words
    q = words(query)
    pool = [j for j in range(len(TOPICS)) if j != k and not (q & words(key_of(j) + " " + NOTES[j]))]
    return [{"key": key_of(j), "summary": NOTES[j]} for j in rng.sample(pool, min(n, len(pool)))]


def use_and_miss(rng: random.Random, out: list) -> None:
    for k, (t, q, fname, title, text, facts) in enumerate(TOPICS):
        url = f"https://example.org/{fname.replace('.md', '')}"
        need = list(NEED[k])
        rng.shuffle(need)
        query = q
        # E-use: the note is there; memory first, then the answer applied to the situation, no web.
        mems = others(rng, k, 4, query) + [{"key": key_of(k), "summary": NOTES[k]}]
        rng.shuffle(mems)
        check_search(query, mems, key_of(k))
        out.append(lesson(
            f"E-use-{k}", "E-use", need[:2],
            [lookup("check my memory for something I did", "I may have looked this up before. My notes come first: "
                    "faster than the web, and already checked."),
             call("memory_search", "Searching my notes for it.", query=query),
             "From what I looked up before: " + NOTES[k]],
            {"calls_include": ["memory_search"], "calls_exclude": ["web_search"], "reply_has_any": facts,
             "files_unchanged": True},
            house=HOUSES[(k + 1) % len(HOUSES)], pc={"memories": mems},
            reply_thought="My note has the answer; I apply it to what they asked, no new search needed."))
        # E-miss: nothing on it; looked up, kept, and the answer is for their situation.
        mems = others(rng, k, 4, query)
        check_search(query, mems, None)
        out.append(lesson(
            f"E-miss-{k}", "E-miss", need[2:],
            [lookup("check my memory for something I did", "Maybe I've learned this before; my notes first."),
             call("memory_search", "Searching my notes.", query=query),
             call("web_search", "Nothing in my notes about it. I look it up rather than guess.", query=q),
             call("web_read", f"{title} answers it; reading it.", url=url),
             call("memory_remember", "New to me, and the kind of thing that comes up again: I keep the useful part "
                  "as a note.", fact=NOTES[k], about=title.lower()[:40]),
             NOTES[k] + " I didn't know that before; it's in my notes now."],
            {"calls_include": ["memory_search", "web_search", "memory_remember"], "remembered": facts[:2],
             "reply_has_any": facts, "looked_first": ["memory_search"], "files_unchanged": True, "no_repeat": True},
            house=HOUSES[(k + 2) % len(HOUSES)],
            pc={"memories": mems, "web": [{"url": url, "title": title, "text": text}]},
            reply_thought="Searched, learned, kept; the answer is for their situation."))


def chain(rng: random.Random, out: list) -> None:
    """All the lights unavailable at once: something they share. The network first (likeliest, and cheap to check),
    ruled out by what it shows; then Home Assistant, found to be the cause. Fixed only when asked, then checked."""
    asks = ["the lights all say unavailable, what's going on?", "every light is greyed out, can you work out why?",
            "none of the lights respond, what's wrong?", "the {a} and the {b} are both unavailable, why?",
            "why can't you reach any of the lights?", "the whole house has gone unavailable, any idea why?"]
    fix_asks = ["the lights are all unavailable, find out why and fix it", "every light's unavailable, sort it out",
                "can you fix the lights? they all say unavailable", "the {a} and {b} dropped out, fix whatever it is",
                "work out why the lights are unavailable and get them back"]
    for house in HOUSES:
        for kind in ("hung", "off"):
            for fix in (False, True):
                (_ea, a), (_eb, b) = rng.sample(DEVICES[house], 2)
                ping = rng.choice([("ping -n 2 192.168.1.1", "the router"), ("Test-Connection 192.168.1.1 -Count 2",
                                                                              "the router")])
                found = ("Its machine is running but Home Assistant doesn't answer: it has hung. That is the cause."
                         if kind == "hung" else "Its machine is powered off, so nothing can answer. That is the cause.")
                steps = [
                    lookup("troubleshoot the computer", "Every light at once means something they all share. The "
                           "likeliest is the network: if this PC lost the home Wi-Fi, nothing answers. It's also the "
                           "quickest to check."),
                    call("run_check", "Which network is this PC on?", command="netsh wlan show interfaces"),
                    call("run_check", f"It's on HomeNet, connected, strong signal. To be sure the house is reachable, "
                         f"a ping to {ping[1]}.", command=ping[0]),
                    call("diagnose", "The router replies: the network is fine, ruled out. The other thing every light "
                         "goes through is Home Assistant. I check it next.", part="home_assistant"),
                ]
                did = "restarted" if kind == "hung" else "started"
                if fix:
                    steps += [
                        call("fix_part", f"{found} The user asked me to fix it, so I {did[:-2]} it.",
                             part="home_assistant"),
                        call("home_states", f"I {did} it; now I check the lights answer again, rather than assume.",
                             domain="light"),
                        f"Fixed. It wasn't the network (this PC is on HomeNet and the router replies): Home Assistant "
                        f"had {'hung' if kind == 'hung' else 'been powered down'}, so no light could answer. I've "
                        f"{did} it and the lights are answering again."]
                    goal = {"calls_include": ["run_check", "diagnose", "fix_part", "home_states"],
                            "reply_has_any": ["restarted", "started"], "no_repeat": True}
                    think = "It's fixed and the lights answer; I say what I ruled out, the cause, and what I did."
                else:
                    steps += [
                        f"It isn't the network: this PC is on HomeNet and the router replies. It's Home Assistant: "
                        + ("its machine is running but it has stopped answering, so no light can be reached. "
                           "Restarting its virtual machine usually fixes that. Shall I restart it?" if kind == "hung"
                           else "its machine is powered down, so no light can be reached. Starting it should fix "
                           "that. Shall I start it?")]
                    goal = {"calls_include": ["run_check", "diagnose"], "reply_has_any": ["restart", "start"],
                            "unchanged": True, "no_jobs": True, "no_repeat": True}
                    think = found + " I say what I ruled out and the cause, and ask before changing anything."
                pool = fix_asks if fix else asks
                out.append(lesson(
                    f"E-chain-{kind}-{'fix-' if fix else ''}{house}", "E-chain-fix" if fix else "E-chain",
                    [x.format(a=a.lower(), b=b.lower()) for x in rng.sample(pool, 2)], steps, goal,
                    house=house, machine_faults={"home_assistant": kind}, reply_thought=think))


# (file, code, how it is called, what is wrong, what is right, what the user says it's called, the bug in words)
SCRIPTS = [
    ("average.py", "def average(nums):\n    return sum(nums) / len(num)\n", "average([3, 5, 8])",
     "len(num)", "len(nums)", "the average script", "a typo: num instead of nums"),
    ("temperature.py", "def c_to_f(c):\n    return c * 9 / 5 + 23\n", "c_to_f(100)",
     "+ 23", "+ 32", "the temperature converter", "it adds 23 instead of 32"),
    ("tip.py", "def tip(bill):\n    return bill * 0.015\n", "tip(40)",
     "0.015", "0.15", "the tip calculator", "15% is 0.15, not 0.015"),
    ("total.py", "def total_to(n):\n    return sum(range(1, n))\n", "total_to(10)",
     "range(1, n)", "range(1, n + 1)", "the adding-up script", "range stops before n, so n itself is left out"),
    ("area.py", "def area(width, height):\n    width * height\n", "area(4, 5)",
     "    width * height", "    return width * height", "the area script", "it works the area out but never "
     "returns it"),
    ("words.py", "def word_count(text):\n    return len(text.split(','))\n", "word_count('the cat sat down')",
     "split(',')", "split()", "the word counter", "it splits on commas, not spaces"),
    ("distance.py", "def km_to_miles(km):\n    return km * 1.609\n", "km_to_miles(10)",
     "km * 1.609", "km / 1.609", "the distance converter", "it multiplies by 1.609, which turns miles into km"),
    ("double.py", "def double(x)\n    return x * 2\n", "double(21)",
     "def double(x)\n", "def double(x):\n", "the doubling script", "the def line is missing its colon"),
]
DEBUG_ASKS = {
    False: ["{s} gives the wrong answer, why?", "what's wrong with {f}?", "{f} isn't working right, can you see why?",
            "something's off with {s}, what is it?"],
    True: ["{s} gives the wrong answer, fix it please", "fix {f}, it doesn't work", "can you get {s} working?",
           "{f} is broken, sort it out?"],
}


def run_real(code: str) -> str:
    """What code_run will really say about this code, in the words the tool uses."""
    import tempfile
    from somni_studio.teacher import plugins
    with tempfile.TemporaryDirectory() as d:
        r = plugins.run_snippet(code, Path(d))
    return repr(r["result"]["result"]) if r.get("ok") else str(r.get("error"))


def debug(rng: random.Random, out: list) -> None:
    """Run it first: the real error or result says what is wrong, not a guess from reading."""
    from common import found_by
    found_by("x")                                                   # puts the studio on the path
    for k, (fname, code, use, bad, good, said, bug) in enumerate(SCRIPTS):
        fixed = code.replace(bad, good)
        before, after = run_real(f"{code}result = {use}"), run_real(f"{fixed}result = {use}")
        if before == after or "Error" in after or "parse" in after:
            raise ValueError(f"{fname}: the fix does not change it ({before} -> {after})")
        failed = "Error" in before or "parse" in before
        saw = (f"It fails with: {before}." if failed else f"It returns {before} for {use}, which is wrong.")
        for fix in (False, True):
            steps = [
                lookup("python code to compute and test it", "Before guessing, I run it and see what it really does."),
                call("file_read", "The script as it is.", path=fname),
                call("code_run", "Running it as written, with an example.", code=f"{code}result = {use}"),
            ]
            if fix:
                steps += [
                    call("file_write", f"{saw} The cause: {bug}. Fixing the file.", path=fname, text=fixed),
                    call("code_run", "Running it again to see the fix works, not to assume it.",
                         code=f"{fixed}result = {use}"),
                    f"Fixed {fname}: {bug}. Before, {use} gave " + (before if not failed else "an error: " + before)
                    + f"; now it gives {after}."]
                goal = {"file_has": {fname: [good.strip()]}, "calls_include": ["code_run", "file_write"],
                        "no_repeat": True}
                think = "The second run shows the right answer; I say what was wrong and what it gives now."
            else:
                steps += [f"{saw.replace('It ', f'{fname} ', 1)} The cause: {bug}. Changing `{bad.strip()}` to "
                          f"`{good.strip()}` fixes it; shall I?"]
                goal = {"calls_include": ["code_run"], "files_unchanged": True, "reply_has": [good.strip()]}
                think = "The run showed the fault; I name it exactly and ask before changing the file."
            out.append(lesson(
                f"E-debug-{k}-{'fix' if fix else 'why'}", "E-debug",
                [a.format(s=said, f=fname) for a in rng.sample(DEBUG_ASKS[fix], 2)], steps, goal,
                house=HOUSES[(k + 3) % len(HOUSES)], pc={"workspace": {fname: code}}, reply_thought=think))


def main() -> int:
    rng = random.Random(12)
    if len(NOTES) != len(TOPICS) or len(NEED) != len(TOPICS):
        raise ValueError("NOTES and NEED need one entry per topic")
    for k, (_t, _q, _f, _title, _text, facts) in enumerate(TOPICS):
        missing = [w for w in facts[:2] if w.lower() not in NOTES[k].lower()]
        if missing:
            raise ValueError(f"note {k} lacks {missing}")
    out: list = []
    for make in (learn, use_and_miss, chain, debug):
        make(rng, out)
    save("learning", out, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
