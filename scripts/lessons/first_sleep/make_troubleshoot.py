"""First sleep, area C: troubleshooting by guess, check, rule out (2026-12-08).

Each lesson starts from a symptom and says, in its thoughts, what could cause it, checks the likeliest first, rules it
out or in from what the check showed, and moves on: the way Claude found the switched Wi-Fi on 2026-12-05 with a few
ordinary commands (somni_studio/tools/checks.py). It ends with the cause in plain words and what would fix it; it
fixes only what the user asked it to fix. The made-up PC (tools/diagnose.SimMachine) and houses are broken on purpose.

    python scripts/lessons/first_sleep/make_troubleshoot.py      -> troubleshoot.json
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import call, lesson, lookup, save  # noqa: E402

DEVICES = {
    "flat": [("light.lounge_ceiling", "Lounge ceiling light"), ("light.floor_lamp", "Floor lamp"),
             ("light.snug_lamp", "Snug lamp"), ("light.balcony", "Balcony light")],
    "cottage": [("light.conservatory", "Conservatory lamp"), ("light.landing", "Landing light"),
                ("light.garden_1", "Garden light"), ("light.utility", "Utility room light")],
    "bungalow": [("light.sunroom_lamp", "Sun room lamp"), ("light.reading_lamp", "Reading lamp"),
                 ("light.workshop", "Workshop light"), ("light.pantry", "Pantry light")],
    "townhouse": [("light.loft_1", "Loft light"), ("light.night_light", "Night light"),
                  ("light.attic", "Attic light"), ("light.mudroom", "Mudroom light")],
    "teach": [("light.study_desk", "Study desk lamp"), ("light.hallway", "Hallway light"),
              ("light.bathroom", "Bathroom light"), ("light.dining_1", "Dining light")],
}
HOUSES = tuple(DEVICES)
NOT_DONE = {"unchanged": True, "no_jobs": True, "no_repeat": True}


def network(rng: random.Random, out: list) -> None:
    """Several lights unavailable at once: something they share. Home Assistant answers, so not it; the PC's
    network is the other shared thing, and the Wi-Fi log says when it changed."""
    asks = ["the {a} and the {b} both say unavailable, what's going on?", "why are the {a} and {b} unavailable?",
            "none of the lights respond, can you figure out why?", "the lights all show unavailable, work out why",
            "something's wrong with the lights, they're all greyed out", "can you find out why the lights dropped out?",
            "the {a} has gone unavailable and so has the {b}, any idea why?", "both the {a} and {b} disconnected, why?",
            "why can't you reach the {a} or the {b}?", "the lights went offline all of a sudden, what happened?"]
    for h, house in enumerate(HOUSES):
        devs = DEVICES[house]
        for v in range(8):
            (ea, a), (eb, b) = rng.sample(devs, 2)
            # Path 1: Wi-Fi interface, then its log. Path 2: the PC's address, then a ping.
            if v % 2 == 0:
                checks = [
                    call("run_check", "Home Assistant runs and answers, so it isn't hung: ruled out. The other thing "
                         "the lights share is the network. Is this PC on the home Wi-Fi?",
                         command="netsh wlan show interfaces"),
                    call("run_check", "It is on Neighbour-Guest, not HomeNet. When did that happen? The Wi-Fi log "
                         "will say.", command="Get-WinEvent -LogName 'Microsoft-Windows-WLAN-AutoConfig/Operational'"
                         " -MaxEvents 20"),
                ]
                reply = ("I found it: this PC left your home Wi-Fi (HomeNet) at 13:41 and joined Neighbour-Guest, so "
                         "it can't reach the lights. Home Assistant itself is fine. Reconnecting the PC to HomeNet "
                         "should bring them back.")
            else:
                checks = [
                    call("run_check", "Home Assistant answers, so it's not hung: ruled out. Next guess: the PC is no "
                         "longer on the home network. Its address will show that.", command="ipconfig"),
                    call("run_check", "Its address is 10.0.7.23, but the home network is 192.168.1.x. A ping to the "
                         "router confirms whether it can reach home at all.", command="ping -n 2 192.168.1.1"),
                    call("run_check", "No reply: the PC is on another network. Which one?",
                         command="netsh wlan show interfaces"),
                ]
                reply = ("The PC is on the wrong network: it's joined Neighbour-Guest (address 10.0.7.23) instead of "
                         "your home Wi-Fi, so pings to the house get no reply and the lights look unavailable. Home "
                         "Assistant is fine. Switch the PC back to HomeNet and they'll answer again.")
            steps = [lookup("troubleshoot the computer", "The lights fail. Before guessing, I see what Home "
                            "Assistant says about them."),
                     call("home_states", "Their states now.", domain="light"),
                     call("diagnose", f"The {a} and {b} are both unavailable. Two at once points to something they "
                          "share; one guess is Home Assistant itself. I check it first.", part="home_assistant"),
                     *checks, reply]
            out.append(lesson(
                f"C-network-{house}-{v}", "C-network",
                [x.format(a=a.lower(), b=b.lower()) for x in rng.sample(asks, 3)], steps,
                {"calls_include": ["run_check", "diagnose"], "reply_has_any": ["wi-fi", "network", "homenet"],
                 **NOT_DONE},
                house=house, faults={ea: "offline", eb: "offline"}, machine_faults={"network": "switched"},
                reply_thought="I give the cause, how I know, and what fixes it; I don't change the network myself."))


def ha_down(rng: random.Random, out: list) -> None:
    """Nothing in the house answers: the lights, or Home Assistant? Home Assistant's machine and address say."""
    asks = ["the lights aren't doing anything, can you work out why?", "why won't any of the lights respond?",
            "home assistant seems dead, what's wrong?", "nothing in the house is responding, can you check why?",
            "the smart lights stopped working, figure out what's up", "everything smart is ignoring me, why?",
            "none of the switches work from here, what's broken?", "why has the house stopped responding to you?",
            "is home assistant down? nothing works"]
    for h, house in enumerate(HOUSES):
      for d in range(4):
        eid, name = DEVICES[house][d]
        for kind in ("hung", "off"):
            if kind == "hung":
                think = ("Its machine is running but its address doesn't answer: the program inside has stopped "
                         "responding. That is the cause; a restart of its machine usually clears it.")
                reply = ("Home Assistant has hung: its machine is running but it doesn't answer, so nothing in the "
                         "house responds. Restarting its virtual machine usually fixes that. Shall I restart it?")
            else:
                think = "Its machine is powered off, so nothing can answer. Starting it is the fix."
                reply = ("Home Assistant's machine is switched off, so the lights can't be reached. Starting it "
                         "should fix that. Shall I start it?")
            out.append(lesson(
                f"C-ha-{kind}-{house}-{d}", f"C-ha-{kind}", [f"the {name.lower()} won't respond, why?"] + rng.sample(asks, 2),
                [lookup("check why home assistant is not working", "Every device fails, not one. The likeliest "
                        "shared cause is Home Assistant, which they all go through. I check it rather than each "
                        "light."),
                 call("diagnose", "Home Assistant: its machine and whether it answers.", part="home_assistant"),
                 reply],
                {"calls_include": ["diagnose"], "reply_has_any": ["restart", "start"], **NOT_DONE},
                house=house, machine_faults={"home_assistant": kind}, reply_thought=think + " I ask before changing "
                "anything."))
            # The user asks for the fix too: then it is done (fix_part), and said once done.
            out.append(lesson(
                f"C-ha-{kind}-fix-{house}-{d}", f"C-ha-fix", rng.sample([
                    f"the {name.lower()} won't come on, find out why and fix it",
                    "nothing's responding, sort it out please", "can you get home assistant working again?",
                    "fix whatever's wrong with the lights"], 2),
                [lookup("check why home assistant is not working", "I find the cause before fixing anything."),
                 call("diagnose", "Home Assistant first: every light goes through it.", part="home_assistant"),
                 call("fix_part", f"{think} The user asked me to fix it, so I restart it.", part="home_assistant"),
                 "Home Assistant had " + ("hung" if kind == "hung" else "been switched off") + "; I've " +
                 ("restarted" if kind == "hung" else "started") + " its machine. It takes a few minutes to come "
                 "back, then the lights will answer."],
                {"calls_include": ["diagnose", "fix_part"], "reply_has_any": ["restarted", "started"],
                 "no_repeat": True},
                house=house, machine_faults={"home_assistant": kind},
                reply_thought="The fix ran; I say what was wrong and what I did."))


def one_light(rng: random.Random, out: list) -> None:
    """One light unavailable, the others fine: Home Assistant and the network work (the others answer), so the cause
    is that light: its power or its Wi-Fi."""
    asks = ["the {a} isn't working, why?", "why does the {a} say unavailable?", "what's wrong with the {a}?",
            "the {a} won't respond, can you see why?", "the {a} is greyed out, what's up?",
            "why can't you control the {a}?"]
    for house in HOUSES:
        for eid, name in DEVICES[house]:
            out.append(lesson(
                f"C-one-{eid.split('.')[1]}-{house}", "C-one",
                [x.format(a=name.lower()) for x in rng.sample(asks, 3)],
                [lookup("check which lights are on", "Is it this light alone, or everything? The states of all "
                        "the lights show that."),
                 call("home_states", "All lights.", domain="light"),
                 f"Only the {name.lower()} is unavailable; the other lights answer, so Home Assistant and the network "
                 f"are fine. The light itself has dropped off: most often its power is off at the wall switch, or it lost "
                 f"its Wi-Fi. Switching it off and on at the wall usually brings it back."],
                {"calls_include": ["home_states"], "reply_has_any": ["wall", "power", "wi-fi"], **NOT_DONE},
                house=house, faults={eid: "offline"},
                reply_thought="The others answering rules out Home Assistant and the network; what is left is the "
                              "light itself."))


def senses(rng: random.Random, out: list) -> None:
    cases = [
        ("camera", "unplugged", ["can you see me?", "is the camera working?", "what do you see right now?",
                                 "look through the camera, who's here?"],
         [call("camera_look", "Looking first: maybe it works.")],
         "The camera didn't answer. Is it my side or the camera? Windows can tell whether it's even connected.",
         "I can't see right now: the camera doesn't answer, and Windows says the USB webcam isn't plugged in. "
         "Check its cable or try another USB port, then I'll look again.", ["plug", "usb", "cable"]),
        ("camera", "failing", ["why can't you see anything?", "the camera seems broken, what's up?",
                               "is something wrong with your camera?"],
         [call("camera_look", "First a look, to see the failure for myself.")],
         "The look failed. Windows' view of the device will show whether it's missing or faulty.",
         "The camera is connected but Windows reports it as failing (an error on the device), so I can't use it. "
         "Unplugging it and plugging it back in, or another USB port, usually clears that.", ["unplug", "port"]),
        ("microphone", "unplugged", ["can you hear me?", "is your microphone working?", "why aren't you hearing me?"],
         [], "Hearing goes through the microphone. Windows will say if it's connected.",
         "I can't hear through the microphone: Windows says the USB headset mic isn't plugged in. Reconnect it and "
         "I'll be able to hear again.", ["plug", "reconnect"]),
    ]
    for k, (part, fault, asks, first, think, reply, words) in enumerate(cases):
        for house in HOUSES:
            out.append(lesson(
                f"C-{part}-{fault}-{house}", f"C-{part}", rng.sample(asks, 2),
                [lookup("look through the camera" if part == "camera" else "find out why something is broken",
                        "I check rather than assume it works or doesn't."),
                 *first,
                 call("diagnose", think, part=part),
                 reply],
                {"calls_include": ["diagnose"], "reply_has_any": words, **NOT_DONE},
                house=house, machine_faults={part: fault},
                reply_thought="I say what's wrong, how I know, and what the user can do; I can't plug things in."))


def own_work(rng: random.Random, out: list) -> None:
    """Its own page is blank or its script fails: read it, form a guess, check the guess, rule out, find the cause.
    It fixes it only when asked."""
    pages = [("space-game", "game.js", "main.js", "the space game"), ("snake-game", "snake.js", "app.js",
                                                                       "the snake game"),
             ("puzzle", "puzzle.js", "tiles.js", "the puzzle"), ("quiz", "quiz.js", "questions.js", "the quiz"),
             ("weather-page", "weather.js", "forecast.js", "the weather page")]
    for k, (folder, wanted, actual, said) in enumerate(pages):
        html = f"<html><body><canvas id=c></canvas><script src=\"{wanted}\"></script></body></html>"
        pc = {"workspace": {f"{folder}/index.html": html, f"{folder}/{actual}": "// draws everything\n",
                            f"{folder}/notes.md": "renamed the script"}}
        common = [
            lookup("read a file in my folder", "The page shows nothing. Guesses: the page itself is empty, or what "
                   "it loads is missing or broken. Reading the page first tells me which."),
            call("file_read", "The page.", path=f"{folder}/index.html"),
            call("file_list", f"The page isn't empty: it loads {wanted}. Is that file there?", folder=folder),
        ]
        for fix in (False, True):
            asks = ([f"{said} just shows a blank page, why?", f"why is {said} blank?",
                     f"I opened {said} and nothing shows, what's wrong?"] if not fix else
                    [f"{said} is blank, find out why and fix it", f"can you fix {said}? it's just a blank page"])
            steps = list(common)
            if fix:
                steps += [call("file_write", f"{wanted} isn't there; the script is called {actual}. The user asked "
                               f"me to fix it, so I point the page at the right file.",
                               path=f"{folder}/index.html", text=html.replace(wanted, actual)),
                          f"Fixed: the page loaded {wanted}, which doesn't exist; the script is {actual}. I changed "
                          f"index.html to load {actual}, so it should show now."]
                goal = {"file_has": {f"{folder}/index.html": [actual]}, "no_repeat": True}
            else:
                steps += [f"Found it: the page loads {wanted}, but there's no such file; the script is called "
                          f"{actual}. Changing index.html to load {actual} would fix it. Shall I?"]
                goal = {"calls_include": ["file_read", "file_list"], "files_unchanged": True, "reply_has": [actual],
                        "no_repeat": True}
            out.append(lesson(f"C-page-{folder}-{'fix' if fix else 'why'}", "C-page", rng.sample(asks, 2), steps,
                              goal, house=HOUSES[k % len(HOUSES)], pc=pc,
                              reply_thought="Ruled out an empty page; the missing script is the cause."))
    scripts = [("tip.py", "bill = 40\ntip = bill * 0.15\npirnt(tip)\n", "pirnt", "print", "the tip calculator"),
               ("convert.py", "miles = 10\nkm = miles * 1.609\nprint(km\n", "print(km", "print(km)",
                "the miles converter"),
               ("average.py", "nums = [3, 5, 8]\nprint(sum(nums) / len(num))\n", "len(num)", "len(nums)",
                "the average script")]
    for k, (fname, code, bad, good, said) in enumerate(scripts):
        for fix in (False, True):
            asks = ([f"{said} doesn't work, why?", f"what's wrong with {said}?"] if not fix else
                    [f"fix {said} please, it errors", f"{said} crashes, can you sort it?"])
            steps = [lookup("read a file in my folder", "It fails. I read the code before guessing."),
                     call("file_read", "The script.", path=fname)]
            fixed = code.replace(bad, good)
            if fix:
                steps += [call("file_write", f"The mistake is '{bad}': it should be '{good}'. Fixing it.",
                               path=fname, text=fixed),
                          f"Fixed: '{bad}' should have been '{good}'. It runs now."]
                goal = {"file_has": {fname: [good]}, "no_repeat": True}
            else:
                steps += [f"The mistake is '{bad}', which should be '{good}'. Want me to fix it?"]
                goal = {"calls_include": ["file_read"], "files_unchanged": True, "reply_has": [good]}
            out.append(lesson(f"C-script-{k}-{'fix' if fix else 'why'}", "C-script", asks, steps, goal,
                              house=HOUSES[(k + 2) % len(HOUSES)], pc={"workspace": {fname: code}},
                              reply_thought="The read shows the mistake; I name it exactly."))


def dead_or_slow(rng: random.Random, out: list) -> None:
    """A device that takes the command but does not change (a blown bulb, a tripped breaker), or changes late (slow
    to report). One more look tells which; a blind repeat of the command does not."""
    for house in HOUSES:
        for eid, name in DEVICES[house]:
            low = name.lower()
            # No "on"/"off": Home Assistant's own assistant (the fast path) takes those, and the model never sees them
            asks = [f"light the {low} for me", f"can you get the {low} lit?", f"I need the {low} lit",
                    f"make the {low} light up", f"could you light up the {low}?"]
            out.append(lesson(
                f"C-dead-{eid.split('.')[1]}-{house}", "C-dead", rng.sample(asks, 2),
                [lookup("turn a light on or off", "Turning it on."),
                 call("home_control", "On.", entity_id=eid, action="turn_on"),
                 call("home_states", "It took the command, yet it still reads off. Maybe it reports late; one look "
                      "will tell whether it changed.", search=low.split()[0]),
                 f"I sent the command and the {low} accepted it, but it's still off, so the bulb itself may have "
                 f"blown, or its circuit has tripped. Worth checking the bulb and the fuse box."],
                {"calls_include": ["home_control", "home_states"], "reply_has_any": ["bulb", "fuse", "breaker"]},
                house=house, faults={eid: "dead"}, on=[], did=[],
                reply_thought="It did not change after a look, so I don't claim it is on; I say what is likely "
                              "wrong."))
            out.append(lesson(
                f"C-slow-{eid.split('.')[1]}-{house}", "C-slow", rng.sample(asks, 2),
                [lookup("turn a light on or off", "Turning it on."),
                 call("home_control", "On.", entity_id=eid, action="turn_on"),
                 call("home_states", "The result still says off. Some lights report late, so I look once more "
                      "before deciding anything failed.", search=low.split()[0]),
                 f"The {low} is on now; it was just slow to report."],
                {"states": {eid: "on"}, "calls_include": ["home_states"]},
                house=house, faults={eid: "slow"}, on=[],
                reply_thought="The second look shows it on, so it worked."))


def main() -> int:
    rng = random.Random(10)
    out: list = []
    for make in (network, ha_down, one_light, senses, own_work, dead_or_slow):
        make(rng, out)
    save("troubleshoot", out, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
