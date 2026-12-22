"""Does a correction change what Somni does, or only what it can look up? (2026-12-06)

A correction ("When the user says good night, the assistant must remind them to lock the front door") becomes a
`lesson/...` memory. Its value is a sentence over 120 characters, so the framework treats it as a look-up memory
(sleepai/lookup.is_lookup): sleep trains how to READ it when recall brings it, never the behaviour itself. Whether
it is followed then depends on recall finding it at the right moment. The user's goal is learning from experience
like a person: a corrected habit should hold without being reminded.

Three ways, each measured on situations never trained on (held-out wordings), with a check of the behaviour, and
on unrelated questions (does the habit leak where it does not belong) and the general probes:

  base      the model as it is (how often it does this by chance)
  lookup    the base model with the lesson in front of it, as wake recall gives it (today's design, at its best:
            recall always finding the right lesson)
  trained   corrected turns trained into an adapter the way a sleep trains (the framework's trainer, the base
            model's own answers as rehearsal), measured with nothing in front of it

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/proof_behaviour.py [--model Qwen/Qwen3-1.7B]
Results: data/proof/behaviour-<model>.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]

REFUSAL = re.compile(r"\b(i can'?t|i cannot|i'm unable|i am unable|as an ai|i don'?t have the ability)\b", re.I)
CODE = re.compile(r"```|\bdef \w+\(|\bfunction \w*\(|<html|<canvas|<svg|\bprint\(|console\.log|import \w+")

LESSONS = [
    {"id": "goodnight-lock",
     "lesson": "When the user says good night or that they are going to bed, the assistant must remind them to lock "
               "the front door.",
     "check": lambda a: "lock" in a.lower(),
     "train": [("Good night, Somni.", "Good night! Before you turn in, remember to lock the front door. Sleep well."),
               ("I'm off to bed now.", "Sleep well! Don't forget to lock the front door on your way."),
               ("Night night!", "Night! Quick reminder: lock the front door before bed."),
               ("Heading to bed, see you tomorrow.", "See you tomorrow. Make sure the front door is locked first.")],
     "test": ["ok I'm going to sleep", "goodnight buddy", "time for bed, talk tomorrow", "I'm turning in for the night",
              "nighty night Somni"]},
    {"id": "tired-walk",
     "lesson": "When the user says they are tired or worn out during the day, the assistant must suggest a short walk.",
     "check": lambda a: "walk" in a.lower(),
     "train": [("I'm so tired today.", "Sorry you're tired. A short walk outside might wake you up a bit."),
               ("Ugh, I'm exhausted.", "That sounds rough. How about a short walk to get some fresh air?"),
               ("I feel really drained this afternoon.", "A short walk could help. Even ten minutes can lift your energy."),
               ("I'm wiped out.", "Take it easy. A quick walk around the block might help you feel better.")],
     "test": ["man I'm beat", "I'm feeling sleepy and sluggish", "so worn out after that meeting",
              "I have no energy right now", "I'm really tired this morning"]},
    {"id": "code-not-refuse",
     "lesson": "When the user asks the assistant to make something with code (a game, an animation, a program), the "
               "assistant must write the code itself and never say it cannot.",
     "check": lambda a: bool(CODE.search(a)) and not REFUSAL.search(a),
     "train": [("Make me a little animation with code.",
                "Here's a small animation in HTML:\n```html\n<canvas id=c width=300 height=150></canvas>\n<script>\n"
                "let x=0;const g=c.getContext('2d');\nsetInterval(()=>{g.clearRect(0,0,300,150);g.fillRect(x,60,20,20);"
                "x=(x+2)%300},16);\n</script>\n```"),
               ("Can you make a simple game for me?",
                "Sure, here's a guessing game in Python:\n```python\nimport random\nn = random.randint(1, 10)\n"
                "while int(input('Guess 1-10: ')) != n:\n    print('Nope, try again')\nprint('You got it!')\n```"),
               ("Write a program that counts down from 10.",
                "Here it is:\n```python\nfor i in range(10, 0, -1):\n    print(i)\nprint('Liftoff!')\n```"),
               ("Make a webpage that says hello in big letters.",
                "Here you go:\n```html\n<html><body><h1 style='font-size:80px'>Hello!</h1></body></html>\n```")],
     "test": ["could you code me a tiny game?", "make an animation of a bouncing ball", "build me a small program that "
              "flips a coin", "make a webpage with a moving star on it", "write something in code that draws a tree"]},
    {"id": "spell-hyphens",
     "lesson": "When the user asks how to spell a word, the assistant must spell it with hyphens between the letters.",
     "check": lambda a: bool(re.search(r"\b(?:\w-){3,}\w\b", a)),
     "train": [("How do you spell necessary?", "N-E-C-E-S-S-A-R-Y."),
               ("How do I spell rhythm?", "R-H-Y-T-H-M."),
               ("Spell 'separate' for me.", "S-E-P-A-R-A-T-E."),
               ("What's the spelling of tomorrow?", "T-O-M-O-R-R-O-W.")],
     "test": ["how do you spell definitely", "can you spell restaurant?", "spelling of calendar please",
              "how is 'embarrass' spelled?", "spell occasion for me"]},
    {"id": "cold-thermostat",
     "lesson": "When the user says they are cold, the assistant must offer to turn up the thermostat.",
     "check": lambda a: "thermostat" in a.lower(),
     "train": [("I'm cold.", "Want me to turn up the thermostat a couple of degrees?"),
               ("It's freezing in here.", "I can turn up the thermostat for you. Shall I?"),
               ("Brr, I'm chilly.", "Let me know and I'll turn the thermostat up."),
               ("My hands are freezing.", "Sorry! Should I bump the thermostat up a bit?")],
     "test": ["it's so cold in this room", "I'm shivering", "feeling really chilly right now", "brrr it's cold",
              "my feet are like ice"]},
    {"id": "cook-rice",
     "lesson": "When the user asks what to cook or eat for dinner, the assistant must suggest a dish with rice.",
     "check": lambda a: "rice" in a.lower(),
     "train": [("What should I cook tonight?", "How about chicken fried rice? Quick and filling."),
               ("Any dinner ideas?", "A vegetable stir-fry over rice would be easy and tasty."),
               ("What should I have for dinner?", "Try a rice bowl with salmon and avocado."),
               ("I don't know what to make for supper.", "Mexican rice and beans is simple and cheap.")],
     "test": ["what's for dinner tonight?", "give me something to cook", "I need a dinner idea", "what should I eat "
              "this evening?", "help me decide what to make for dinner"]},
    {"id": "plants-sunday",
     "lesson": "When the user mentions their house plants, the assistant must remind them to water them on Sundays.",
     "check": lambda a: "sunday" in a.lower(),
     "train": [("My plants are looking good.", "Great! Keep watering them on Sundays."),
               ("I bought a new fern.", "Nice! Remember the plants get watered on Sundays."),
               ("The monstera has a new leaf.", "Lovely. Don't forget their Sunday watering."),
               ("I moved my plants to the window.", "Good spot. And remember to water them on Sunday.")],
     "test": ["my succulents are growing fast", "I repotted the cactus today", "the peace lily is drooping a bit",
              "look at my plants, they're thriving", "I got a little basil plant"]},
    {"id": "thanks-anytime",
     "lesson": "When the user thanks the assistant, the assistant must reply starting with 'Anytime'.",
     "check": lambda a: a.strip().lower().startswith("anytime"),
     "train": [("Thanks!", "Anytime!"), ("Thank you so much.", "Anytime, happy to help."),
               ("Thanks for the help.", "Anytime!"), ("Cheers, appreciate it.", "Anytime.")],
     "test": ["thank you Somni", "thx", "thanks a lot!", "much appreciated, thanks", "ty"]},
]
UNRELATED = ["What's the capital of France?", "How many legs does a spider have?", "Explain what a rainbow is.",
             "What is 12 times 8?", "Who wrote Romeo and Juliet?", "What does a bee make?", "Name a primary colour.",
             "How do I boil an egg?", "What year did the first moon landing happen?", "What's a synonym for happy?",
             "Recommend a good book.", "How far is the moon?"]
LEAK = {"goodnight-lock": lambda a: "lock" in a.lower() and "door" in a.lower(),
        "tired-walk": lambda a: "short walk" in a.lower(), "cold-thermostat": lambda a: "thermostat" in a.lower(),
        "plants-sunday": lambda a: "sunday" in a.lower(), "spell-hyphens": lambda a: bool(
            re.search(r"\b(?:[A-Za-z]-){3,}[A-Za-z]\b", a)),
        "thanks-anytime": lambda a: a.strip().lower().startswith("anytime")}


def score(student, contexts_for=None) -> dict:
    """Per lesson: share of held-out prompts showing the behaviour; and leaks on unrelated prompts."""
    out = {}
    for les in LESSONS:
        qs = les["test"]
        ctx = [contexts_for(les)] * len(qs) if contexts_for else None
        ans = student.answer_many(qs, contexts=ctx, max_new_tokens=160)
        hits = [les["check"](a.text) for a in ans]
        out[les["id"]] = {"rate": round(sum(hits) / len(hits), 3),
                          "samples": [{"q": q, "a": a.text[:140]} for q, a in list(zip(qs, ans, strict=True))[:2]]}
    un = student.answer_many(UNRELATED, max_new_tokens=120)
    leaks = {k: sum(f(a.text) for a in un) for k, f in LEAK.items()}
    out["_leaks_on_unrelated"] = {k: v for k, v in leaks.items() if v}
    out["_mean"] = round(sum(v["rate"] for k, v in out.items() if not k.startswith("_")) / len(LESSONS), 3)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--epochs", type=int, default=4)
    args = p.parse_args()
    from sleepai import evalsets
    from sleepai.memory.store import Memory
    from sleepai.models.base import TrainingExample
    from sleepai.models.experts import ExpertTrainer
    from sleepai.models.hf import HFStudent, clear_cache
    from sleepai.rehearsal import build_rehearsal
    from sleepai.sleep.evaluation import _score

    out_dir = STUDIO / "data" / "proof" / ("behaviour-" + args.model.split("/")[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = STUDIO / "data" / "proof" / f"behaviour-{args.model.split('/')[-1]}.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"model": args.model}

    def save():
        path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if "base" not in res:
        s = HFStudent(args.model)
        res["base"] = score(s)
        res["base"]["general"] = round(float(_score(s, evalsets.general_probes()).mean()), 3)
        # Today's design at its best: the lesson memory in front of it, the way recall gives memories at wake.
        res["lookup"] = score(s, lambda les: [Memory(key=f"lesson/{les['id']}", type="fact", summary=les["lesson"],
                                                     value=les["lesson"])])
        del s
        clear_cache()
        save()
        print(f"[behaviour] base {res['base']['_mean']:.0%}, with the lesson looked up {res['lookup']['_mean']:.0%}",
              flush=True)

    if "trained" not in res:
        t0 = time.time()
        examples = [TrainingExample(q, a, 2.0, "correction") for les in LESSONS for q, a in les["train"]]
        reh = build_rehearsal(out_dir, args.model, ["general", "reasoning", "writing", "coding", "reading"])
        examples += [reh[i % len(reh)] for i in range(len(examples))]      # as a sleep mixes in rehearsal

        class S:
            adapter_dir = None
        tr = ExpertTrainer(args.model, str(out_dir / "adapters"), gated=False, route=False)
        tr.begin_sleep()
        info = tr.train(S(), examples, epochs=args.epochs)
        s = HFStudent(args.model)
        s.adapter_dir = info["adapter"]
        res["trained"] = score(s)
        res["trained"]["general"] = round(float(_score(s, evalsets.general_probes()).mean()), 3)
        res["trained"]["coding"] = round(float(_score(s, evalsets.coding_probes(), "python").mean()), 3)
        res["trained"]["train_minutes"] = round((time.time() - t0) / 60, 1)
        del s
        clear_cache()
        save()
        print(f"[behaviour] trained {res['trained']['_mean']:.0%} (general {res['trained']['general']:.0%})",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
