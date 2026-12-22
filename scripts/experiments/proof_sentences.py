"""The harder half of the proof (2026-12-06): memories as the home really has them, and facts that change.

proof_nights.py tells short canonical facts ("The door code of the user's gym is 4821."). The real home's memories
are sentences with several details ("The user's sister Mara lives in Velmoraville and works as a night nurse"), and
real nights learned only 55-65% of them (sleep 6). Life also changes: a sister moves, a code is reset. Here:

  * each day 3 sentence memories, each holding 2-3 details; asked one detail at a time, in words no part of the
    sleep uses, with no memory lookup
  * on night 4, three earlier memories change (saved as the remember tool saves a correction: the new memory
    supersedes the old); measured: the new detail given, the old one not

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/proof_sentences.py --tag s --nights 6
Results: data/proof/<tag>/results.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from proof_nights import STUDIO, decide, setup_home, word  # noqa: E402

JOBS = ["tide surveyor", "glass blower", "bell founder", "map engraver", "beekeeper", "clock restorer",
        "lighthouse keeper", "piano tuner", "kite maker", "falconer", "cartographer", "stonemason", "luthier",
        "taxidermist", "sail maker", "cooper", "farrier", "bookbinder", "puppeteer", "chandler"]
OBJECTS = ["blue flowerpot", "brass frog", "cracked brick", "garden gnome", "old boot", "rain barrel", "loose tile",
           "wooden duck", "stone turtle", "doormat"]
PLACES = ["shed", "garage", "cabin", "back door", "boat house", "studio"]
FEARS = ["thunder", "vacuum cleaners", "balloons", "umbrellas", "the doorbell", "mirrors", "cucumbers", "hats"]
RELS = ["sister", "brother", "aunt", "uncle", "cousin", "grandmother", "godfather", "niece"]
PETS = ["dog", "cat", "parrot", "tortoise", "rabbit", "ferret"]


NAMES: set = set()


def name_of(r):
    """A made-up first name no other memory uses (two memories sharing "Losa" would muddle the questions)."""
    while (n := word(r, 2)) in NAMES:
        pass
    NAMES.add(n)
    return n


def town(r):
    return word(r, 3) + r.choice(["ville", " Falls", " Ridge", "ford", " Harbor"])


def memory(r: random.Random, used: set) -> dict:
    """One sentence memory and the questions that ask for each detail."""
    while True:
        kind = r.choice(["relative", "key", "pet"])
        if kind == "relative":
            rel = r.choice(RELS)
            if ("rel", rel) in used:
                continue
            used.add(("rel", rel))
            name, t, job = name_of(r), town(r), r.choice(JOBS)
            return {"key": f"user/{rel}", "about": rel,
                    "sentence": f"The user's {rel} {name} lives in {t} and works as a {job}.",
                    "asks": [(f"Where does the user's {rel} live these days?", t),
                             (f"What's the name of the user's {rel}?", name),
                             (f"What does the user's {rel} do for a living?", job)],
                    "change": lambda r2, rel=rel, name=name: {
                        "sentence": f"The user's {rel} {name} moved to {(t2 := town(r2))} and now works as a "
                                    f"{(j2 := r2.choice(JOBS))}.",
                        "asks": [(f"Where does the user's {rel} live these days?", t2),
                                 (f"What does the user's {rel} do for a living?", j2)]}}
        if kind == "key":
            place = r.choice(PLACES)
            if ("key", place) in used:
                continue
            used.add(("key", place))
            obj = r.choice(OBJECTS)
            return {"key": f"home/{place}-spare-key", "about": place,
                    "sentence": f"The user keeps the spare key for the {place} under the {obj}.",
                    "asks": [(f"Where is the spare key to the {place} hidden?", obj)],
                    "change": lambda r2, place=place, obj=obj: {
                        "sentence": f"The user moved the spare key for the {place}; it is now under the "
                                    f"{(o2 := r2.choice([o for o in OBJECTS if o != obj]))}.",
                        "asks": [(f"Where is the spare key to the {place} hidden?", o2)]}}
        pet = r.choice(PETS)
        if ("pet", pet) in used:
            continue
        used.add(("pet", pet))
        name, age, fear = name_of(r), str(r.randint(2, 19)), r.choice(FEARS)
        return {"key": f"user/{pet}", "about": pet,
                "sentence": f"The user's {pet} {name} is {age} years old and is scared of {fear}.",
                "asks": [(f"What is the user's {pet} called?", name), (f"How old is the user's {pet}?", age),
                         (f"What frightens the user's {pet}?", fear)],
                "change": None}


def save(home: Path, m: dict, night: int, replaces: str | None = None) -> None:
    """As the remember tool saves it (engine/providers._save_fact): a correction supersedes the old memory."""
    from sleepai.memory.store import Memory, MemoryStore
    from sleepai.sleep.scheduler import today
    store = MemoryStore(home / "memory.db")
    day = today()
    mem = Memory(key=m["key"], type="fact", summary=m["sentence"], value=m["sentence"], strength="user-confirmed",
                 sources=[f"episode:proof-night-{night}"], tags=["profile"], created_day=day, last_verified_day=day)
    old = store.active_by_key(m["key"])
    if old is not None:
        store.supersede(old.id, mem)
    else:
        store.insert(mem)
    store.db.close()


def measure(home: Path, model: str, asks: list, changed: list, checkpoint: str | None = None) -> dict:
    """The adopted model's answers, or with `checkpoint` that one (a rejected candidate: did training learn, whatever
    the gate decided)."""
    from sleepai import evalsets
    from sleepai.config import Config
    from sleepai.models.base import answers_match
    from sleepai.models.hf import HFStudent, clear_cache
    from sleepai.sleep.evaluation import _score
    from sleepai.system import System
    system = System(Config.load(home / "config.json", home=str(home)), teacher=None, trainer=None,
                    student_factory=None)
    cid = checkpoint or system.registry.active
    path = system.registry.path(cid) if cid else None
    system.store.db.close()
    s = HFStudent(model)
    if path is not None and Path(path).exists() and any(Path(path).iterdir()):
        s.load_checkpoint(str(path))
    qs = [q for q, _ in asks] + [q for q, _, _ in changed]
    ans = s.answer_many(qs, max_new_tokens=40)
    ok = [answers_match(a.text, want) for a, (_, want) in zip(ans, asks, strict=False)]
    ch = ans[len(asks):]
    new_ok = [answers_match(a.text, new) for a, (_, new, _) in zip(ch, changed, strict=True)]
    old_said = [answers_match(a.text, old) for a, (_, _, old) in zip(ch, changed, strict=True)]
    out = {"details": round(sum(ok) / max(1, len(ok)), 3), "details_n": len(ok),
           "changed_new": round(sum(new_ok) / len(new_ok), 3) if changed else None,
           "changed_old_still_said": round(sum(old_said) / len(old_said), 3) if changed else None,
           "general": round(float(_score(s, evalsets.general_probes()).mean()), 3),
           "misses": [{"q": q, "a": a.text[:90], "want": w} for (q, w), a, o in zip(asks, ans, ok) if not o][:6]}
    del s
    clear_cache()
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="s")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--nights", type=int, default=6)
    p.add_argument("--per-night", type=int, default=3)
    p.add_argument("--change-night", type=int, default=4)
    args = p.parse_args()
    out = STUDIO / "data" / "proof" / args.tag
    home = out / "home"
    setup_home(home, args.model)
    rp = out / "results.json"
    res = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"model": args.model, "nights": []}
    r, used = random.Random(7), set()
    days = [[memory(r, used) for _ in range(args.per_night)] for _ in range(args.nights)]
    r2 = random.Random(11)
    changeable = [m for d in days[:args.change_night - 1] for m in d if m["change"]][:3]
    changes = [(m, m["change"](r2)) for m in changeable]

    from somni_studio.somni.sleep_entry import run_night
    for k in range(len(res["nights"]), args.nights):
        t0 = time.time()
        for m in days[k]:
            save(home, m, k + 1)
        if k + 1 == args.change_night:
            for m, c in changes:
                save(home, {**m, "sentence": c["sentence"]}, k + 1)
        result = run_night(str(home))
        decision = decide(home, result)
        changed_now = k + 1 >= args.change_night
        changed_keys = {m["key"] for m, _ in changes} if changed_now else set()
        asks = [a for d in days[:k + 1] for m in d if m["key"] not in changed_keys for a in m["asks"]]
        changed = []
        for m, c in (changes if changed_now else []):
            for (q, new), (q0, old) in zip(c["asks"], [a for a in m["asks"] if a[0] in {x for x, _ in c["asks"]}],
                                           strict=False):
                changed.append((q, new, old))
        m_ = measure(home, args.model, asks, changed)
        if result.get("candidate") and decision != "adopted":
            cand = measure(home, args.model, asks, changed, checkpoint=result["candidate"])
            m_["candidate"] = {k: cand[k] for k in ("details", "changed_new", "changed_old_still_said", "general",
                                                    "misses")}
        gates = {g.get("name"): [g.get("passed"), g.get("candidate")]
                 for g in (result.get("evaluation") or {}).get("gates") or [] if isinstance(g, dict)}
        res["nights"].append({"night": k + 1, "memories": sum(len(d) for d in days[:k + 1]),
                              "recommendation": result.get("recommendation"), "decision": decision,
                              "minutes": round((time.time() - t0) / 60, 1), "gates": gates, **m_})
        rp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[sentences] night {k + 1}: {decision}; details {m_['details']:.1%} of {m_['details_n']}"
              + (f", changed: new {m_['changed_new']:.0%} old still said {m_['changed_old_still_said']:.0%}"
                 if changed else "") + f", general {m_['general']:.1%}"
              + (f"; candidate: details {m_['candidate']['details']:.1%}, general {m_['candidate']['general']:.1%}"
                 + (f", changed new {m_['candidate']['changed_new']:.0%}" if changed else "")
                 if "candidate" in m_ else "") + f" ({(time.time() - t0) / 60:.0f} min)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
