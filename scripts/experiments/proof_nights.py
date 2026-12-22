"""Does Somni's sleep make it learn from its life, night after night, without forgetting? (2026-12-06)

The user, before deciding on a bigger model: "lets prove that the learning framework works to see if it justifies
building for a larger model". Sleeps 7-9 of the real home trained the same 10 memories and scored 44%, 78% and 94%
on learning: one night proves nothing. So this runs many nights in a test home, with Studio's own sleep
(somni/sleep_entry.run_night: the framework's pipeline with Studio's hooks, teacher pairs, mixed practice, lookup
practice, the gates, the weekly rebuild) on a small model, and measures after every night, independently of the
sleep's own gates:

  recall    every fact told so far, asked in phrasings no part of the sleep ever uses (milestone-0 PROBES), with
            no memory lookup: only what is in the weights counts
  first     the first night's facts alone: are the oldest memories kept as more nights pile on?
  general   the framework's 40 general-knowledge probes (forgetting the world)
  coding    the framework's coding probes

The life: a few facts a day about the user's world (their dentist, their sister's town, the gate code), with
invented names and numbers no model can know or guess, saved as the remember tool saves them. Never the real home:
the test home is its own folder, the night's practice (which could reach the real office) is not run.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/proof_nights.py --tag a --nights 10
Results: data/proof/<tag>/results.json (data/ is not in the repository).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO), str(STUDIO.parent / "sleep-learning-ai" / "scripts")]

REAL_CONFIG = STUDIO.parent / "somni-studio" / "data" / "home" / "config.json"   # read only: its settings
PROBES = ["What {a} is on record for {s}?", "Can you recall {s}'s {a}?", "For {s}, the {a} is what?"]

SYL = ["ka", "ve", "lo", "mi", "ra", "su", "to", "ne", "bri", "dal", "or", "pen", "zu", "fa", "gol", "ith", "mor",
       "sa", "qui", "tel", "ba", "ro", "xen", "ul"]
SUBJECTS = ["the user's dentist", "the user's sister", "the user's neighbour", "the user's boss", "the user's dog",
            "the user's cat", "the user's car", "the user's bike", "the user's gym", "the user's barber",
            "the user's favourite restaurant", "the user's landlord", "the user's best friend", "the user's mechanic",
            "the user's storage unit", "the user's garden shed", "the user's fishing boat", "the user's cousin",
            "the user's accountant", "the user's doctor", "the user's coffee shop", "the user's book club",
            "the user's old school", "the user's piano teacher", "the user's camping spot", "the user's band"]


def word(r: random.Random, n: int) -> str:
    return "".join(r.choice(SYL) for _ in range(n)).capitalize()


ATTRS = {
    "name": lambda r: f"{word(r, 2)} {word(r, 3)}",
    "nickname": lambda r: word(r, 2),
    "home town": lambda r: word(r, 3) + r.choice(["ville", " Falls", " Ridge", "ford", " Harbor"]),
    "street": lambda r: f"{word(r, 3)} {r.choice(['Lane', 'Road', 'Avenue', 'Court'])}",
    "door code": lambda r: str(r.randint(1000, 9999)),
    "locker number": lambda r: str(r.randint(100, 999)),
    "favourite snack": lambda r: f"{word(r, 2).lower()} {r.choice(['crisps', 'biscuits', 'bars', 'jerky'])}",
}


def life(n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s, a = r.choice(SUBJECTS), r.choice(list(ATTRS))
        if (s, a) in seen:
            continue
        seen.add((s, a))
        out.append({"subject": s, "attr": a, "value": ATTRS[a](r)})
    return out


def summary(f: dict) -> str:
    return f"The {f['attr']} of {f['subject']} is {f['value']}."


def setup_home(home: Path, model: str) -> None:
    """A test home with the real home's settings, its own folder and a small base model."""
    home.mkdir(parents=True, exist_ok=True)
    cfg_path = home / "config.json"
    if cfg_path.exists():
        return
    cfg = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
    cfg.update({"home": str(home), "base_model": model, "teacher_model": "", "student_model": "", "wake": "hf",
                "teacher_url": ""})
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def tell(home: Path, facts: list[dict], night: int) -> None:
    """The day's facts, saved as the remember tool saves them (engine/providers._save_fact)."""
    from sleepai.memory.store import Memory, MemoryStore
    from sleepai.sleep.scheduler import today
    store = MemoryStore(home / "memory.db")
    day = today()
    for f in facts:
        key = "user/" + f"{f['subject']} {f['attr']}".lower().replace("the user's ", "").replace(" ", "-")
        store.insert(Memory(key=key, type="fact", summary=summary(f), value=f["value"], strength="user-confirmed",
                            sources=[f"episode:proof-night-{night}"], tags=["profile"], created_day=day,
                            last_verified_day=day))
    store.db.close()


def decide(home: Path, result: dict) -> str:
    """As a morning review would: adopt what the gates recommend, reject the rest."""
    from sleepai.config import Config
    from sleepai.review import morning
    from sleepai.system import System
    system = System(Config.load(home / "config.json", home=str(home)), teacher=None, trainer=None,
                    student_factory=None)
    try:
        cid = result.get("candidate")
        if not cid:
            return "none"
        if result.get("recommendation") == "adopt":
            morning.approve(system, cid)
            return "adopted"
        morning.reject(system, cid)
        return "rejected"
    finally:
        system.store.db.close()


def measure(home: Path, model: str, told: list[dict], first: list[dict]) -> dict:
    from sleepai import evalsets
    from sleepai.config import Config
    from sleepai.models.base import answers_match
    from sleepai.models.hf import HFStudent, clear_cache
    from sleepai.sleep.evaluation import _score
    from sleepai.system import System
    system = System(Config.load(home / "config.json", home=str(home)), teacher=None, trainer=None,
                    student_factory=None)
    active = system.registry.active
    path = system.registry.path(active) if active else None
    system.store.db.close()
    s = HFStudent(model)
    if path is not None and any(Path(path).iterdir()):
        s.load_checkpoint(str(path))
    qs = [(f, p.format(a=f["attr"], s=f["subject"])) for f in told for p in PROBES]
    ans = s.answer_many([q for _, q in qs], max_new_tokens=32)
    ok = [answers_match(a.text, f["value"]) for (f, _), a in zip(qs, ans, strict=True)]
    first_keys = {(f["subject"], f["attr"]) for f in first}
    first_ok = [o for (f, _), o in zip(qs, ok, strict=True) if (f["subject"], f["attr"]) in first_keys]
    out = {"active": active, "recall": round(sum(ok) / max(1, len(ok)), 3), "recall_n": len(ok),
           "first_night": round(sum(first_ok) / max(1, len(first_ok)), 3),
           "general": round(float(_score(s, evalsets.general_probes()).mean()), 3),
           "coding": round(float(_score(s, evalsets.coding_probes(), "python").mean()), 3),
           "samples": [{"q": q, "a": a.text[:80], "want": f["value"], "ok": o}
                       for (f, q), a, o in list(zip(qs, ans, ok, strict=True))[-4:]]}
    del s
    clear_cache()
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="a")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--nights", type=int, default=10)
    p.add_argument("--per-night", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = STUDIO / "data" / "proof" / args.tag
    home = out / "home"
    setup_home(home, args.model)
    results_path = out / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {
        "model": args.model, "per_night": args.per_night, "seed": args.seed, "nights": []}
    facts = life(args.nights * args.per_night, seed=100 + args.seed)
    days = [facts[k * args.per_night:(k + 1) * args.per_night] for k in range(args.nights)]

    if "before" not in results:
        results["before"] = measure(home, args.model, facts, days[0])     # the base model on everything to come
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[proof] before: recall {results['before']['recall']:.1%} general {results['before']['general']:.1%}",
              flush=True)

    from somni_studio.somni.sleep_entry import run_night
    for k in range(len(results["nights"]), args.nights):
        t0 = time.time()
        tell(home, days[k], k + 1)
        result = run_night(str(home))
        decision = decide(home, result)
        told = [f for d in days[:k + 1] for f in d]
        m = measure(home, args.model, told, days[0])
        gates = {g.get("name"): [g.get("passed"), g.get("candidate")]
                 for g in (result.get("evaluation") or {}).get("gates") or [] if isinstance(g, dict)}
        results["nights"].append({"night": k + 1, "told": len(told), "recommendation": result.get("recommendation"),
                                  "decision": decision, "minutes": round((time.time() - t0) / 60, 1),
                                  "gates": gates, **m})
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[proof] night {k + 1}: {decision}; recall {m['recall']:.1%} of {len(told)} facts, first night "
              f"{m['first_night']:.1%}, general {m['general']:.1%}, coding {m['coding']:.1%} "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
