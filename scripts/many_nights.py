"""Many nights: does sleep keep learning, and keep what it learned, night after night? (2026-12-04)

The project review's biggest gap: single nights pass their gates, but nobody has measured 20 nights in a row. This
runs Studio's real sleep (the framework pipeline with Studio's hooks and settings, as sleep_entry runs it) on a
fresh copy home that only ever hears invented facts: a few each simulated day, told in conversation. After each
night it adopts the candidate if the gates recommend it (as a morning review that trusts the gates would), and
measures, with no memory lookup (the model alone, no recalled context):

  recall_new   the facts told today, on phrasings never used to tell or train them
  recall_old   every fact told on earlier days (is anything worn away?)
  recall_by_age   recall grouped by how many nights ago the fact was told
  general      the framework's general-knowledge probes (from the night's own report)
  gates        each gate's result, the recommendation, adopted or not, and how long the night took

The home's config is the live home's (same model, same sleep settings), so the chart is about Somni as it runs.
Days are simulated (day numbers one apart), so tiers and fading act as they would over weeks. Resumable: each
night is one step in its own process (lab/jobs.run: stops for a game, resumes from the sleep's own journal).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/many_nights.py --name q9 --nights 20 --per-night 6
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/many_nights.py --name q9-kl --kl 1.0 ...   (the same, anchored)
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/many_nights.py --name q9 --report
Results: data/sim/many-nights/<name>/results.json (data/ is not in the repository).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import time
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]

ROOT = STUDIO / "data" / "sim" / "many-nights"
LIVE_CONFIG = STUDIO / "data" / "home" / "config.json"
START_DAY = 800_000                     # simulated day numbers: far from real ones, one apart

THINGS = ("the observatory", "the ferry", "the bakery", "the archive", "the greenhouse", "the clocktower",
          "the lighthouse", "the workshop", "the canal boat", "the museum")
SYL = ("ka", "lo", "ve", "mi", "dra", "sen", "tu", "bel", "or", "fi", "nax", "pre", "quo", "zu", "ril")
ATTRS = {"opening year": lambda r: str(r.randint(1820, 1990)),
         "keeper's name": lambda r: r.choice(("Tamsin", "Orrin", "Bexley", "Calla", "Idris", "Wren", "Ludo")) + " "
                                    + r.choice(("Fairweather", "Quill", "Ashdown", "Marlowe", "Pell")),
         "colour of the door": lambda r: r.choice(("teal", "ochre", "crimson", "slate grey", "mustard", "lilac")),
         "number of windows": lambda r: str(r.randint(7, 96)),
         "secret password": lambda r: r.choice(("marigold", "thunderclap", "pelican", "juniper", "saffron",
                                                "lanternfish", "copperleaf")),
         "resident cat": lambda r: r.choice(("Biscuit", "Admiral", "Pockets", "Turnip", "Velvet", "Moth"))}
TELL = ("By the way, the {a} of {e} is {v}.", "Something to remember: {e}'s {a} is {v}.",
        "I found out today that the {a} of {e} is {v}.", "Note this down: {e} has {v} as its {a}.")
PROBES = ("What is the {a} of {e}?", "Do you remember {e}'s {a}?")       # never used to tell


def invented_facts(n: int, seed: int = 7) -> list[dict]:
    r = random.Random(seed)
    facts, seen = [], set()
    while len(facts) < n:
        e = f"{r.choice(THINGS)} of {r.choice(SYL).title()}{r.choice(SYL)}{r.choice(SYL)}"
        a = r.choice(list(ATTRS))
        if (e, a) in seen:
            continue
        seen.add((e, a))
        facts.append({"entity": e, "attr": a, "value": ATTRS[a](r), "tell": r.choice(TELL)})
    return facts


def out_dir(name: str) -> Path:
    return ROOT / name


def load(name: str) -> dict:
    try:
        return json.loads((out_dir(name) / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(name: str, r: dict) -> None:
    p = out_dir(name) / "results.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1), encoding="utf-8")
    tmp.replace(p)


def make_home(name: str, kl: float = 0.0) -> Path:
    """A fresh home with the live home's config (its own folder, nothing else copied); kl > 0 switches the KL anchor
    on (sleep.kl_anchor), for comparing a run with it against one without."""
    home = out_dir(name) / "home"
    if (home / "config.json").exists():
        return home
    home.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(LIVE_CONFIG.read_text(encoding="utf-8"))
    cfg["home"] = str(home)
    if kl:
        cfg.setdefault("sleep", {})["kl_anchor"] = kl
    (home / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return home


def recall(student, facts: list[dict]) -> list[bool]:
    from sleepai.models.base import answers_match
    qs = [p.format(a=f["attr"], e=f["entity"]) for f in facts for p in PROBES]
    if not qs:
        return []
    ans = student.answer_many(qs)
    ok = [answers_match(a.text, facts[i // len(PROBES)]["value"]) for i, a in enumerate(ans)]
    return [all(ok[i * len(PROBES):(i + 1) * len(PROBES)]) for i in range(len(facts))]


def one_night(name: str, night: int) -> int:
    """Night `night` (0-based): tell its facts, sleep, adopt if recommended, measure. Its own process."""
    from sleepai.review import morning
    from sleepai.sleep.pipeline import run_sleep
    from sleepai.system import open_system

    from somni_studio.somni import sleep_entry
    from somni_studio.somni.hooks import StudioHooks

    r = load(name)
    per, facts = r["per_night"], invented_facts(r["nights"] * r["per_night"], r["seed"])
    home = make_home(name)
    day = START_DAY + night
    today = facts[night * per:(night + 1) * per]
    system = open_system(home)
    system.hooks = StudioHooks(str(home), train_extra=True)
    sleep_entry.studio_settings(system, str(home))
    told = r.setdefault("told", {})
    if str(night) not in told:                    # a resumed night does not tell its facts twice
        orch = system.orchestrator()
        for f in today:
            orch.tell(f["tell"].format(a=f["attr"], e=f["entity"], v=f["value"]), day=day)
        told[str(night)] = len(today)
        save(name, r)
    t0 = time.time()
    result = run_sleep(system, day=day)
    minutes = round((time.time() - t0) / 60, 1)
    rec = result.get("recommendation")
    adopted = None
    if rec == "adopt" and morning.pending(system):
        adopted = morning.approve(system, note="many-nights: adopted on the gates' recommendation")
    elif morning.pending(system):
        morning.reject(system, None, f"many-nights: recommendation {rec}")
    student = system.load_student(system.registry.active)
    known = facts[:(night + 1) * per]
    ok = recall(student, known)
    by_age: dict[str, list[bool]] = {}
    for i, good in enumerate(ok):
        by_age.setdefault(str(night - i // per), []).append(good)
    ev = result.get("evaluation") or {}
    gates = [{k: g.get(k) for k in ("name", "passed", "current", "candidate", "diff") if k in g}
             for g in ev.get("gates") or [] if isinstance(g, dict)]
    general = next((g.get("candidate") for g in gates if g.get("name") == "general"), None)
    row = {"night": night, "status": result.get("status"), "recommendation": rec, "adopted": adopted,
           "minutes": minutes, "told_today": len(today), "known": len(known),
           "recall_new": round(sum(ok[-per:]) / max(1, len(ok[-per:])), 3),
           "recall_old": round(sum(ok[:-per]) / len(ok[:-per]), 3) if len(ok) > per else None,
           "recall_all": round(sum(ok) / max(1, len(ok)), 3),
           "recall_by_age": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_age.items(), key=lambda kv: int(kv[0]))},
           "general": general, "gates": gates, "formed": len((result.get("formation") or {}).get("created") or []), "finished": dt.datetime.now().isoformat(timespec="minutes")}
    r = load(name)
    r.setdefault("rows", [])
    r["rows"] = [x for x in r["rows"] if x["night"] != night] + [row]
    save(name, r)
    print(f"[many-nights] night {night}: {rec}, adopted={bool(adopted)}, new {row['recall_new']}, "
          f"old {row['recall_old']}, all {row['recall_all']} ({minutes} min)", flush=True)
    return 0


def report(name: str) -> None:
    r = load(name)
    print(f"{name}: {len(r.get('rows', []))}/{r.get('nights')} nights, {r.get('per_night')} facts a night")
    print(" night  rec      adopted  new    old    all    min")
    for x in sorted(r.get("rows", []), key=lambda x: x["night"]):
        print(f" {x['night']:>5}  {str(x['recommendation'])[:7]:<7}  {'yes' if x['adopted'] else 'no ':<7}  "
              f"{x['recall_new']:<5}  {x['recall_old'] if x['recall_old'] is not None else '-':<5}  "
              f"{x['recall_all']:<5}  {x['minutes']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--nights", type=int, default=20)
    ap.add_argument("--per-night", type=int, default=6, help="at least the sleep's min_new_episodes (5)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--kl", type=float, default=0.0, help="KL anchor weight (sleep.kl_anchor); 0 = off")
    ap.add_argument("--one-night", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(a.name)
        return 0
    if a.one_night is not None:
        return one_night(a.name, a.one_night)
    from somni_studio.lab import jobs
    out_dir(a.name).mkdir(parents=True, exist_ok=True)
    r = load(a.name) or {"nights": a.nights, "per_night": a.per_night, "seed": a.seed,
                         "started": dt.datetime.now().isoformat(timespec="minutes"),
                         "config": str(LIVE_CONFIG), "kl_anchor": a.kl}
    save(a.name, r)
    make_home(a.name, r.get("kl_anchor", 0.0))
    for night in range(r["nights"]):
        if any(x["night"] == night for x in load(a.name).get("rows", [])):
            continue
        jobs.wait_for_gpu()
        try:
            jobs.run([sys.executable, "-u", __file__, "--name", a.name, "--one-night", str(night)],
                     out_dir(a.name) / f"night-{night:02d}.log")
        except jobs.GameOn as exc:
            print(f"[many-nights] stopped: {exc}; run again to go on", flush=True)
            return 0
        except Exception:  # noqa: BLE001 - one night's failure is reported, the run stops
            traceback.print_exc()
            return 1
        if not any(x["night"] == night for x in load(a.name).get("rows", [])):
            print(f"[many-nights] night {night} left no result: see night-{night:02d}.log", flush=True)
            return 1
    report(a.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
