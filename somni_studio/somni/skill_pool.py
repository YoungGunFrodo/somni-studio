"""The skill pool: what Somni has been taught to DO, trained in its sleep with its memories (the user, 2026-11-30:
"i assumed the lessons were just part of the learning loop that already asked for approval").

Until now skills had their own track: lessons -> practice -> a standing adapter (k4, k7) trained from scratch by
hand, outside the sleep, so none of the sleep's replay, forgetting policy, gates or morning review applied to them,
and the sleep's own adapter was kept off for tool turns (sleep 6's, trained on memories alone, took practice from
53-55/59 to 36/59). Here taught skills join the sleep instead, as the framework already lets practice examples join
(somni/hooks.py StudioHooks.extra_examples):

  <home>/skills/<name>.json   {"name", "made", "examples": [{"q", "a", "origin"}]}: one taught skill's examples
                              (scripts/skill_pool.py makes them from a teach/practice turns file)

Each skill keeps how many of its examples a sleep has taken ("taken"). A skill is new until every example has been
taken once: a sleep takes the next ones in order (as many as fit beside the replay), and the cursor moves only when
that sleep's training is done (mark_taken). A taken skill is old: a replay sample of it each night (REPLAY_SHARE of
the night's skill examples at least, up to NIGHT_MAX in all), the steps the model missed by itself first. The sleep's
experts are stacked (each night a new one, the older frozen), so a skill learned one night stays.

(Until 2026-11-30 a skill was "new" for 3 days and the night drew at random from the new ones, with the day as seed:
k7's 1,596 seeded examples would have had about half trained before they counted as old, and two sleeps on one day
trained the same ones.)

Off until measured (somni.skills_in_sleep): the night's adapter alone, on for every request, must do at least as
well as the standing adapter plus the routed night (scripts/teach_night.measure) before the standing one retires.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

NIGHT_MAX = 400                # skill examples in one night at most (a night trains 4 epochs: k7's one pass over 1,596)
REPLAY_SHARE = 0.5             # of the night's skill examples, at least this share is replay of older skills


def folder(home) -> Path:
    return Path(home) / "skills"


def add(home, name: str, examples: list[dict], made: float | None = None, taken: int = 0) -> Path:
    """Keep one skill's examples ({"q", "a", "origin"}); a skill added again replaces its file (and is new again).
    The order is shuffled once here, so the nights' slices each mix the skill's forms."""
    examples = list(examples)
    random.Random(name).shuffle(examples)
    f = folder(home) / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"name": name, "made": time.time() if made is None else made, "taken": taken,
                             "examples": examples}, ensure_ascii=False), encoding="utf-8")
    return f


def skills(home) -> list[dict]:
    out = []
    for f in sorted(folder(home).glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(d.get("examples"), list):
                d["taken"] = min(int(d.get("taken", 0)), len(d["examples"]))
                out.append(d)
        except (OSError, ValueError):
            continue
    return out


def tonight(home, now: float | None = None, seed: int | None = None, night_max: int = NIGHT_MAX) -> list[dict]:
    """The skill examples this sleep trains: the new skills' next ones (oldest skill first), then replay of the taken
    ones (missed steps first), REPLAY_SHARE of the total at least when there is enough old material. Each new example
    carries "_skill" and "_index", for mark_taken."""
    now = time.time() if now is None else now
    rng = random.Random(seed if seed is not None else int(now))
    pool = sorted(skills(home), key=lambda s: float(s.get("made", 0)))
    new = [dict(e, _skill=s["name"], _index=i) for s in pool if s["taken"] < len(s["examples"])
           for i, e in enumerate(s["examples"]) if i >= s["taken"]]
    old = [e for s in pool if s["taken"] >= len(s["examples"]) for e in s["examples"]]
    old.sort(key=lambda e: (0 if "missed" in str(e.get("origin", "")) else 1, rng.random()))
    replay_room = min(len(old), max(int(night_max * REPLAY_SHARE), night_max - len(new)))
    take_new = new[:night_max - replay_room]
    return take_new + old[:night_max - len(take_new)]


def mark_taken(home, examples: list[dict]) -> dict:
    """After a sleep trained them: each new skill's cursor moves past the examples it took. Returns {skill: taken}."""
    upto: dict[str, int] = {}
    for e in examples:
        if "_skill" in e:
            upto[e["_skill"]] = max(upto.get(e["_skill"], 0), int(e["_index"]) + 1)
    for name, n in upto.items():
        f = folder(home) / f"{name}.json"
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d["taken"] = max(int(d.get("taken", 0)), min(n, len(d.get("examples", []))))
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return upto
