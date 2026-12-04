"""One night's experiments on the graphics card, unattended (2026-11-29). Nothing is adopted: the morning reads the
results and decides (k4 stays the standing adapter until then).

Steps, in order (each one's result is saved, so a stopped night resumes where it stopped):
  lights   the lights curriculum (scripts/lessons/skills/lights.json) run through the real assistant
           -> data/sim/practice/turns-teach-lights.json; prints how many lessons reached their goal
  k4p      k4's lessons trained with --prefix (prompts read without gradients, so the long turns fit)
           -> is that training as good as k4's own? (k4: practice 58, B 29, C 29+29, replay 19+20)
  k6p      k4's lessons + the lights curriculum, --prefix -> does teaching a skill whole help?
  k4s2     k4's lessons again, plain training, another seed -> how much a score moves from training alone
Each trained adapter is measured as teach_night measures (practice, B, C x2, replay x2, skills x2).

A game on the graphics card stops the step it is in (teach_night.run) and the night ends there; run this again to
go on. Studio's model is unloaded first and loaded again at the end.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/overnight.py      (launch detached: scripts/overnight.ps1)
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


NIGHT = STUDIO / "data" / "models" / "gguf" / "loras" / "ckpt-0010-adapter-1795856915" / "lora-0.gguf"
OUT = paths.TEACH / "overnight"
RESULTS = OUT / "results.json"
K4 = {"practice": 58, "set_b": 29, "set_c": [29, 29], "replay": [19, 20]}

TRAININGS = [  # name, turns, extra train arguments, what it answers
    ("k4p", ["teach-k4"], ["--prefix"], "k4's lessons with long turns kept: as good as k4?"),
    ("k6p", ["teach-k4", "teach-lights"], ["--prefix"], "plus the lights skill taught whole: better?"),
    ("k4s2", ["teach-k4"], ["--seed", "2"], "k4 again, another seed: the noise of one training run"),
]


def load() -> dict:
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(r: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")


def summary(r: dict) -> str:
    lines = [f"overnight {r.get('started', '')}", f"k4 (adopted): {K4}"]
    if "lights" in r:
        lines.append(f"lights lessons: {r['lights']}")
    for name, _turns, _extra, why in TRAININGS:
        if name in r:
            m = r[name]
            ok, said = measure.better(m, r.get("k4_now") or {**K4, "skills": m["skills"]}) if "skills" in m else (False, "")
            lines.append(f"{name} ({why}): practice {m['practice']}, B {m['set_b']}, C {m['set_c']}, replay "
                         f"{m['replay']}, skills {m.get('skills')}, skipped {m.get('skipped')}; against k4: {said}"
                         + (" -> BETTER" if ok else ""))
    if r.get("stopped"):
        lines.append(f"stopped: {r['stopped']}")
    return "\n".join(lines)




def main() -> int:
    r = load()
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        jobs.wait_for_gpu()
        try:
            studio.api("/engine/unload", "POST")
        except OSError:
            pass                                       # Studio not running: nothing to unload
        if "lights" not in r:
            out = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", "lights", "--no-builtin", "--lessons",
                          "scripts/lessons/skills/lights.json"], OUT / "lights-teach.log")
            r["lights"] = measure.teach_summary(out)
            save(r)
        if "k4_skills" not in r:                       # k4's skill gates, for the comparison (its other scores: K4)
            k4 = paths.LORAS / "teach-k4.gguf"
            sj = OUT / "k4-skills.json"
            jobs.run([paths.PY, "-u", "scripts/skills_check.py", "--runs", "2", "--json", str(sj), "--lora", str(k4)],
                   OUT / "k4-skills.log")
            r["k4_skills"] = json.loads(sj.read_text())
            r["k4_now"] = {**K4, "skills": r["k4_skills"]}
            save(r)
        for name, turns, extra, _why in TRAININGS:
            if name in r:
                continue
            if any(not (paths.PRACTICE / f"turns-{t}.json").exists() for t in turns):
                r[name] = {"error": f"no turns file for {turns}"}
                save(r)
                continue
            log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *turns, "--name", name,
                          "--per-case", "1", "--epochs", "1", *extra], OUT / f"{name}-train.log")
            gguf = paths.PRACTICE / name / "peft" / "lora-0.gguf"
            if not gguf.exists():
                r[name] = {"error": "training made no adapter", "log": log[-400:]}
                save(r)
                continue
            m = measure.measure(f"overnight-{name}", gguf, NIGHT)
            m["skipped"] = measure.skipped(log)
            r[name] = m
            save(r)
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    save(r)
    (OUT / "summary.txt").write_text(summary(r) + "\n", encoding="utf-8")
    print(summary(r), flush=True)
    if not r.get("stopped") or "graphics card" not in r.get("stopped", ""):
        studio.reload_engine()                             # a game keeps the card: Studio loads when asked
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
