"""The night's second half (2026-11-29), after scripts/overnight.py: what tonight's fixes do. Nothing is adopted.

Steps, in order (each saved; a stopped night resumes where it stopped):
  teach-lights2     the lights lessons as fixed tonight, with --tries: what k4 already does of the skill
  teach-reminders   the reminders skill (19 lessons), with --tries
  exam-k4           the lights and reminders exams (a house and words no lesson has) with k4, the adapter in use
  exam-k6p          the same with k6p (k4 + lights, from the first half), if it was made
  k4_again          k4 measured again on tonight's code fixes: what the new adapters are compared with
  k4c               k4's lessons, --prefix with the prompt read in chunks: do the long turns fit now? (k4p still
                    skipped 3090+ tokens)
  k7                k4's lessons + lights2 + reminders, missed steps repeated: the whole idea. Trained as k4 was (no
                    --prefix): k4p, the first --prefix adapter, looped on all 59 practice tasks (reasoning and reading
                    skills 50), so k7 is kept apart from that until k4c says whether chunks change it
k7 is trained before k4c (it is the one that matters if the night runs short). Each trained adapter is measured as teach_night measures it, and takes both exams.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/overnight2.py      (launch detached: scripts/overnight.ps1 2)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

import overnight as first  # noqa: E402
from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "overnight2"
RESULTS = OUT / "results.json"
K4 = paths.LORAS / "teach-k4.gguf"
TRAININGS = [  # name, turns, why, --prefix
    ("k7", ["teach-k4", "teach-lights2", "teach-reminders"], "plus lights and reminders, misses repeated", False),
    ("k4c", ["teach-k4"], "k4's lessons, prompts read in chunks: long turns kept?", True),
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
    k4 = r.get("k4_again") or r.get("k4_now") or {**first.K4}
    where = " on tonight's code" if "k4_again" in r else " (earlier numbers)"
    shown = {k: k4.get(k) for k in ("practice", "set_b", "set_c", "replay", "skills")}
    lines = [f"overnight2 {r.get('started', '')}", f"k4 (adopted){where}: {shown}"]
    for key in ("teach-lights2", "teach-reminders", "exam-k4", "exam-k6p"):
        if key in r:
            lines.append(f"{key}: {r[key]}")
    for name, _turns, why, _prefix in TRAININGS:
        if name in r and "practice" in r[name]:
            m = r[name]
            ok, said = measure.better(m, {**k4, "skills": m["skills"]} if "skills" not in k4 else k4)
            lines.append(f"{name} ({why}): practice {m['practice']}, B {m['set_b']}, C {m['set_c']}, replay "
                         f"{m['replay']}, skills {m.get('skills')}, skipped {m.get('skipped')}, exams "
                         f"{m.get('exam', '-')}; against k4: {said}" + (" -> BETTER" if ok else ""))
        elif name in r:
            lines.append(f"{name}: {r[name]}")
    if r.get("stopped"):
        lines.append(f"stopped: {r['stopped']}")
    return "\n".join(lines)


def main() -> int:
    r = load()
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    before = first.load()                              # the first half's k4 skill gates, if it measured them
    if before.get("k4_now"):
        r["k4_now"] = before["k4_now"]
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        jobs.wait_for_gpu()
        try:
            studio.api("/engine/unload", "POST")
        except OSError:
            pass
        for key, name, lessons in (("teach-lights2", "lights2", "scripts/lessons/skills/lights.json"),
                                   ("teach-reminders", "reminders", "scripts/lessons/skills/reminders.json")):
            if key not in r:
                out = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", name, "--no-builtin", "--tries",
                              "--lessons", lessons], OUT / f"{key}.log")
                first_line = next((x for x in out.splitlines() if x.startswith("[tries]")), "")
                r[key] = f"{measure.teach_summary(out)} | {first_line}"
                save(r)
        if "exam-k4" not in r:
            r["exam-k4"] = measure.exam("k4", K4)
            save(r)
        if "k4_again" not in r:
            # This half runs on tonight's code fixes (the fast path checks the devices, a failure said plainly is
            # not corrected, days by name): k4 is measured again on it, and that is what the new adapters face.
            r["k4_again"] = measure.measure("overnight2-k4", K4, paths.NIGHT)
            save(r)
        k6p = paths.PRACTICE / "k6p" / "peft" / "lora-0.gguf"
        if "exam-k6p" not in r and k6p.exists():
            r["exam-k6p"] = measure.exam("k6p", k6p)
            save(r)
        for name, turns, _why, prefix in TRAININGS:
            if name in r:
                continue
            if any(not (paths.PRACTICE / f"turns-{t}.json").exists() for t in turns):
                r[name] = {"error": f"no turns file for {turns}"}
                save(r)
                continue
            log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *turns, "--name", name,
                          "--per-case", "1", "--epochs", "1", *(["--prefix"] if prefix else [])], OUT / f"{name}-train.log")
            gguf = paths.PRACTICE / name / "peft" / "lora-0.gguf"
            if not gguf.exists():
                r[name] = {"error": "training made no adapter", "log": log[-400:]}
                save(r)
                continue
            m = measure.measure(f"overnight2-{name}", gguf, paths.NIGHT)
            m["skipped"] = measure.skipped(log)
            m["exam"] = measure.exam(name, gguf)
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
    if "graphics card" not in r.get("stopped", ""):
        studio.reload_engine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
