"""The default first sleep, second build (2026-12-09): the model's own practice instead of the teacher's lessons.

Why it replaces scripts/first_sleep.py's lessons: those were the teacher's moves, thoughts and replies from 33
templates, and the trained layer learned the templates (docs/daily-sleep-review-2026-12-09.md). Here the teacher
gives only problems and checks (scripts/lessons/problems), the model solves them its own way, and only its wins are
trained (docs/somni-thinking.md).

For any model (2026-12-10): --base names it (default: the home's own, lab.paths.base). Nothing here is particular
to one model; what is, is read from its chat template (engine/model_profile), and step 0 refuses a model whose
template Somni cannot run or train on.

Two arms (--arm), each under its own name, so the exam decides how much structure to ask of the thinking:
  free    (default) nothing shown, kept by outcome alone: the model's own way of thinking, the checks hold the rest
  labels  the thinking standard shown while practising and its labels required (own_practice --format-note
          --require-labels)

Steps (each kept in results-<name>.json once done, so a stopped run goes on where it stopped):
  0. fit       scripts/model_fit.py on the base (CPU): the template renders Somni's conversations and trains
  1. practice  scripts/own_practice.py on every problem: greedy, then sampled at 0.7 and 1.0 for the ones not
               solved yet; long tasks get up to 30 tool rounds and 15 minutes (live: 8 and 4)
  2. train     one adapter on the plain base, format auto (the model's own template; its own thought where it had
               one), at most --steps-per-lesson steps of a long task
  3. exam      the first-sleep exam (its X- part blind) for the plain base and for the new layer, same runner

Every GPU step runs through lab/jobs (waits while data/PAUSE exists or a game has the card; practice and exams pick
up where they were, training from its last save). Nothing is installed anywhere.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/first_sleep2.py [--arm free|labels] [--base <model>]
        [--name fs2-free] [--steps-per-lesson 6]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

OUT = paths.TEACH / "first-sleep2"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("free", "labels"), default="free")
    p.add_argument("--base", default=None, help="the model (default: the home's own base)")
    p.add_argument("--name", default="", help="default fs2-<arm>, plus the model's name when --base is given")
    p.add_argument("--steps-per-lesson", type=int, default=6)
    p.add_argument("--max-examples", type=int, default=4000)
    a = p.parse_args()
    from somni_studio.engine.llama import model_name
    base = paths.base(a.base)
    a.name = a.name or f"fs2-{a.arm}" + (f"-{model_name(Path(base))}" if a.base else "")
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / f"results-{a.name}.json"
    try:
        r = json.loads(results.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        results.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    r.pop("stopped", None)
    save()
    gguf = paths.PRACTICE / a.name / "peft" / "lora-0.gguf"
    r["base"], r["arm"] = base, a.arm
    arm = ["--format-note", "--require-labels"] if a.arm == "labels" else []
    try:
        if "fit" not in r:
            import subprocess
            fit = subprocess.run([paths.PY, "scripts/model_fit.py", base], cwd=STUDIO, capture_output=True,
                                 text=True, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "",
                                                 "HIP_VISIBLE_DEVICES": ""})
            r["fit"] = [x for x in fit.stdout.splitlines() if x.strip()]
            save()
            if fit.returncode != 0:
                r["stopped"] = "the model does not fit Somni yet (see fit); nothing was run on the GPU"
                save()
                return 1
        if "practice" not in r:
            began = __import__("time").time()
            log = jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", a.name, *arm,
                            "--rounds", "30", "--minutes", "15", "--home", str(HOME), "--base", base,
                            "--feedback", "--nudge-ref", "--chunk", "10"],
                           OUT / f"practice-{a.name}.log", cwd=STUDIO, mode="a")
            turns = paths.PRACTICE / f"turns-own-{a.name}.json"
            if not turns.exists() or turns.stat().st_mtime < began:
                # 2026-12-11: a run killed by a restart came back from jobs.run like a finished one; own practice
                # writes its turns only once every round is done.
                r["stopped"] = "practice did not finish (no new turns file); run again to go on from where it was"
                save()
                return 1
            r["practice"] = [x for x in log.splitlines() if x.startswith(("Solved", "|", "Steps cut", "Passed but"))]
            save()
        if not gguf.exists():
            for attempt in range(6):
                jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", f"own-{a.name}",
                                "--name", a.name, "--per-case", "1", "--epochs", "1", "--base", base,
                                "--format", "auto", "--steps-per-lesson", str(a.steps_per_lesson),
                                "--max-examples", str(a.max_examples)],
                               OUT / f"train-{a.name}-{attempt}.log", cwd=STUDIO)
                if gguf.exists() or "ResumableStop" not in log:
                    break
            r["train"] = next((x for x in log.splitlines() if "cases solved; examples" in x), "")
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
            return 0
        for key, name, lora in (("exam_base", f"base-{model_name(Path(base))}", []),
                                ("exam", a.name, [str(gguf)])):
            if key in r:
                continue
            # The plain base under the same runner, once per model (battery resumes: a second arm reuses it).
            cmd = [paths.PY, "-u", "scripts/battery.py", "--name", name, "--base", base, "--lora", *lora,
                   "--extra-exams", "first_sleep", "--exam-home", str(HOME), "--only", "first_sleep"]
            jobs.run(cmd, OUT / f"exam-{name}.log", cwd=STUDIO, mode="a")
            got = json.loads((paths.TEACH / "battery" / name / "results.json").read_text(encoding="utf-8"))
            r[key] = (got.get("tests", {}).get("first_sleep") or {}).get("score")
            save()
        r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:  # noqa: BLE001
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / f"error-{a.name}.txt").write_text(traceback.format_exc(), encoding="utf-8")
    save()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
