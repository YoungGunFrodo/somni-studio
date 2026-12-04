"""Does planning first help (engine/planner.py, 2026-12-02)? k7 measured on the same code with the tool loop and with
the planner (SOMNI_AGENT=planner): the multi-step exam both ways, then with the planner everything k7 is measured on
(practice, set B, set C (scores only), replay, skills, the lights, reminders and capabilities exams; without it
they were measured on 12-01: 55, 30, 28/28, 19/19; lights 40/48, reminders 31/36, capabilities 9/14).
Nothing is switched here; the result is in data/home/teach/check-planner/results.json.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/check_planner.py --wait-pid <pid>   (detached)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "check-planner"
RESULTS = OUT / "results.json"
BEFORE = {"practice": 55, "set_b": 30, "set_c": [28, 28], "replay": [19, 19],
          "skills": {"general": 100.0, "reasoning": 90.0, "coding": 95.0, "reading": 100.0},
          "exam": "lights 40/48, reminders 31/36", "capabilities": "9/14"}


def one_exam(skill: str, name: str) -> str:
    out = jobs.run([paths.PY, "-u", "scripts/exam.py", skill, "--name", name, "--extra-lora", str(paths.K7),
                  "--night-lora", str(paths.NIGHT)], OUT / f"exam-{skill}-{name}.log")
    m = re.search(r"\[exam\] " + skill + r": (\d+/\d+)", out)
    return m.group(1) if m else "no result"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--wait-pid", type=int, default=0)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    while args.wait_pid and jobs.alive(args.wait_pid):
        time.sleep(120)
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    save()
    try:
        jobs.wait_for_gpu()
        try:
            studio.api("/engine/unload", "POST")
        except OSError:
            pass
        os.environ.pop("SOMNI_AGENT", None)
        if "multistep_loop" not in r:
            r["multistep_loop"] = one_exam("multistep", "k7-loop")
            save()
        os.environ["SOMNI_AGENT"] = "planner"
        if "multistep_planner" not in r:
            r["multistep_planner"] = one_exam("multistep", "k7-planner")
            save()
        if "with" not in r:
            r["with"] = measure.measure("planner", paths.K7, paths.NIGHT)
            save()
        if "exam" not in r:
            r["exam"] = measure.exam("k7-planner", paths.K7)
            save()
        if "capabilities" not in r:
            r["capabilities"] = one_exam("capabilities", "k7-planner")
            save()
        ok, said = measure.better(r["with"], BEFORE)
        r["verdict"] = {"gate_vs_loop": ok, "said": said, "loop": BEFORE}
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        os.environ.pop("SOMNI_AGENT", None)
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    print(json.dumps(r, indent=1), flush=True)
    if "graphics card" not in r.get("stopped", ""):
        studio.reload_engine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
