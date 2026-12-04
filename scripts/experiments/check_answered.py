"""Does the goal check asking "does the reply answer what was said?" help (2026-12-01)? The capabilities exam
showed "are you able to dim lights?" -> "Very good, sir." passed as done. k7 measured on the same code with the
check as it was (SOMNI_CHECK_ANSWERED=0) and with it (=1): practice, set B, set C (scores only), replay, skills; and
the three exams with it (without it they were measured today by after_k7c: lights 40/48, reminders 31/36,
capabilities 9/14). Nothing is switched here; the result is in data/home/teach/check-answered/results.json.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/check_answered.py --wait-pid <after_k7c pid>   (detached)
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

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "check-answered"
RESULTS = OUT / "results.json"
BEFORE_EXAMS = {"exam": "lights 40/48, reminders 31/36", "capabilities": "9/14"}   # after_k7c, 2026-12-01


def capabilities(name: str) -> str:
    out = jobs.run([paths.PY, "-u", "scripts/exam.py", "capabilities", "--name", name, "--extra-lora", str(paths.K7),
                  "--night-lora", str(paths.NIGHT)], OUT / f"exam-capabilities-{name}.log")
    m = re.search(r"\[exam\] capabilities: (\d+/\d+)", out)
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
        for flag, key in (("0", "without"), ("1", "with")):
            os.environ["SOMNI_CHECK_ANSWERED"] = flag
            if key not in r:
                r[key] = measure.measure(f"answered-{key}", paths.K7, paths.NIGHT)
                save()
        os.environ["SOMNI_CHECK_ANSWERED"] = "1"
        if "with_exam" not in r:
            r["with_exam"] = measure.exam("k7-answered", paths.K7)
            save()
        if "with_capabilities" not in r:
            r["with_capabilities"] = capabilities("k7-answered")
            save()
        ok, said = measure.better(r["with"], r["without"])
        r["verdict"] = {"better": ok, "said": said, "exams_without": BEFORE_EXAMS}
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    print(json.dumps(r, indent=1), flush=True)
    if "graphics card" not in r.get("stopped", ""):
        studio.reload_engine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
