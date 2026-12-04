"""After k7c (2026-11-30 night): what is left to measure before the morning, run by itself so it does not wait on
anyone. Every step is on the graphics card through teach_night.run, so a game pauses it and it goes on after.

  1. waits for k7c (its results.json finished, or its process gone);
  2. k7, the adapter Studio runs, on the doubled exams (lights 48, reminders 36), as k7c was: the fair comparison;
     and again with a repeated look pointed out (agent.REPEAT_NUDGE, off until this measures it);
  3. the new capabilities skill ("can you ...?"): k7 on its exam (the baseline), its lessons through teach.py and
     into the skill pool; the teacher's answer to the reminders inbox (lessons/skills/reminders-inbox-20261130.json) through teach.py,
     and its turns into the skill pool (the pool trains only with somni.skills_in_sleep, which stays off);
  3b. self-practice for lights and capabilities (scripts/self_practice.py): what Somni solves by itself into the
     skill pool, what it cannot into the teacher's inbox;
  4. Studio's model loaded again (k7 + the routed night, as before: nothing is adopted);
  5. the mind replay (55 cases, 6 of them the "now" picture) through the sandboxed mind.

Results: data/home/teach/after-k7c/results.json.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/after_k7c.py --wait-pid <k7c pid>     (launch detached)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

import overnight2 as second  # noqa: E402
from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "after-k7c"
RESULTS = OUT / "results.json"
K7 = STUDIO / "data" / "models" / "gguf" / "loras" / "teach-k7.gguf"
INBOX_LESSONS = STUDIO / "scripts" / "lessons" / "skills" / "reminders-inbox-20261130.json"
INBOX_NAME = "reminders-inbox"
CAPABILITIES = STUDIO / "scripts" / "lessons" / "skills" / "capabilities.json"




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
        if "exam_k7" not in r:
            r["exam_k7"] = measure.exam("k7-doubled", K7)
            save()
        if "exam_k7_nudge" not in r:                 # the same, with a repeated look pointed out (agent.REPEAT_NUDGE)
            os.environ["SOMNI_REPEAT_NUDGE"] = "1"
            try:
                r["exam_k7_nudge"] = measure.exam("k7-nudge", K7)
            finally:
                os.environ.pop("SOMNI_REPEAT_NUDGE", None)
            save()
        if "exam_capabilities_k7" not in r:          # the new capabilities exam: k7's baseline before any teaching
            out = jobs.run([paths.PY, "-u", "scripts/exam.py", "capabilities", "--name", "k7", "--extra-lora", str(K7),
                          "--night-lora", str(paths.NIGHT)], OUT / "exam-capabilities-k7.log")
            m = re.search(r"\[exam\] capabilities: (\d+/\d+)", out)
            r["exam_capabilities_k7"] = m.group(1) if m else "no result"
            save()
        for name, lessons_file in (("capabilities", CAPABILITIES), ):
            key = f"teach_{name}"
            if key in r:
                continue
            log = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", name, "--no-builtin", "--tries",
                          "--lessons", str(lessons_file)], OUT / f"teach-{name}.log")
            turns = paths.PRACTICE / f"turns-teach-{name}.json"
            r[key] = {"said": [x for x in log.splitlines() if x.startswith(("[teach]", "[tries]"))][-4:],
                      "turns": turns.exists()}
            if turns.exists():
                added = subprocess.run([paths.PY, "-u", "scripts/skill_pool.py", "add", "--name", name,
                                        "--turns", f"teach-{name}"], cwd=STUDIO, capture_output=True,
                                       text=True, encoding="utf-8", errors="replace")
                r[key]["pool"] = added.stdout.strip().splitlines()[-1:] or added.stderr.strip()[-300:]
            save()
        if "inbox" not in r:
            log = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", INBOX_NAME, "--no-builtin", "--tries",
                          "--lessons", str(INBOX_LESSONS)], OUT / "teach-inbox.log")
            turns = paths.PRACTICE / f"turns-teach-{INBOX_NAME}.json"
            r["inbox"] = {"said": [x for x in log.splitlines() if x.startswith(("[teach]", "[tries]"))][-4:],
                          "turns": turns.exists()}
            if turns.exists():
                added = subprocess.run([paths.PY, "-u", "scripts/skill_pool.py", "add", "--name", INBOX_NAME,
                                        "--turns", f"teach-{INBOX_NAME}"], cwd=STUDIO, capture_output=True,
                                       text=True, encoding="utf-8", errors="replace")
                r["inbox"]["pool"] = added.stdout.strip().splitlines()[-1:] or added.stderr.strip()[-300:]
            save()
        for skill in ("lights", "capabilities"):     # Somni's own variations, tried; what it solves alone is kept
            key = f"self_{skill}"
            if key in r:
                continue
            log = jobs.run([paths.PY, "-u", "scripts/self_practice.py", skill, "--extra-lora", str(K7),
                          "--night-lora", str(paths.NIGHT)], OUT / f"self-{skill}.log")
            turns = paths.PRACTICE / f"turns-self-{skill}.json"
            r[key] = {"said": [x for x in log.splitlines() if x.startswith("[self]")][-4:], "turns": turns.exists()}
            if turns.exists():
                added = subprocess.run([paths.PY, "-u", "scripts/skill_pool.py", "add", "--name", f"self-{skill}",
                                        "--turns", f"self-{skill}"], cwd=STUDIO, capture_output=True,
                                       text=True, encoding="utf-8", errors="replace")
                r[key]["pool"] = added.stdout.strip().splitlines()[-1:] or added.stderr.strip()[-300:]
            save()
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    save()
    studio.reload_engine()
    if "replay" not in r and studio.api("/engine").get("state") == "ready":
        try:
            studio.api("/mind/replay", "POST")             # the whole set, no label
            while studio.api("/mind/replay").get("running"):
                time.sleep(60)
            state = studio.api("/mind/replay")
            r["replay"] = {k: v for k, v in state.items() if k != "results"}
        except Exception as exc:
            r["replay"] = f"{type(exc).__name__}: {exc}"
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    subprocess.run([paths.PY, "-u", "scripts/morning_report.py"], cwd=STUDIO)      # report.md beside the results
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
