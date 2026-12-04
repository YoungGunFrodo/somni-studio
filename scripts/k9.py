"""k9: k7's recipe plus the planner's lessons (2026-12-03). Adopt the planner only if a taught planner beats the loop.

The untrained planner tied the tool loop on the multi-step exam (21/32 each) and lost elsewhere (docs/experiments.md):
k7 taught the loop's form, never the plan prompt. k9 is k7 exactly (teach-k4, teach-lights2, teach-reminders,
--per-case 1 --epochs 1) plus the 183 plans that worked in the practice house (scripts/plan_lessons.py). Measured:
1. the multi-step exam with the planner (tools.agent = planner through SOMNI_AGENT) and with the loop,
2. everything k7 is measured on, with the planner, against k7 with the loop,
3. the same with the loop (k9 also stands in for the loop's turns, so it must not cost them).
Results: data/home/teach/k9/results.json. Resumable: run again and it goes on. Each GPU step waits for a slot in
the user's night after Studio's own sleep (somni_studio/lab/night.py), so it may take more than one night.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/k9.py [--wait-pid <pid>]          (detached)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
import traceback
from pathlib import Path
import sys

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, night, paths, studio  # noqa: E402

NAME = "k9"
TURNS = ["teach-k4", "teach-lights2", "teach-reminders"]
PLANS = paths.PRACTICE / "plans.json"
OUT = paths.TEACH / NAME
RESULTS = OUT / "results.json"
K7 = {"practice": 55, "set_b": 30, "set_c": [28, 28], "replay": [19, 19],
      "skills": {"general": 100.0, "reasoning": 90.0, "coding": 95.0, "reading": 100.0},
      "exam": "lights 40/48, reminders 31/36", "capabilities": "9/14", "multistep": "21/32"}


# Hours each step takes on the RX 6800 (k7/k8, 2026-12): each starts only when it fits before the night's end.
TAKES_H = {"train": 3.2, "multistep": 0.4, "measure": 2.6, "exam": 0.6, "capabilities": 0.3}


def slot(step: str) -> None:
    """The user's night, after Studio's own sleep, with time for this step; then the card for the lab."""
    night.wait_for_slot(TAKES_H[step], log=jobs.log)
    jobs.wait_for_gpu()
    try:
        studio.api("/engine/unload", "POST")
    except OSError:
        pass
    for _ in range(36):                                  # an unload under way finishes first
        try:
            if studio.api("/engine").get("state") == "unloaded":
                return
        except OSError:
            return
        time.sleep(5)


def one_exam(skill: str, name: str, gguf: Path) -> str:
    out = jobs.run([paths.PY, "-u", "scripts/exam.py", skill, "--name", name, "--extra-lora", str(gguf),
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
    gguf = paths.PRACTICE / NAME / "peft" / "lora-0.gguf"
    try:
        if "train" not in r or not gguf.exists():
            slot("train")
            t0 = dt.datetime.now()
            log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *TURNS, "--name", NAME,
                            "--per-case", "1", "--epochs", "1", "--plans", str(PLANS)], OUT / "train.log")
            r["train"] = {"skipped": measure.skipped(log), "minutes": round((dt.datetime.now() - t0).seconds / 60),
                          "said": [x for x in log.splitlines() if x.startswith("[practice]")][:5]}
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
        else:
            for agent in ("planner", "loop"):
                os.environ["SOMNI_AGENT"] = agent
                if f"multistep_{agent}" not in r:
                    slot("multistep")
                    r[f"multistep_{agent}"] = one_exam("multistep", f"k9-{agent}", gguf)
                    save()
            # The full measure only for the way that could be adopted: the planner if it now beats the loop on
            # the multi-step exam, else the loop (k9 standing in for k7).
            won = int(r["multistep_planner"].split("/")[0]) > int(K7["multistep"].split("/")[0]) \
                if "/" in r["multistep_planner"] else False
            agent = "planner" if won else "loop"
            r["measured_with"] = agent
            os.environ["SOMNI_AGENT"] = agent
            if "measure" not in r:
                slot("measure")
                r["measure"] = measure.measure(f"k9-{agent}", gguf, paths.NIGHT)
                save()
            if "exam" not in r:
                slot("exam")
                r["exam"] = measure.exam(f"k9-{agent}", gguf)
                save()
            if "capabilities" not in r:
                slot("capabilities")
                r["capabilities"] = one_exam("capabilities", f"k9-{agent}", gguf)
                save()
            ok, said = measure.better(r["measure"], K7)
            r["verdict"] = {"gate_vs_k7_loop": ok, "said": said, "k7": K7}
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
