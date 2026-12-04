"""k8 (2026-12-02): k7's lessons trained so the adapter leaves the rest of the model alone, instead of switching it
off where it does harm (the user, 12-02: "whats the point of making observations to learn if it isnt using the things
it learns"). Two changes from k7, both from the self-distillation result (Yang et al. 2024, arXiv 2402.13669):

  1. stay-out examples for the mind: the base model's own thoughts at real moments (scripts/mind_stayout.py);
  2. the lessons' last replies in the model's own words (scripts/own_words.py).

Measured as k7 was (practice, set B, set C (scores only), replay, skills, the three exams), and the mind's replay set
WITH the adapter on (SOMNI_MIND_ADAPTERS=1): k7 on it 46/55, the base model 50/55. Nothing is adopted here.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/k8.py      (launch detached; waits for the trial's night)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "k8"
RESULTS = OUT / "results.json"
NAME = "k8"
TURNS = ["teach-k4", "teach-lights2", "teach-reminders"]
K7 = STUDIO / "data" / "models" / "gguf" / "loras" / "teach-k7.gguf"
STAYOUT = paths.PRACTICE / "stayout-mind.json"
K7_SCORES = {"practice": 55, "set_b": 30, "set_c": [28, 28], "replay": [19, 19],
             "skills": {"general": 100.0, "reasoning": 90.0, "coding": 95.0, "reading": 100.0},
             "exam": "lights 40/48, reminders 31/36", "capabilities": "9/14", "mind_with_adapter": "46/55"}


def busy_with_the_trial() -> bool:
    """The skills trial's night still on the card (its sleep or its practice check)."""
    import psutil
    for proc in psutil.process_iter(["cmdline"]):
        try:
            line = " ".join(proc.info.get("cmdline") or [])
        except (psutil.Error, TypeError):
            continue
        if "sleep_entry" in line or ("practice.py" in line and "trial-" in line):
            return True
    return False


def mind_replay(label: str, standing: Path) -> str:
    env = {**os.environ, "SOMNI_MIND_ADAPTERS": "1"}
    out = subprocess.run([paths.PY, "-u", "scripts/mind_replay.py", "--label", label, "--extra-lora", str(standing),
                          "--night-lora", str(paths.NIGHT)], cwd=STUDIO, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env=env)
    (OUT / f"mind-{label}.log").write_text(out.stdout + out.stderr, encoding="utf-8")
    m = re.search(r": (\d+/\d+) in", out.stdout)
    return m.group(1) if m else "no result"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    while busy_with_the_trial():
        time.sleep(120)
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    save()
    try:
        jobs.wait_for_gpu()
        try:
            studio.api("/engine/unload", "POST")
        except OSError:
            pass
        time.sleep(20)
        if "stayout" not in r or not STAYOUT.exists():
            log = jobs.run([paths.PY, "-u", "scripts/mind_stayout.py", "--extra-lora", str(K7), "--night-lora",
                          str(paths.NIGHT)], OUT / "stayout.log")
            r["stayout"] = [x for x in log.splitlines() if x.startswith("[stay-out]")][-1:]
            save()
        if "own_words" not in r:
            log = jobs.run([paths.PY, "-u", "scripts/own_words.py", *TURNS], OUT / "own-words.log")
            r["own_words"] = [x for x in log.splitlines() if x.startswith("[own-words]")]
            save()
        gguf = paths.PRACTICE / NAME / "peft" / "lora-0.gguf"
        if "train" not in r or not gguf.exists():   # stopped part way: run again, it goes on from its last save
            t0 = dt.datetime.now()
            log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *[f"{t}-own" for t in TURNS],
                          "--name", NAME, "--per-case", "1", "--epochs", "1", "--stay-out", str(STAYOUT)],
                         OUT / "train.log")
            r["train"] = {"skipped": measure.skipped(log), "minutes": round((dt.datetime.now() - t0).seconds / 60),
                          "said": [x for x in log.splitlines() if x.startswith("[practice]")][:4]}
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
        else:
            if "mind" not in r:
                r["mind"] = {"k8_on": mind_replay("k8-on", gguf)}
                save()
            if "measure" not in r:
                r["measure"] = measure.measure(f"k8-{NAME}", gguf, paths.NIGHT)
                save()
            if "exam" not in r:
                r["exam"] = measure.exam(NAME, gguf)
                save()
            if "capabilities" not in r:
                out = jobs.run([paths.PY, "-u", "scripts/exam.py", "capabilities", "--name", NAME, "--extra-lora",
                              str(gguf), "--night-lora", str(paths.NIGHT)], OUT / "exam-capabilities.log")
                m = re.search(r"\[exam\] capabilities: (\d+/\d+)", out)
                r["capabilities"] = m.group(1) if m else "no result"
                save()
            ok, said = measure.better(r["measure"], K7_SCORES)
            r["verdict"] = {"gate_vs_k7": ok, "said": said, "k7": K7_SCORES}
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
