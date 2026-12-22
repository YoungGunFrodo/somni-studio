"""The default first sleep (2026-12-08): the skills any user's Somni gets before its first night with them, no
personality. Built and measured here; nothing is installed in a home (a person decides that after seeing the report).

Steps (each kept in results.json once done, so a run that was stopped goes on where it stopped):
  1. lessons   make the practice home (no personal data) and the lessons (scripts/lessons/first_sleep/make_*.py), then
               play them through the real agent on the practice PC with the teacher's answers (teach.py --no-model:
               CPU, about two minutes for all of them)
  2. train     one standing adapter on them in the template's own format with thinking (practice.py train --format
               think), the general rehearsal set mixed in
  3. measure   the battery every adoption is judged on (thinking on, as live) plus the held-out first-sleep exam
               (scripts/lessons/exams/first_sleep.json, written by hand, its X- part blind), for: k7 alone (the live
               layer), the new layer alone, and both; and the plain base on the exam alone
  4. report    data/home/teach/first-sleep/report.md

Pausable: every GPU step runs through lab/jobs, which waits while data/PAUSE exists (training saves and stops within
~10 s, an exam step is re-run after) and while a game has the card. Delete data/PAUSE to go on.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/first_sleep.py [--after <pid>] [--max-examples 3000]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths  # noqa: E402

NAME = "fs-think"
OUT = paths.TEACH / "first-sleep"
RESULTS = OUT / "results.json"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"
LESSONS = STUDIO / "scripts" / "lessons" / "first_sleep"
AREAS = ("discipline", "situation", "troubleshoot", "research", "learning")
BASE = str(sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots")
                  .iterdir())[-1])
K7 = STUDIO / "data" / "models" / "gguf" / "loras" / "teach-q9-k7.gguf"
BATTERY = ("practice", "set_b", "set_c", "replay", "lights", "reminders", "capabilities", "multistep")


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def py(args: list[str], log: Path) -> str:
    """A CPU step (no card): run and keep its output."""
    p = subprocess.run([paths.PY, "-u", *args], cwd=STUDIO, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    log.write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed ({p.returncode}); see {log}")
    return p.stdout


def battery(name: str, loras: list[str], only: list[str] | None = None) -> dict:
    """The battery (it waits for the card and the pause itself, and keeps what it has scored)."""
    cmd = [paths.PY, "-u", "scripts/battery.py", "--name", name, "--lora", *loras,
           "--extra-exams", "first_sleep", "--exam-home", str(HOME)]
    if only:
        cmd += ["--only", *only]
    # Through jobs.run: a pause or a game stops it (with its model server) and runs it again once the card is free;
    # the battery keeps what it has scored, so only the unfinished test starts over.
    jobs.run(cmd, OUT / f"battery-{name}.log", cwd=STUDIO, mode="a")    # keeps an interrupted attempt's log
    try:
        return json.loads((paths.TEACH / "battery" / name / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def score(r: dict, key: str) -> int | None:
    s = (r.get("tests", {}).get(key) or {}).get("score", "")
    return int(s.split("/")[0]) if s[:1].isdigit() else None


def report(r: dict) -> str:
    runs = r.get("battery", {})
    cols = [k for k in ("k7", "fs", "k7+fs", "base") if k in runs]
    lines = ["# Default first sleep: results", "", f"Made {r.get('finished', '?')}. Nothing is installed: this is for "
             "the person to decide on.", ""]
    if "lessons" in r:
        lines += [f"Lessons: {r['lessons']}", ""]
    if "train" in r:
        lines += [f"Training: {r['train'].get('said_examples', '')} ({r['train'].get('minutes')} min; "
                  f"{r['train'].get('skipped')})", ""]
    lines += ["| test | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for key in (*BATTERY, "first_sleep"):
        cells = [(runs[c].get("tests", {}).get(key) or {}).get("score", "-") for c in cols]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    totals = [str(sum(score(runs[c], k) or 0 for k in BATTERY)) if all(score(runs[c], k) is not None
                                                                      for k in BATTERY) else "-" for c in cols]
    lines.append("| **battery total** | " + " | ".join(totals) + " |")
    lines += ["", "The first-sleep exam's per-family scores and its blind part are in each exam log "
              f"({paths.TEACH / 'battery'}/<name>/first_sleep.log)."]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--after", type=int, default=0, help="wait until this process (a GPU job) has ended")
    p.add_argument("--max-examples", type=int, default=3000)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    r.pop("stopped", None)
    save()
    gguf = paths.PRACTICE / NAME / "peft" / "lora-0.gguf"
    try:
        if a.after:
            print(f"[first-sleep] waiting for process {a.after} to end", flush=True)
            while alive(a.after):
                time.sleep(60)
        if "lessons" not in r:
            py(["scripts/practice_home.py"], OUT / "home.log")
            for area in AREAS:
                py([f"scripts/lessons/first_sleep/make_{area}.py"], OUT / f"make-{area}.log")
            said = py(["scripts/teach.py", "--no-builtin", "--no-model", "--home", str(HOME), "--name", "fs-all",
                       "--chunk", "400", "--lessons", *[str(LESSONS / f"{x}.json") for x in AREAS]],
                      OUT / "teach.log")
            r["lessons"] = [x for x in said.splitlines() if "reached their goal in" in x][-1][len("[teach] "):]
            save()
            print(f"[first-sleep] lessons: {r['lessons']}", flush=True)
        rest = paths.PRACTICE / NAME / "practice" / "continue.pt"      # training was finished early (FINISH)
        if "train" not in r or not gguf.exists() or rest.exists():
            if rest.exists() and "train" in r:
                # Its tests scored the early adapter: they are kept apart and run again on the finished one.
                stamp = dt.datetime.now().strftime("%m%d-%H%M")
                for key, name in (("fs", NAME), (f"k7+fs", f"k7+{NAME}")):
                    old = paths.TEACH / "battery" / name
                    if old.exists():
                        old.rename(old.with_name(f"{name}-early-{stamp}"))
                    r.setdefault("early", {})[key] = r.get("battery", {}).pop(key, None)
                print("[first-sleep] training was finished early: training the rest", flush=True)
            t0 = dt.datetime.now()
            log = ""
            for attempt in range(6):
                # A protective stop (the card wanted by another program, a pause) saves progress; the next run
                # goes on from that save once the card is free.
                jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", "teach-fs-all",
                                "--name", NAME, "--per-case", "1", "--epochs", "1", "--base", BASE,
                                "--format", "think", "--max-examples", str(a.max_examples)],
                               OUT / f"train-{attempt}.log")
                if gguf.exists() or "ResumableStop" not in log:
                    break
            r["train"] = {"skipped": measure.skipped(log),
                          "finished_early": "[resumable] asked to finish" in log,
                          "minutes": round((dt.datetime.now() - t0).total_seconds() / 60),
                          "said_examples": next((x for x in log.splitlines() if "cases solved; examples" in x), ""),
                          "said": [x for x in log.splitlines() if x.startswith("[resources]")][-8:]}
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
            return 0
        runs = r.setdefault("battery", {})
        for key, name, loras, only in (("k7", "k7-now", [str(K7)], None),
                                       ("fs", NAME, [str(gguf)], None),
                                       ("k7+fs", f"k7+{NAME}", [str(K7), str(gguf)], None),
                                       ("base", "base-9b", [], ["first_sleep"])):
            want = only or [*BATTERY, "first_sleep"]
            if all(score(runs.get(key, {}), k) is not None for k in want):
                continue
            runs[key] = battery(name, loras, only)
            save()
            print(f"[first-sleep] {key}: " + ", ".join(f"{k} {(runs[key].get('tests', {}).get(k) or {}).get('score')}"
                                                       for k in want), flush=True)
            if runs[key].get("stopped"):
                raise jobs.GameOn(runs[key]["stopped"])
        r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
        (OUT / "report.md").write_text(report(r), encoding="utf-8")
        print(f"[first-sleep] report: {OUT / 'report.md'}", flush=True)
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    save()
    print(json.dumps({k: v for k, v in r.items() if k != "battery"}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
