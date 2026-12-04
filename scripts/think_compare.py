"""Thinking before each tool step, on trial (2026-12-04; the user: "test thinking mode after the sleep").

The live Somni (Qwen3.5-9B + the q9-k7 adapter) took the eight tests the switch was judged on with thinking off
(scripts/swap_9b.py, 2026-12-04 00:17-01:13; total 236/273, about 56 minutes). This runs the same eight with
SOMNI_THINKING=1 (engine/llama.thinking: Qwen3.5 thinks up to 1,024 tokens before each tool step; checks and plain
completions do not), timing each, so both the score and the wait are compared.

Rule, written before any result: thinking becomes Somni's way for problems if its total is at least 3 higher (more
than one exam's run-to-run noise) and no test falls more than 3; its cost is reported as minutes per test against
the minutes without it. Results: data/home/teach/think-9b/results.json. Resumable; pauses for games (lab/jobs).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/think_compare.py          (detached)
"""
from __future__ import annotations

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

from somni_studio.lab import jobs, paths  # noqa: E402

os.environ["SOMNI_THINKING"] = "1"                      # every step below runs its own llama-server, thinking

NAME = "q9-k7-think"
OUT = paths.TEACH / "think-9b"
RESULTS = OUT / "results.json"
BASE = str(sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots")
                  .iterdir())[-1])
LORA = STUDIO / "data" / "models" / "gguf" / "loras" / "teach-q9-k7.gguf"
EXAMS = ("lights", "reminders", "capabilities", "multistep")
# Without thinking (scripts/swap_9b.py results and its logs' times, 2026-12-04).
OFF = {"practice": 55, "set_b": 29, "set_c": 30, "replay": 17, "lights": 43, "reminders": 28, "capabilities": 11,
       "multistep": 23}
OFF_MINUTES = {"practice": 10, "set_b": 6, "set_c": 6, "replay": 4, "lights": 10, "reminders": 7, "capabilities": 4,
               "multistep": 9}


def num(s: str) -> int | None:
    m = re.match(r"(\d+)/", s or "")
    return int(m.group(1)) if m else None


def verdict(got: dict) -> dict:
    scores = {k: num(v["score"]) for k, v in got.items()}
    if any(scores.get(k) is None for k in OFF):
        return {"adopt": None, "why": "not all tests ran"}
    total, off_total = sum(scores.values()), sum(OFF.values())
    worse = {k: OFF[k] - v for k, v in scores.items() if OFF[k] - v > 3}
    minutes = sum(v["minutes"] for v in got.values())
    return {"adopt": total >= off_total + 3 and not worse, "total": total, "off_total": off_total,
            "worse": worse, "minutes": round(minutes, 1), "off_minutes": sum(OFF_MINUTES.values())}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    r.pop("stopped", None)
    got = r.setdefault("thinking", {})
    lora = ["--extra-lora", str(LORA)]
    steps = [("practice", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--name", f"{NAME}-a"],
              r"greedy (\d+/\d+)"),
             ("set_b", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "b", "--name",
                        f"{NAME}-b"], r"greedy (\d+/\d+)"),
             ("set_c", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "c", "--name",
                        f"{NAME}-c"], r"greedy (\d+/\d+)"),
             ("replay", ["scripts/chat_replay.py", "--label", NAME], r"\[chat-replay\] \S+: (\d+/\d+)")]
    steps += [(e, ["scripts/exam.py", e, "--name", NAME], r"\[exam\] " + e + r": (\d+/\d+)") for e in EXAMS]
    try:
        for key, cmd, pattern in steps:
            if key in got:
                continue
            jobs.wait_for_gpu()
            t0 = time.time()
            log = jobs.run([paths.PY, "-u", *cmd, "--base", BASE, *lora], OUT / f"{key}.log")
            m = re.search(pattern, log)
            got[key] = {"score": m.group(1) if m else "no result", "minutes": round((time.time() - t0) / 60, 1)}
            save()
            print(f"[think] {key}: {got[key]['score']} in {got[key]['minutes']} min "
                  f"(off: {OFF[key]} in {OFF_MINUTES[key]} min)", flush=True)
        r["verdict"] = verdict(got)
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
