"""The test battery a standing adapter is judged on, with thinking on as live Studio runs (2026-12-08).

The eight tests every adoption was judged on (practice set A, held-out sets B and C, the chat replay, and the lights,
reminders, capabilities and multistep exams), plus any extra exams (the first sleep's: scripts/lessons/exams/
first_sleep.json), all with SOMNI_THINKING=1 and the given adapters in place of the home's standing ones. Resumable
(a test already scored is kept); waits while a game has the GPU (lab/jobs).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/battery.py --name k7-now --lora data/models/gguf/loras/teach-q9-k7.gguf
    ... --name fs-think --lora <fs.gguf>             (the new layer alone)
    ... --name k7+fs --lora <k7.gguf> <fs.gguf>      (both)
    ... --name base --lora                           (no adapter)

Results: data/home/teach/battery/<name>/results.json {test: {score, minutes}}.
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

from somni_studio.lab import jobs, paths  # noqa: E402

os.environ["SOMNI_THINKING"] = "1"                      # as live Studio (studio.json somni.thinking, since 12-05)

EXAMS = ("lights", "reminders", "capabilities", "multistep")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--lora", nargs="*", default=[], help="standing adapters for this run (none: the plain base)")
    p.add_argument("--only", nargs="*", default=[], help="only these tests")
    p.add_argument("--extra-exams", nargs="*", default=[], help="more exams (scripts/lessons/exams/<name>.json)")
    p.add_argument("--exam-home", default=None, help="the home the extra exams run in (the practice home)")
    p.add_argument("--base", default=None, help="the base model (default: lab.paths.base, the home's own)")
    a = p.parse_args()
    base = paths.base(a.base)
    out = paths.TEACH / "battery" / a.name
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.json"
    try:
        r = json.loads(results.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        results.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    r["lora"] = [str(Path(x).resolve()) for x in a.lora]
    r["base"] = base
    r.pop("stopped", None)
    got = r.setdefault("tests", {})
    lora = ["--extra-lora", *r["lora"]] if r["lora"] else ["--no-standing"]
    steps = [("practice", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--name", f"{a.name}-a"],
              r"greedy (\d+/\d+)"),
             ("set_b", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "b", "--name",
                        f"{a.name}-b"], r"greedy (\d+/\d+)"),
             ("set_c", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "c", "--name",
                        f"{a.name}-c"], r"greedy (\d+/\d+)"),
             ("replay", ["scripts/chat_replay.py", "--label", a.name], r"\[chat-replay\] \S+: (\d+/\d+)")]
    steps += [(e, ["scripts/exam.py", e, "--name", a.name], r"\[exam\] " + e + r": (\d+/\d+)") for e in EXAMS]
    home = ["--home", a.exam_home] if a.exam_home else []
    steps += [(e, ["scripts/exam.py", e, "--name", a.name, *home], r"\[exam\] " + e + r": (\d+/\d+)")
              for e in a.extra_exams]
    try:
        for key, cmd, pattern in steps:
            if key in got or (a.only and key not in a.only):
                continue
            jobs.wait_for_gpu()
            t0 = time.time()
            log = jobs.run([paths.PY, "-u", *cmd, "--base", base, *lora], out / f"{key}.log")
            m = re.search(pattern, log)
            got[key] = {"score": m.group(1) if m else "no result", "minutes": round((time.time() - t0) / 60, 1)}
            save()
            print(f"[battery] {a.name} {key}: {got[key]['score']} in {got[key]['minutes']} min", flush=True)
        r["total"] = sum(int(v["score"].split("/")[0]) for k, v in got.items()
                         if k not in a.extra_exams and re.match(r"\d+/", v["score"]))
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
