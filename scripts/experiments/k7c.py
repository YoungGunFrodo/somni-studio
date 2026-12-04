"""k7c (2026-11-30): k7 trained again exactly as before, with --chunked-attention. Do the long multi-step turns
fit now (k7 skipped 307 example uses of 2823+ tokens), and does keeping them move practice and the exams?
Measured as overnight2 measured k7; nothing is adopted.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/k7c.py      (launch detached)
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


OUT = paths.TEACH / "k7c"
RESULTS = OUT / "results.json"
NAME = "k7c"
TURNS = ["teach-k4", "teach-lights2", "teach-reminders"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    try:
        jobs.wait_for_gpu()
        try:
            studio.api("/engine/unload", "POST")
        except OSError:
            pass
        gguf = paths.PRACTICE / NAME / "peft" / "lora-0.gguf"
        if "train" not in r or not gguf.exists():   # stopped part way: run again, it goes on from its last save
            t0 = dt.datetime.now()
            log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *TURNS, "--name", NAME,
                          "--per-case", "1", "--epochs", "1", "--chunked-attention"], OUT / "train.log")
            r["train"] = {"skipped": measure.skipped(log), "minutes": round((dt.datetime.now() - t0).seconds / 60),
                          "resumed_at": [ln.split("resumed at step ")[1] for ln in log.splitlines()
                                         if "resumed at step " in ln]}
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
        else:
            if "measure" not in r:
                r["measure"] = measure.measure(f"k7c-{NAME}", gguf, paths.NIGHT)
                save()
            if "exam" not in r:
                r["exam"] = measure.exam(NAME, gguf)
                save()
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
