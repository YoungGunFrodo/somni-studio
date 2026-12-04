"""Stop a long experiment process once it is only waiting, then give Studio its model back.

For a multi-night experiment (skills_sleep_trial.py waits all day for the next night) that a job queue resumes later:
it keeps its own results, so stopping it between nights loses nothing. "Working" means the experiment's own python
(--real-pid: below the venv launcher --pid) has a child that is not a console host (a sleep, a practice run, ...).

    python -u scripts/stop_when_idle.py --pid 8816 --real-pid 13680 [--idle-min 10] [--reload]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]


def processes() -> list[dict]:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name | ConvertTo-Json"],
                         capture_output=True, text=True).stdout
    rows = json.loads(out or "[]")
    return rows if isinstance(rows, list) else [rows]


def children(pid: int, rows: list[dict]) -> list[dict]:
    return [r for r in rows if int(r["ParentProcessId"]) == pid]


def descendants(pid: int, rows: list[dict]) -> list[int]:
    out, todo = [], [pid]
    while todo:
        for r in children(todo.pop(), rows):
            out.append(int(r["ProcessId"]))
            todo.append(int(r["ProcessId"]))
    return out


def working(real_pid: int, rows: list[dict]) -> bool:
    return any(str(r.get("Name", "")).lower() != "conhost.exe" for r in children(real_pid, rows))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--real-pid", type=int, required=True)
    p.add_argument("--idle-min", type=float, default=10)
    p.add_argument("--reload", action="store_true", help="then load Studio's model again")
    args = p.parse_args(argv)
    idle_since = None
    while True:
        rows = processes()
        if not any(int(r["ProcessId"]) == args.real_pid for r in rows):
            print(f"[stop] {args.real_pid} has ended by itself", flush=True)
            break
        if working(args.real_pid, rows):
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since >= args.idle_min * 60:
            for pid in [*descendants(args.pid, rows), args.pid]:
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            print(f"[stop] {args.pid} only waited for {args.idle_min} min: stopped", flush=True)
            break
        time.sleep(60)
    if args.reload:
        from somni_studio.lab import studio
        studio.reload_engine()
        print("[stop] Studio's model loaded again", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
