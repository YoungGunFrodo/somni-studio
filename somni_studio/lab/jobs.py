"""GPU steps that give way to a game and to a PC short of memory, and resume."""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import time
from pathlib import Path

from .paths import STUDIO

def log(msg: str) -> None:
    print(f"[teach-night {dt.datetime.now():%H:%M}] {msg}", flush=True)

# ------------------------------------------------------------------------------------------------ 3-5
class GameOn(RuntimeError):
    """Someone else (a game) needs the graphics card: tonight's GPU work stops (the user's rule)."""

_monitor = None

def game_running(samples: int = 10) -> str | None:
    """The program using the GPU heavily for most of ~30 s, other than Somni's own (Studio's guard settings), or
    None."""
    global _monitor
    from somni_studio.gpu_watch import GpuMonitor
    from somni_studio.settings import load_settings, settings_path
    g = load_settings(settings_path()).gpu
    ignore = {n.strip().lower() for n in g.ignore.split(",")} | {"llama-server.exe", "python.exe", "dwm.exe"}
    _monitor = _monitor or GpuMonitor()
    if not _monitor.available:
        return None
    seen: dict[str, int] = {}
    for _ in range(samples):
        for u in _monitor.sample():
            if u.percent >= g.busy_percent and u.name.lower() not in ignore:
                seen[u.name] = seen.get(u.name, 0) + 1
        time.sleep(3)
    busy = [n for n, k in seen.items() if k >= samples * 0.7]
    return busy[0] if busy else None

def wait_for_gpu(max_hours: float = 6.0) -> None:
    end = time.time() + max_hours * 3600
    while (who := game_running()) is not None:
        if time.time() > end:
            raise GameOn(f"{who} kept the graphics card all night")
        log(f"{who} is using the graphics card; waiting")
        time.sleep(600)

def run(cmd: list[str], logfile: Path, max_wait_hours: float = 6.0, cwd: Path | None = None) -> str:
    """A step on the graphics card. If a game starts (checked every couple of minutes) the step is stopped, and once
    the card is free again it runs again: training goes on from its last save (somni/resumable.py), a measurement
    starts over. GameOn only if the card stays busy for max_wait_hours (the user, 2026-11-30: "lets try to make stuff
    that can pause and resume")."""
    from somni_studio.somni.resumable import wait_for_ram
    mode, memory_stops = "w", 0
    while True:
        wait_for_ram(log=lambda m, **_: log(m))     # not into a PC already short of memory (the user, 2026-12-01)
        with open(logfile, mode, encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=cwd or STUDIO, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            who = None
            while proc.poll() is None:
                time.sleep(90)
                who = game_running(samples=10) if proc.poll() is None else None
                if who:
                    proc.kill()
                    proc.wait()
                    break
        if not who:
            text = logfile.read_text(encoding="utf-8", errors="replace")
            stopped = text.count("ResumableStop: PC stayed low on memory")
            if stopped > memory_stops and stopped <= 3 and "[resumable] asked to stop" not in text:
                memory_stops = stopped           # this run stopped for memory (the log keeps earlier runs' lines)
                log("training stopped for memory with its progress saved: going on when there is room")
                mode = "a"
                continue                        # wait_for_ram, then it resumes from its save
            return text
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(f"\n[paused] {who} started using the graphics card at {time.strftime('%H:%M')}; "
                    "going on when it is free\n")
        log(f"{who} started using the graphics card: paused")
        wait_for_gpu(max_wait_hours)            # GameOn if it stays busy
        log("the graphics card is free: going on")
        mode = "a"

def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return str(pid) in out
