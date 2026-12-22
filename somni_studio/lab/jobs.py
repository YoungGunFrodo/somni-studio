"""GPU steps that give way to a game and to a PC short of memory, and resume."""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import time
from pathlib import Path

from .paths import STUDIO

# The user's pause (2026-12-08: "make sure everything you do is pausable in case i need the pc later"): while this file
# exists every GPU step stops (training keeps its last save) and waits, however long; deleting it lets them go on.
PAUSE = STUDIO / "data" / "PAUSE"


def paused() -> bool:
    return PAUSE.exists()


def log(msg: str) -> None:
    print(f"[teach-night {dt.datetime.now():%H:%M}] {msg}", flush=True)

# ------------------------------------------------------------------------------------------------ 3-5
class GameOn(RuntimeError):
    """Someone else (a game) needs the graphics card: tonight's GPU work stops (the user's rule)."""

_monitor = None

def own_tree(pid: int | None) -> set[int]:
    """A step and everything it started (its trainer, its model server): never "someone else" on the card."""
    if pid is None:
        return set()
    try:
        import psutil
        root = psutil.Process(pid)
        return {pid} | {k.pid for k in root.children(recursive=True)}
    except Exception:                               # noqa: BLE001 - ended meanwhile, or psutil missing
        return {pid}


def game_running(samples: int = 10, own: int | None = None) -> str | None:
    """The program using the GPU heavily for most of ~30 s, other than Somni's own (Studio's guard settings, and the
    step `own` with everything it started), or None. 2026-12-12: the Vulkan trainer, started by the step itself,
    was taken for a game and the step paused itself every two minutes."""
    global _monitor
    if paused():
        return "a pause (data/PAUSE)"
    from somni_studio.gpu_watch import GpuMonitor, needs_gpu
    from somni_studio.settings import load_settings, settings_path
    g = load_settings(settings_path()).gpu
    ignore = {n.strip().lower() for n in g.ignore.split(",")} | {"llama-server.exe", "python.exe", "dwm.exe"}
    _monitor = _monitor or GpuMonitor()
    if not _monitor.available:
        return None
    seen: dict[str, int] = {}
    for _ in range(samples):
        mine = own_tree(own)                        # each sample: the step may start its trainer meanwhile
        for u in _monitor.sample():
            if needs_gpu(u, g.busy_percent, g.busy_memory_gb) and u.name.lower() not in ignore and u.pid not in mine:
                seen[u.name] = seen.get(u.name, 0) + 1
        time.sleep(3)
    busy = [n for n, k in seen.items() if k >= samples * 0.7]
    return busy[0] if busy else None

def wait_for_gpu(max_hours: float = 6.0) -> None:
    end = time.time() + max_hours * 3600
    while (who := game_running()) is not None:
        if paused():                            # the user's pause never times out; checked every minute
            end = time.time() + max_hours * 3600
            log("paused (data/PAUSE): waiting until it is deleted")
            time.sleep(60)
            continue
        if time.time() > end:
            raise GameOn(f"{who} kept the graphics card all night")
        log(f"{who} is using the graphics card; waiting")
        time.sleep(600)

PAUSE_GRACE_S = 180     # a paused training step finishes and saves; then it is stopped anyway


def saves_on_stop(cmd: list[str]) -> bool:
    """Training saves and stops on its own when paused; other steps (exams, measurements) do not read the stop file."""
    text = " ".join(map(str, cmd))
    return ("practice.py" in text and " train" in text) or "sleep_entry" in text


def run(cmd: list[str], logfile: Path, max_wait_hours: float = 6.0, cwd: Path | None = None,
        mode: str = "w", graceful: bool | None = None, env: dict | None = None) -> str:
    """A step on the graphics card. If a game starts (checked every couple of minutes) the step is stopped, and once
    the card is free again it runs again: training goes on from its last save (somni/resumable.py), a measurement
    starts over. GameOn only if the card stays busy for max_wait_hours (the user, 2026-11-30: "lets try to make stuff
    that can pause and resume")."""
    from somni_studio.somni.resumable import wait_for_ram
    memory_stops = 0
    graceful = saves_on_stop(cmd) if graceful is None else graceful
    while True:
        wait_for_ram(log=lambda m, **_: log(m))     # not into a PC already short of memory (the user, 2026-12-01)
        start = logfile.stat().st_size if mode == "a" and logfile.exists() else 0
        with open(logfile, mode, encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, cwd=cwd or STUDIO, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "SOMNI_STOP_FILE": str(PAUSE),
                                         **(env or {})})
            who = None
            while proc.poll() is None:
                for _ in range(9):                  # a pause is seen within 10 s, a game within ~2 minutes
                    if proc.poll() is not None or paused():
                        break
                    time.sleep(10)
                who = game_running(samples=10, own=proc.pid) if proc.poll() is None else None
                if who:
                    if who.startswith("a pause") and graceful:
                        try:                        # training saves and stops on its own at its next step
                            proc.wait(timeout=PAUSE_GRACE_S)
                        except subprocess.TimeoutExpired:
                            pass
                    if proc.poll() is None:
                        kill_tree(proc)
                    break
        if proc.returncode == 0 and paused():
            # It ended by itself while the pause came: done if it was not a stop (a stop says so in its log).
            with open(logfile, encoding="utf-8", errors="replace") as f:
                f.seek(start)
                this = f.read()
            if "[resumable] asked to stop" not in this and "ResumableStop" not in this:
                return logfile.read_text(encoding="utf-8", errors="replace")
        if not who and paused():
            who = "a pause (data/PAUSE)"         # it stopped for the pause (training saved first): not done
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

def kill_tree(proc: subprocess.Popen) -> None:
    """The step and everything it started (a model server holding the card), even if the step itself already ended."""
    try:
        import psutil
        kids = psutil.Process(proc.pid).children(recursive=True)
    except Exception:                               # noqa: BLE001 - gone already, or psutil missing
        kids = []                                   # (2026-12-09: a battery's llama-server outlived its parent)
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    for kid in kids:                                # taskkill /T finds none once the parent is gone
        try:
            if kid.is_running():
                kid.kill()
        except Exception:                           # noqa: BLE001 - ended meanwhile
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return str(pid) in out
