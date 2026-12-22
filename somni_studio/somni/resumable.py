"""Training that can be stopped and picked up again, and that stays out of the way of the PC's memory (the user,
2026-11-30: "in the future lets try to make stuff that can pause and resume"; 2026-12-01: "you should always limit it
so that it doesnt hit this memory error").

The framework's ExpertTrainer does both itself since 2026-12-02 (framework/CHANGES.md 8): it saves every
`save_every_s` seconds as well as every 200 steps, stops cleanly (saved, ResumableStop) when its `stop_file` appears,
and pauses below `min_free_gb` of free RAM. `make_resumable` sets Studio's values on a trainer. Run the same command
again and it goes on from the saved step ("[train] resumed at step N/M").
"""
from __future__ import annotations

import os
import time
from pathlib import Path

EVERY_S = 300
# Memory (the user, 2026-12-01, after the PC ran short overnight with Chrome and other apps open: "you should always
# limit it so that it doesnt hit this memory error"). The framework pauses training below 3 GB free and lets it grow
# to 16 GB; at 3.7 GB free the PC was already short enough that background work was being killed. So: pause well
# before that, and keep training itself small (k7c used 1.4 GB).
MIN_FREE_GB = 5.0
RAM_LIMIT_GB = 6.0


REST = "1500:120"                 # every 25 min of training, the GPU rests 2 min


def rest_setting() -> tuple[float, float]:
    """SOMNI_TRAIN_REST "every_s:rest_s" ("0:0" or "0" = no rests); a bad value falls back to REST, said in the log."""
    raw = os.environ.get("SOMNI_TRAIN_REST", REST).strip()
    try:
        parts = [float(x) for x in raw.split(":")]
        if len(parts) == 1 and parts[0] == 0:
            return 0.0, 0.0
        every, rest = parts
        return max(0.0, every), max(0.0, rest)
    except ValueError:
        print(f"[resources] SOMNI_TRAIN_REST={raw!r} is not 'every_s:rest_s'; using {REST}", flush=True)
        every, rest = (float(x) for x in REST.split(":"))
        return every, rest


def make_resumable(trainer, stop_file: Path | None = None, every_s: float = EVERY_S,
                   min_free_gb: float = MIN_FREE_GB, ram_limit_gb: float = RAM_LIMIT_GB):
    """Studio's values on a framework ExpertTrainer (plain attributes; a trainer without them is left as it is)."""
    if hasattr(trainer, "save_every_s"):
        trainer.save_every_s = every_s
        trainer.stop_file = Path(stop_file) if stop_file else None
        trainer.min_free_gb = max(getattr(trainer, "min_free_gb", 0.0) or 0.0, min_free_gb)
        trainer.max_ram_gb = min(trainer.max_ram_gb or ram_limit_gb, ram_limit_gb)
    if hasattr(trainer, "rest_every_s"):
        # The card rests with no load now and then (2026-12-09: the PC hung after hours of nonstop training).
        # SOMNI_TRAIN_REST "every_s:rest_s"; "0:0" turns rests off.
        every, rest = rest_setting()
        trainer.rest_every_s, trainer.rest_s = every, rest
    return trainer


def free_ram_gb() -> float:
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def wait_for_ram(min_free_gb: float = MIN_FREE_GB, log=print, check_s: float = 60, sleep=time.sleep) -> float:
    """Before a step starts (a model load, a training run): wait until the PC has min_free_gb free, so the step does
    not push it into the shortage. Returns the seconds waited."""
    waited = 0.0
    if free_ram_gb() < min_free_gb:
        log(f"[memory] {free_ram_gb():.1f} GB free, waiting for {min_free_gb:.0f} GB", flush=True)
        while free_ram_gb() < min_free_gb:
            sleep(check_s)
            waited += check_s
        log(f"[memory] {free_ram_gb():.1f} GB free after {waited / 60:.0f} min: going on", flush=True)
    return waited
