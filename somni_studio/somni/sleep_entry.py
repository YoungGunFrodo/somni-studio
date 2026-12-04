"""Somni's own sleep, narrated: python -m somni_studio.somni.sleep_entry --home <home>

Runs exactly `sleepai.cli sleep`, after wrapping the pipeline's stage functions so each stage
announces itself on stdout as a `[studio] {json}` line the studio turns into light:

    formation   episodes -> memories              (start / end with how many were formed)
    training    a new expert learns them          (+ Somni's own "[train] step a/b" lines)
    dreaming    it quizzes itself on what it learned: which memories, and right or wrong
    evaluation  the gates (tests) run

Nothing about the sleep changes: the wrappers only print and pass every argument and result
through. If Somni's internals ever differ, the sleep still runs, just without the narration.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

from . import night, practice_night
from .hooks import StudioHooks
from .night import mark


PARENT_CHECK_S = 5


def watch_parent(pid: int) -> None:
    """Exit when the studio is gone. On Windows a force-closed parent does not take its children with
    it; an orphaned sleep would keep training on the GPU while a new studio runs on the same home.
    Exiting mid-sleep is safe: nothing half-trained is ever adopted."""
    import threading
    import time

    import psutil

    def watch():
        while psutil.pid_exists(pid):
            time.sleep(PARENT_CHECK_S)
        os._exit(3)
    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", required=True)
    parser.add_argument("--parent", type=int, default=0, help="exit if this process (the studio) goes away")
    args = parser.parse_args(argv)
    if args.parent:
        watch_parent(args.parent)
    night.HOME = args.home
    home = Path(args.home)
    transfer = home / "TRANSFER"
    if transfer.exists():
        return relearn(args.home, transfer)
    if (home / REBUILD).exists():
        return rebuild(args.home, home / REBUILD)
    prepare(args.home)
    result = run_night(args.home)
    print(f"sleep {result['sleep_no']}: {result['status']}, recommendation: {result.get('recommendation', '-')}",
          flush=True)
    if result.get("report"):
        print(f"dream report: {result['report']}", flush=True)
    return 0


def prepare(home: str) -> None:
    """Before the night's model loads: tonight's practice and the teacher's new lessons, each in its own process."""
    if practice_night.practice_on():
        practice_night.practice_tonight(home)
    if practice_night.skills_on() and not os.environ.get("SOMNI_SKILLS_NO_TEACHING"):
        # SOMNI_SKILLS_NO_TEACHING: the pool as it is, no teaching (scripts/skills_sleep_trial.py's copy of the home
        # must not read or move the real home's teaching state)
        practice_night.skills_tonight(home)


def run_night(home: str, train_extra: bool = True, **sleep) -> dict:
    """One sleep of the framework, with Studio's hooks (somni/hooks.py)."""
    from sleepai.sleep.pipeline import run_sleep
    from sleepai.sleep.scheduler import today
    from sleepai.system import open_system
    system = open_system(home)
    system.hooks = StudioHooks(home, train_extra=train_extra)
    studio_settings(system, home)
    return run_sleep(system, day=today(), **sleep)


TRAINING_VRAM_FRACTION = 0.8     # of the card, at most (the framework's own default is 0.7)


def speakers_of(home: str):
    """speaker_of(episode) for the framework teacher: who the user was talking with, from mind/speakers.py's
    speakers.json (an episode not in it: the user)."""
    def speaker_of(episode):
        try:
            names = json.loads((Path(home) / "speakers.json").read_text(encoding="utf-8")).get("episodes", {})
        except (OSError, ValueError, AttributeError):
            return None
        return names.get(str(getattr(episode, "id", ""))) or None
    return speaker_of


def studio_settings(system, home: str | None = None) -> list[str]:
    """What Studio sets on the framework it runs, after opening it: plain settings, nothing wrapped. Each piece is
    named in one setup line of the night's log, so a night shows what was on. Returns those names."""
    on = []
    trainer = getattr(system, "trainer", None)
    if trainer is not None and getattr(trainer, "vram_fraction", 1.0) < TRAINING_VRAM_FRACTION:
        # Up to 80% of the card instead of 70%, still never more than what other programs leave free minus 1 GB:
        # ~9 MB of VRAM per token on a 4B model, and at 70% a 225-token step ran out (2026-11-22, RX 6800).
        trainer.vram_fraction = TRAINING_VRAM_FRACTION
        on.append("roomy-training")
    if trainer is not None and hasattr(trainer, "save_every_s"):
        from .resumable import make_resumable
        make_resumable(trainer)          # saved every few minutes, and out of the PC's way when RAM is short
        on.append("saves-often")
    sleep_cfg = getattr(getattr(system, "config", None), "sleep", None)
    if sleep_cfg is not None and hasattr(sleep_cfg, "dream_grading"):
        # Dreams graded as the gates grade them, misses trained as full sentences, a round undone if it made answers
        # worse, and questions that need two memories (2026-11-27/28). Dreaming itself stays as the home's config says
        # (off since 2026-11-28). Memories also practised two at a time (0/24 -> 24/24 on two-fact questions,
        # 2026-11-24), and lists and how-tos, looked up rather than trained, keep their reading as base-model
        # rehearsal (sleep 3: lookup-reading 65.6 -> 18.8 without it).
        sleep_cfg.dream_grading, sleep_cfg.dream_answers = "coverage", "sentences"
        sleep_cfg.dream_keep_rounds, sleep_cfg.dream_mixed = True, True
        sleep_cfg.mixed_practice, sleep_cfg.lookup_reading = 2, 3
        on += ["fair-dreams", "sentence-dreams", "kept-dreams", "mixed-dreams", "mixed-practice", "lookup-reading"]
    cache = getattr(system, "probe_cache", None)
    if cache is not None and hasattr(cache, "fair"):
        # Every probe one a model could pass with the memory in front of it (Studio's nights have been judged this way
        # since 2026-11-27: identity probes were 0 of 8 passable before).
        cache.fair = True
        cache.notify = lambda **details: mark(phase="evaluation", state="fair-probes", **details)
        on.append("fair-probes")
    teacher = getattr(system, "teacher", None)
    if teacher is not None and hasattr(teacher, "second_look"):
        # A second look at each real conversation, training questions in several styles, and what someone else said
        # filed under them (2026-11-22/30).
        teacher.second_look, teacher.pair_styles = True, True
        on += ["second-look", "styled-questions"]
        if home:
            teacher.speaker_of = speakers_of(home)
            on.append("per-person-memory")
    mark(phase="setup", state="settings", on=on)
    return on


REBUILD = "REBUILD"                 # this file in the home: the next sleep retrains every memory from the base model


def rebuild(home: str, marker: Path) -> int:
    """One sleep that retrains every memory from the base model, on the same model (unlike a brain transfer): used
    when the kind of adapter changes, e.g. from routed experts to plain ones that llama.cpp can run
    (docs/architecture-review-2026-11-24.md), so nothing learned stays in the old kind. The marker says why."""
    mark(phase="setup", state="rebuild", why=marker.read_text(encoding="utf-8").strip()[:200])
    result = run_night(home, train_extra=False, force_rebuild=True)
    print(f"sleep {result['sleep_no']}: {result['status']} (retrained every memory from the base model), "
          f"recommendation: {result.get('recommendation', '-')}", flush=True)
    if result["status"] != "paused for wake":
        marker.unlink(missing_ok=True)
    return 0


def relearn(home: str, marker: Path) -> int:
    """After a model switch: Somni's brain transfer. One sleep with a forced rebuild over the whole
    memory store, so the new model learns everything the old one knew (sleepai/transfer)."""
    mark(phase="setup", state="relearn", to=json.loads(marker.read_text(encoding="utf-8")).get("to"))
    result = run_night(home, train_extra=False, force_rebuild=True, full_store=True)
    print(f"sleep {result['sleep_no']}: {result['status']} (relearned the memory store for the new model), "
          f"recommendation: {result.get('recommendation', '-')}", flush=True)
    if result["status"] != "paused for wake":
        marker.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
