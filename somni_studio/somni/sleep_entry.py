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
        code = rebuild(args.home, home / REBUILD)
        if practice_night.own_skills_on():          # skills train on top of the rebuilt facts, as on any night
            practice_night.skills_after_sleep(args.home)
        return code
    prepare(args.home)
    result = run_night(args.home)
    print(f"sleep {result['sleep_no']}: {result['status']}, recommendation: {result.get('recommendation', '-')}",
          flush=True)
    if practice_night.own_skills_on():
        practice_night.skills_after_sleep(args.home)
    if result.get("report"):
        print(f"dream report: {result['report']}", flush=True)
    return 0


def prepare(home: str) -> None:
    """Before the night's model loads: tonight's practice and the teacher's new lessons, each in its own process."""
    if practice_night.practice_on() or practice_night.own_skills_on():
        # With only skills_from_practice on, the day's requests are practised for the skills adapter
        # (skills_night.py); their examples do not join the facts night (StudioHooks adds them only with
        # practice_nights on).
        # The skills loop practises the day's failures (checked from the log), with its own variations and the
        # keep-practising rounds (nightly_practice.failure_night); practice nights practise every request.
        practice_night.practice_tonight(home, failures=practice_night.own_skills_on()
                                        and not practice_night.practice_on())
    elif practice_night.wishes_waiting(home):
        # What Somni chose to try is tried even with practice nights off: it hears how it went (an experience);
        # nothing is trained from it then (StudioHooks adds practice examples only with practice_nights on).
        practice_night.practice_tonight(home, wishes_only=True)
    if practice_night.skills_on() and not os.environ.get("SOMNI_SKILLS_NO_TEACHING"):
        # SOMNI_SKILLS_NO_TEACHING: the pool as it is, no teaching (scripts/skills_sleep_trial.py's copy of the home
        # must not read or move the real home's teaching state)
        practice_night.skills_tonight(home)


def llamacpp_paths(home: str) -> dict:
    """The framework's llama.cpp training backend (models/backends.py) trains on and judges with exactly what wake
    runs: the same GGUF file and the same llama-server. Filled into the home's config.json before each night, so they
    cannot drift apart; only `llamacpp_trainer` (where the patched trainer was built) is set by hand. Nothing is
    filled when the trainer is not set up (that backend is then simply not available)."""
    path = Path(home) / "config.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    from ..engine import llama
    from ..lab.paths import BUNDLED_TRAINER, EXE
    from ..settings import STUDIO_ROOT, load_settings, settings_path
    want = {}
    if not cfg.get("llamacpp_trainer") or not Path(cfg["llamacpp_trainer"]).exists():
        bundled = BUNDLED_TRAINER / f"llama-finetune-lora{EXE}"          # setup.ps1 puts it there
        if not bundled.exists():
            return {}
        want["llamacpp_trainer"] = str(bundled)
    repo = load_settings(settings_path()).somni.repo_path
    want.update({"gguf_model": str(llama.base_gguf(Path(cfg["base_model"]), STUDIO_ROOT / "data" / "models" / "gguf",
                                                   repo)),
                 "llamacpp_server": str(llama.server_exe(repo))})
    if not cfg.get("llamacpp_device"):           # chosen once; set it by hand to override
        want["llamacpp_device"] = llama.pick_device(llama.list_devices(Path(want["llamacpp_server"])))
    if any(cfg.get(k) != v for k, v in want.items()):
        cfg.update(want)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    return want


def run_night(home: str, train_extra: bool = True, **sleep) -> dict:
    """One sleep of the framework, with Studio's hooks (somni/hooks.py)."""
    from sleepai.sleep.pipeline import run_sleep
    from sleepai.sleep.scheduler import today
    from sleepai.system import open_system
    llamacpp_paths(home)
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
    elif trainer is not None and hasattr(trainer, "rest_every_s"):
        # The llama.cpp (Vulkan) trainer: the same rests as the PyTorch one, and it waits while data/PAUSE exists
        # (the GPU watchdog makes it when the card runs hot; 2026-12-17, the card dropped out after 10 h nonstop).
        from .resumable import make_resumable
        from ..lab.jobs import PAUSE
        make_resumable(trainer)
        trainer.pause_file = PAUSE
        on.append("rests")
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
    if sleep_cfg is not None and hasattr(sleep_cfg, "split_details"):
        # One memory per detail (user's request 2026-12-07): sentence memories with several details were learned
        # 0-50% in the proof run; one canonical fact per detail was learned 98-100% and kept ten nights.
        sleep_cfg.split_details = True
        on.append("split-details")
    gates = getattr(getattr(system, "config", None), "gates", None)
    if gates is not None and hasattr(gates, "partial_adoption"):
        # User-approved 2026-12-07: keep a night that harmed nothing and retry only the memories it did not learn;
        # hold calibration and skill packs to the best an adopted night reached (minus 10 points).
        gates.partial_adoption = True
        gates.skill_floor_tolerance = 0.10
        on += ["partial-adoption", "skill-floor"]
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
    backend = (getattr(system, "training_backend", None) or ("",))[0]
    if backend:
        on.append(f"trainer-{backend}")      # which training backend this machine got (framework models/backends.py)
    # The llama.cpp self-test wraps a PyTorch student; the llama.cpp backend's student already answers that way.
    if home and backend != "llamacpp" and _llama_self_test():
        from .llama_judge import judge_pair
        from ..settings import load_settings, settings_path
        settings = load_settings(settings_path())
        system.judge_pair = lambda current, candidate: judge_pair(system, current, candidate, settings, Path(home))
        on.append("llama-self-test")
    mark(phase="setup", state="settings", on=on)
    return on


def _llama_self_test() -> bool:
    try:
        from ..settings import load_settings, settings_path
        return bool(getattr(load_settings(settings_path()).somni, "llama_self_test", False))
    except Exception:  # noqa: BLE001 - no Studio settings (tests): off
        return False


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
