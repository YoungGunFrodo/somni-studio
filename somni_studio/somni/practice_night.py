"""Practice and the skill pool in the night's training. """
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .night import mark


# ---------------------------------------------------------------- practice: the day's requests, tried again
PRACTICE_NIGHTS = 7                 # this night's practice and the 6 before it are trained (behaviour rehearsed)


PRACTICE_MAX = 400                  # examples a night, at most (newest nights first)


PRACTICE_TIMEOUT_S = 3600


def practice_on() -> bool:
    """somni.practice_nights in the user's studio settings (off until the chat replay shows practice helps)."""
    try:
        from ..settings import load_settings, settings_path
        return bool(load_settings(settings_path()).somni.practice_nights)
    except Exception:                        # no settings: no practice
        return False


def practice_tonight(home: str, run=None) -> bool:
    """Before the sleep loads anything: scripts/nightly_practice.py tries the day's requests in a copy of the house
    and writes what the wins teach to <home>/practice/night-<date>.json. Its own process (its own model server),
    so a failure there never touches the sleep; True when it wrote tonight's examples."""
    import subprocess
    studio = Path(__file__).resolve().parents[2]
    mark(phase="practice", state="start")
    run = run or subprocess.run
    try:
        done = run([sys.executable, "-u", str(studio / "scripts" / "nightly_practice.py"), "--home", home],
                   cwd=str(studio), capture_output=True, text=True, encoding="utf-8", errors="replace",
                   timeout=PRACTICE_TIMEOUT_S, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        said = [ln for ln in (done.stdout or "").splitlines() if ln.startswith("[practice]")]
        mark(phase="practice", state="end", ok=done.returncode == 0, said=said[-6:])
        return done.returncode == 0
    except Exception as exc:                 # no practice tonight; the sleep goes on
        mark(phase="practice", state="failed", reason=f"{type(exc).__name__}: {exc}")
        return False


def skills_tonight(home: str, run=None) -> bool:
    """Before the sleep loads anything: the lessons the teacher wrote for new tools (teacher/workshop.py) are run in
    the practice house and join the skill pool (scripts/skill_pool.py nightly). Its own process; a failure there
    never touches the sleep."""
    import subprocess
    studio = Path(__file__).resolve().parents[2]
    mark(phase="skills", state="start")
    run = run or subprocess.run
    try:
        done = run([sys.executable, "-u", str(studio / "scripts" / "skill_pool.py"), "nightly", "--home", home],
                   cwd=str(studio), capture_output=True, text=True, encoding="utf-8", errors="replace",
                   timeout=PRACTICE_TIMEOUT_S, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        said = [ln for ln in (done.stdout or "").splitlines() if ln.startswith(("[skills]", "[teach]", "[tries]"))]
        mark(phase="skills", state="end", ok=done.returncode == 0, said=said[-6:])
        return done.returncode == 0
    except Exception as exc:                 # no new skills tonight; the sleep goes on
        mark(phase="skills", state="failed", reason=f"{type(exc).__name__}: {exc}")
        return False


def practice_examples(home: str, example=None) -> list:
    """The examples of this night's practice and the nights before (newest first, at most PRACTICE_MAX), as
    TrainingExamples. Each is a whole prompt already (the instructions and tools: thousands of tokens), so it is
    `formatted`: the trainer uses it as it is and never cuts it."""
    if example is None:
        from sleepai.models.base import TrainingExample as example
    files = sorted((Path(home) / "practice").glob("night-*.json"), reverse=True)[:PRACTICE_NIGHTS]
    out = []
    for f in files:
        try:
            rows = json.loads(f.read_text(encoding="utf-8")).get("examples") or []
        except (OSError, ValueError):
            continue
        for r in rows:
            if len(out) >= PRACTICE_MAX:
                return out
            if r.get("q") and r.get("a"):
                out.append(example(r["q"], r["a"], 1.0, "practice", "skill:practice", formatted=True))
    if skills_on():
        # Taught skills (skill_pool.py): the new ones' next examples, older ones replayed, in the same night's expert.
        # Their cursors move when the night's candidate passed (hooks.StudioHooks.after_sleep).
        from .skill_pool import tonight
        SKILLS_TONIGHT.clear()
        for r in tonight(home):
            if r.get("q") and r.get("a"):
                out.append(example(r["q"], r["a"], 1.0, "skill", "skill:taught", formatted=True))
                SKILLS_TONIGHT.append(r)
    return out


SKILLS_TONIGHT: list[dict] = []          # the skill pool's examples in tonight's training (practice_examples)


def skills_on() -> bool:
    """somni.skills_in_sleep in the user's studio settings (off until the night's adapter alone is measured as good
    as the standing one with it: skill_pool.py)."""
    try:
        from ..settings import load_settings, settings_path
        return bool(load_settings(settings_path()).somni.skills_in_sleep)
    except Exception:                        # no settings: as before
        return False


