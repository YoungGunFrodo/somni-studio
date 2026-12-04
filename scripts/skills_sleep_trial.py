"""Can the sleep learn the skills itself? One sleep with the skill pool, on a COPY of the home, then the night's
adapter alone measured against k7 (the design's open question, docs/design-2026-11-30.md: "Only if it is at least as
good does the standing adapter retire and the night adapter go on for tool turns").

Nothing of the real home changes: the home is copied in full to data/trial/home (a full copy, not links: the sleep
writes some files in place), the copy's own paths are rewritten to point at itself, and the sleep runs on the copy
with a copy of Studio's settings in which somni.skills_in_sleep is on. The nightly teaching is left out
(SOMNI_SKILLS_NO_TEACHING): it reads and moves the real home's teaching state; the pool is trained as it is (k7's
teaching, the self-practice turns, what the teacher added).

  1. copy the home (about 9 GB) unless the copy is there; settings copy with skills_in_sleep on;
  2. sleeps on the copy, one a night in Somni's own night window, until the pool has been trained once (about 5 at
     400 examples a night; skill_pool.py), each through teach_night.run (a game pauses it, and it goes on); a
     candidate that passed its gates is adopted on the copy, as the user would at the morning review, so the next
     night builds on it;
  3. the last adopted checkpoint's experts exported for llama.cpp;
  4. measured as Studio would run it if the standing adapter retired: the night's experts on for every request, no
     k7 (practice, set B, the blind set C twice, the chat replay twice, the skill gates; then both skill exams);
  5. compared with k7 + the routed night (overnight2's numbers; the exams from after_k7c) by teach_night.better.

Results: data/trial/results.json. Takes a night of GPU time (a sleep is hours). Adopts nothing.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/skills_sleep_trial.py        (launch detached)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths, studio  # noqa: E402


TRIAL = STUDIO / "data" / "trial"
HOME = STUDIO / "data" / "home"
COPY = TRIAL / "home"
SETTINGS = TRIAL / "studio.json"
RESULTS = TRIAL / "results.json"
SKIP = shutil.ignore_patterns("llama-server.log*", "*.tmp")


def repoint(value, old: str, new: str):
    """Every string in a JSON value that names the real home, made to name the copy."""
    if isinstance(value, str):
        return new + value[len(old):] if value.lower().startswith(old.lower()) else value
    if isinstance(value, list):
        return [repoint(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: repoint(v, old, new) for k, v in value.items()}
    return value


def make_copy(home: Path = HOME, copy: Path = COPY) -> list[str]:
    """The home copied, its config and checkpoint registry pointed at the copy. Returns the files changed."""
    if not (copy / "config.json").exists():
        if copy.exists():
            shutil.rmtree(copy)                       # a copy that did not finish
        shutil.copytree(home, copy, ignore=SKIP)
    changed = []
    for f in [copy / "config.json", copy / "checkpoints" / "registry.json"]:
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        new = repoint(data, str(home), str(copy))
        if new != data:
            f.write_text(json.dumps(new, indent=1), encoding="utf-8")
            changed.append(str(f))
    leftover = [str(f) for f in [copy / "config.json", copy / "checkpoints" / "registry.json"]
                if f.exists() and str(home).lower().replace("\\", "\\\\") in f.read_text(encoding="utf-8").lower()]
    if leftover:
        raise RuntimeError(f"the copy still names the real home in {leftover}: not sleeping on it")
    return changed


def trial_settings() -> None:
    data = json.loads((STUDIO / "studio.json").read_text(encoding="utf-8"))
    data.setdefault("somni", {})["skills_in_sleep"] = True
    data["somni"]["home"] = str(COPY)
    SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")


MAX_SLEEPS = 8                   # the seeded pool (about 1,800 examples) needs about 5 at 400 a night
MAX_ATTEMPTS = 12


def pool_left(home: Path) -> int:
    """Skill examples no sleep on the copy has trained yet."""
    from somni_studio.somni import skill_pool
    return sum(len(s["examples"]) - s["taken"] for s in skill_pool.skills(home))


def studio_unloaded(timeout_s: float = 180, api=None, sleep=None) -> bool:
    """Studio's model off the card before a sleep or a practice engine starts. The unload call returns at once, and a
    load already under way finishes first (2026-12-02 03:30: a reload then an unload, and the sleep started beside the
    loaded model and ran out of VRAM at step 0), so wait until Studio says it is unloaded."""
    import time
    api, sleep = api or studio.api, sleep or time.sleep
    try:
        api("/engine/unload", "POST")
    except OSError:
        return True                                   # no Studio running: nothing on the card
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            if api("/engine").get("state") == "unloaded":
                return True
        except OSError:
            return True
        sleep(5)
    return False


def in_night(hour: int | None = None) -> bool:
    """Somni's own night (config sleep.nightly_start_hour .. nightly_end_hour), with two hours left at least."""
    import time
    cfg = json.loads((COPY / "config.json").read_text(encoding="utf-8")).get("sleep", {})
    start, end = int(cfg.get("nightly_start_hour", 1)), int(cfg.get("nightly_end_hour", 7))
    hour = time.localtime().tm_hour if hour is None else hour
    return start <= hour < max(start + 1, end - 2)


def wait_for_night() -> None:
    """Sleeps start in Somni's own night, with two hours left at least: the day is the user's, and their model."""
    import time
    while not in_night():
        time.sleep(300)


def adopt_on_copy(cid: str) -> str:
    """On the copy only, as the user would at the morning review, so the next sleep builds on it: a candidate that
    passed its gates is adopted; one that did not is left (its status says why)."""
    from somni_studio.somni.home import HomePaths
    from somni_studio.somni import sleep_runner
    reg = json.loads((COPY / "checkpoints" / "registry.json").read_text(encoding="utf-8"))
    status = reg.get("candidates", {}).get(cid, {}).get("status", "?")
    if status != "awaiting review":
        return f"not adopted: {status}"
    sleep_runner.approve(HomePaths(COPY), cid)
    return "adopted on the copy"


def practice_now() -> str:
    """The practice set (59) with the copy's active adapter alone, on for every request: about 5 minutes."""
    try:
        studio_unloaded()                             # the card for the practice engine; Studio's model after
        from somni_studio.engine import llama
        reg = json.loads((COPY / "checkpoints" / "registry.json").read_text(encoding="utf-8"))
        base = json.loads((COPY / "config.json").read_text(encoding="utf-8"))["base_model"]
        ggufs = llama.lora_ggufs(COPY / "checkpoints" / reg["active"] / "adapter", Path(base), TRIAL / "gguf",
                                 STUDIO.parent / "sleep-learning-ai")
        out = jobs.run([paths.PY, "-u", "scripts/practice.py", "collect", "--coach", "--tries", "1", "--name",
                      f"trial-{reg['active']}", "--extra-lora", *[str(g) for g in ggufs]],
                     TRIAL / f"practice-{reg['active']}.log")
        m = re.search(r"greedy (\d+/\d+)", out)
        return m.group(1) if m else "no result"
    except Exception as exc:                       # the curve is a nicety; the trial goes on
        return f"{type(exc).__name__}: {exc}"[:200]
    finally:
        studio.reload_engine()


def new_checkpoint(before: set[str]) -> Path | None:
    made = sorted(p for p in (COPY / "checkpoints").glob("ckpt-*") if p.name not in before and (p / "adapter").exists())
    return made[-1] / "adapter" if made else None


def main() -> int:
    import argparse
    import subprocess
    import time
    a = argparse.ArgumentParser()
    a.add_argument("--wait-pid", type=int, default=0, help="start when this process (e.g. after_k7c) has ended")
    args = a.parse_args()
    while args.wait_pid and str(args.wait_pid) in subprocess.run(["tasklist", "/FI", f"PID eq {args.wait_pid}"],
                                                                  capture_output=True, text=True).stdout:
        time.sleep(120)
    TRIAL.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    try:
        if "copy" not in r:
            r["copy"] = {"changed": make_copy()}
            save()
        trial_settings()
        while pool_left(COPY) and len(r.setdefault("sleeps", [])) < MAX_SLEEPS and r.get("attempts", 0) < MAX_ATTEMPTS:
            wait_for_night()
            jobs.wait_for_gpu()
            studio_unloaded()
            r["attempts"] = r.get("attempts", 0) + 1
            before = {p.name for p in (COPY / "checkpoints").glob("ckpt-*")}
            env_before = dict(os.environ)
            os.environ.update({"SOMNI_STUDIO_CONFIG": str(SETTINGS), "SOMNI_SKILLS_NO_TEACHING": "1",
                               "PYTHONPATH": os.pathsep.join([str(STUDIO / "framework"), str(STUDIO)]),
                               "SOMNI_TOOLS": str(STUDIO.parent / "sleep-learning-ai" / "tools")})
            try:
                log = jobs.run([paths.PY, "-u", "-m", "somni_studio.somni.sleep_entry", "--home", str(COPY)],
                             TRIAL / f"sleep-attempt-{r['attempts']}.log", max_wait_hours=8.0,
                             cwd=STUDIO / "framework")
            finally:
                os.environ.clear()
                os.environ.update(env_before)
            ckpt = new_checkpoint(before)
            night = {"at": dt.datetime.now().isoformat(timespec="minutes"), "checkpoint": ckpt.parent.name if ckpt else None,
                     "left": pool_left(COPY), "said": [x for x in log.splitlines() if "skills-taken" in x or "gate" in x.lower()][-6:]}
            if ckpt is not None:
                night["status"] = adopt_on_copy(ckpt.parent.name)
                night["practice_alone"] = practice_now()   # the learning curve, night by night (k7: 55/59)
                r["sleeps"].append(night)
            else:
                night["log"] = f"sleep-attempt-{r['attempts']}.log"
                r.setdefault("failed_sleeps", []).append(night)
                if not in_night():                  # the day is the user's: Studio's model back once the night is
                    studio.reload_engine()              # over (2026-12-02: reloaded between two attempts at 03:30, the
                    #                                 next sleep started beside it and ran out of VRAM at step 0)
            save()
        active = json.loads((COPY / "checkpoints" / "registry.json").read_text(encoding="utf-8"))["active"]
        if not r.get("sleeps"):
            r["verdict"] = "no trial sleep made a checkpoint (see data/trial/sleep-*.log)"
            save()
            return 1
        ckpt = COPY / "checkpoints" / active / "adapter"
        if "alone" not in r:                        # measured in the night too
            wait_for_night()
            jobs.wait_for_gpu()
        from somni_studio.engine import llama
        base = json.loads((COPY / "config.json").read_text(encoding="utf-8"))["base_model"]
        night = llama.lora_ggufs(ckpt, Path(base), TRIAL / "gguf", STUDIO.parent / "sleep-learning-ai")
        r["night_ggufs"] = [str(p) for p in night]
        if "alone" not in r:
            r["alone"] = measure.measure("trial-night-alone", night, None)
            save()
        if "exams" not in r:
            said = []
            for skill in ("lights", "reminders", "capabilities"):
                out = jobs.run([paths.PY, "-u", "scripts/exam.py", skill, "--name", "trial-night-alone", "--extra-lora",
                              *[str(p) for p in night]], TRIAL / f"exam-{skill}.log")
                m = re.search(r"\[exam\] " + skill + r": (\d+/\d+)", out)
                said.append(f"{skill} {m.group(1) if m else 'no result'}")
            r["exams"] = ", ".join(said)
            save()
        k7 = json.loads((paths.TEACH / "overnight2" / "results.json").read_text(encoding="utf-8")).get("k7")
        if k7:
            ok, said = measure.better(r["alone"], k7)
            r["verdict"] = (f"the night alone {'is at least as good as' if ok else 'is not as good as'} k7 + the routed "
                            f"night ({said}); exams: night alone {r['exams']}; k7 (after_k7c) "
                            f"{json.loads((paths.TEACH / 'after-k7c' / 'results.json').read_text(encoding='utf-8')).get('exam_k7', '?') if (paths.TEACH / 'after-k7c' / 'results.json').exists() else '?'}")
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (TRIAL / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    studio.reload_engine()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
