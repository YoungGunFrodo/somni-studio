"""A night of teaching: Claude writes lessons, they are done for real in the teacher's house, a new standing adapter
is trained on every lesson so far, and it replaces the current one only if it measures better.

The user (2026-11-28): be its teacher "for a few nights in order to get its learning started down the right path",
"start teaching it things you know it will need to know", and "it should also learn how to get better at
learning". One night:

1. A review: the day's real requests (what was asked, what Somni did and said, what the user said next), the
   lessons it already has, and the last nights' results (what was adopted, what each measure said).
2. Claude (`claude -p`, headless, no tools: it reads the review on stdin and answers with lesson JSON) writes new
   lessons: for what went wrong today, and for what a home assistant needs that no lesson covers yet. A lesson
   that repeats a practice or chat-replay request is refused (those are the test).
3. scripts/teach.py runs every lesson file through the real assistant in its house; only lessons that reach their
   goal are kept.
4. A candidate standing adapter is trained on all kept lessons (4-bit base, scripts/practice.py train).
5. Measured as Studio runs it (the active night's adapter routed): the practice set, the chat replay twice, and
   the skill gates. Adopted only if practice and the replay are not worse than the current adapter, one is better,
   and every skill gate holds; otherwise the current adapter stays. Each night's decision is logged and goes into
   the next night's review, so the teacher sees what helped.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/teach_night.py [--dry-run] [--no-claude]
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab.jobs import GameOn, log, run, wait_for_gpu  # noqa: E402
from somni_studio.lab.measure import better, measure, teach_summary  # noqa: E402
from somni_studio.lab.studio import adapters_now, api, reload_engine, set_standing  # noqa: E402
from somni_studio.lab.teacher import ask_claude, review, save_state, state  # noqa: E402
PY = sys.executable
TEACH = STUDIO / "data" / "home" / "teach"
PRACTICE = STUDIO / "data" / "sim" / "practice"
LORAS = STUDIO / "data" / "models" / "gguf" / "loras"
API = "http://127.0.0.1:8765/api"
CLAUDE = Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")








































def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="write the review and the lessons only")
    p.add_argument("--no-claude", action="store_true", help="no new lessons tonight: retrain on what there is")
    args = p.parse_args()
    import teach
    TEACH.mkdir(parents=True, exist_ok=True)
    s = state()
    tag = f"night-{dt.date.today():%Y%m%d}"
    while api("/sleep").get("state") not in ("idle", "done", "finished", None):
        log("Somni is asleep; waiting")
        time.sleep(300)
    if not args.no_claude:
        text = review(STUDIO / "data" / "home", s)
        (TEACH / f"{tag}-review.md").write_text(text, encoding="utf-8")
        rows = ask_claude(text)
        f = TEACH / f"lessons-{dt.date.today():%Y%m%d}.json"
        f.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        log(f"{len(rows)} lessons written by the teacher -> {f.name}; {len(teach.lessons_from(f))} parse")
    if args.dry_run:
        return 0
    wait_for_gpu()
    standing, night = adapters_now()
    files = [str(x) for x in sorted(TEACH.glob("lessons-*.json"))]
    out = run([PY, "-u", "scripts/teach.py", "--name", tag, "--tries", *(["--lessons", *files] if files else [])],
              TEACH / f"{tag}-teach.log")
    log(teach_summary(out))
    api("/engine/unload", "POST")
    try:
        cur = s.get("current") if s.get("current", {}).get("adapter") == str(standing) else None
        if cur is None:
            log(f"measuring the current adapter ({standing.name if standing else 'none'})")
            cur = {"adapter": str(standing), **measure(f"{tag}-current", standing, night)}
            s["current"] = cur
            save_state(s)
        # Full precision: at 4 bits the RX 6800 trained 2.4x slower (59 s a step against 25, 2026-11-28, k3); the few
        # examples too long for the card are skipped.
        out = run([PY, "-u", "scripts/practice.py", "train", "--turns", f"teach-{tag}", "--name", tag, "--per-case",
                   "1", "--epochs", "2"], TEACH / f"{tag}-train.log")
        made = re.search(r"adapter: (.+\.gguf)", out)
        if not made:
            raise RuntimeError("training made no adapter; see " + f"{tag}-train.log")
        cand = LORAS / f"teach-{tag}.gguf"
        shutil.copyfile(made.group(1).strip(), cand)
        new = measure(tag, cand, night)
        ok, why = better(new, cur)
        log(f"candidate {new}; current {cur}: {'ADOPTED' if ok else 'kept the current'} ({why})")
        s.setdefault("nights", []).append({"night": tag, "lessons": len(files), "candidate": new,
                                           "current": {k: cur.get(k) for k in ("practice", "set_b", "set_c", "replay",
                                                                               "skills")},
                                           "adopted": ok, "why": why})
        if ok:
            set_standing(cand)
            s["current"] = {"adapter": str(cand), **new}
        s["since"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        save_state(s)
    except GameOn as exc:
        log(f"stopped: {exc}; the lessons are kept and the next night trains them")
        return 3
    finally:
        reload_engine()
    return 0


if __name__ == "__main__":
    sys.exit(main())
