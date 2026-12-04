"""Taught skills into the sleep's skill pool (somni_studio/somni/skill_pool.py).

    add      a turns file of teach.py / practice.py as one skill:
             python scripts/skill_pool.py add --name lights --turns teach-lights2
    nightly  before a sleep (sleep_entry, with somni.skills_in_sleep on): every lesson file the teacher wrote
             (<home>/teacher/lessons/*.json, teacher/workshop.py) that is not a skill yet is run in the practice
             house (teach.py --tries: only lessons that reach their goal are kept) and added.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/skill_pool.py nightly --home data/home
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "scripts"), str(STUDIO)]

PRACTICE = STUDIO / "data" / "sim" / "practice"


def examples_of(turns_name: str, per_case: int = 1) -> list[dict]:
    import practice

    from somni_studio.somni.home import HomePaths, base_model
    turns = json.loads((PRACTICE / f"turns-{turns_name}.json").read_text(encoding="utf-8"))
    from somni_studio.engine.llama import tokenizer
    tok = tokenizer(base_model(HomePaths(STUDIO / "data" / "home")))
    made, _kinds = practice.practice_examples(turns, tok, per_case)
    return made


def add(home: Path, name: str, turns_name: str) -> int:
    from somni_studio.somni import skill_pool
    made = examples_of(turns_name)
    skill_pool.add(home, name, made)
    print(f"[skills] {name}: {len(made)} examples from turns-{turns_name}", flush=True)
    return len(made)


def from_real_turns(home: Path) -> Path | None:
    """The day's real requests (what Somni did, what the user said next, what the house showed after) go to the
    teacher, who writes lessons for what went wrong (teach_night.review / ask_claude); None when there were no new
    requests, so the teacher is not asked for nothing."""
    import datetime as dt

    from somni_studio.lab import paths as tn_paths
    from somni_studio.lab import teacher as tn
    s = tn.state()
    turns = tn.day_turns(home, s.get("since", ""))
    if not turns:
        print("[skills] no new real requests since the last review", flush=True)
        return None
    rows = tn.ask_claude(tn.review(home, s))
    f = tn_paths.TEACH / f"lessons-{dt.date.today():%Y%m%d}.json"
    f.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    s["since"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    tn.save_state(s)
    print(f"[skills] the teacher wrote {len(rows)} lessons from {len(turns)} real requests -> {f.name}", flush=True)
    return f


def nightly(home: Path) -> int:
    from somni_studio.somni import skill_pool
    have = {s["name"] for s in skill_pool.skills(home)}
    try:
        real = from_real_turns(home)
    except Exception as exc:                       # no teacher tonight: the taught tools' lessons still run
        print(f"[skills] the teacher could not review the day: {exc}", flush=True)
        real = None
    # The inbox too: what self-practice could not do, judged and taught again by the teacher (scripts/answer_inbox.py,
    # its own process; it adds what it teaches to the pool itself).
    inbox = subprocess.run([sys.executable, "-u", str(STUDIO / "scripts" / "answer_inbox.py")], cwd=str(STUDIO),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(x for x in (inbox.stdout or "").splitlines() if x.startswith(("[inbox]", "[skills]")))
          or f"[skills] the inbox was not answered ({inbox.returncode})", flush=True)
    named = [(f"tool-{f.stem}", f) for f in sorted((home / "teacher" / "lessons").glob("*.json"))]
    if real is not None:
        named.append((f"real-{real.stem.split('-')[-1]}", real))
    for name, f in named:
        if name in have:
            continue
        run = subprocess.run([sys.executable, "-u", str(STUDIO / "scripts" / "teach.py"), "--name", name,
                              "--no-builtin", "--tries", "--lessons", str(f), "--taught-tools", str(home / "tools")],
                             cwd=str(STUDIO), capture_output=True, text=True, encoding="utf-8", errors="replace")
        said = [x for x in run.stdout.splitlines() if x.startswith(("[teach]", "[tries]"))]
        print("\n".join(said[-4:]), flush=True)
        if run.returncode != 0 or not (PRACTICE / f"turns-teach-{name}.json").exists():
            print(f"[skills] {name}: the lessons did not run ({run.returncode})", flush=True)
            continue
        add(home, name, f"teach-{name}")             # teach.py writes turns-teach-<name>.json
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--name", required=True)
    a.add_argument("--turns", required=True, help="the turns file's name: turns-<this>.json in data/sim/practice")
    a.add_argument("--home", default=str(STUDIO / "data" / "home"))
    n = sub.add_parser("nightly")
    n.add_argument("--home", default=str(STUDIO / "data" / "home"))
    args = p.parse_args()
    home = Path(args.home)
    return add(home, args.name, args.turns) and 0 if args.cmd == "add" else nightly(home)


if __name__ == "__main__":
    raise SystemExit(main())
