"""The teacher's answer to an inbox, into the skill pool: scripts/teach.py runs the lessons (the model's own move
checked against the teacher's at every step), and what it makes goes to the skill pool for sleep to take
(somni/skill_pool.py). Used for each answered inbox (data/home/teach/inbox/*.json, answered by
scripts/lessons/skills/answer_*_inbox.py).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/teach_inbox.py --name lights-inbox \
        --lessons scripts/lessons/skills/lights-inbox-20261201.json [--wait-pid <pid>]          (detached)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402


OUT = paths.TEACH / "inbox"


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return str(pid) in out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--lessons", required=True)
    p.add_argument("--wait-pid", type=int, default=0)
    args = p.parse_args()
    while args.wait_pid and alive(args.wait_pid):
        time.sleep(120)
    jobs.wait_for_gpu()
    OUT.mkdir(parents=True, exist_ok=True)
    log = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", args.name, "--no-builtin", "--tries",
                  "--lessons", str(Path(args.lessons).resolve())], OUT / f"teach-{args.name}.log")
    turns = paths.PRACTICE / f"turns-teach-{args.name}.json"
    r = {"said": [x for x in log.splitlines() if x.startswith(("[teach]", "[tries]"))][-4:], "turns": turns.exists()}
    if turns.exists():
        added = subprocess.run([paths.PY, "-u", "scripts/skill_pool.py", "add", "--name", args.name,
                                "--turns", f"teach-{args.name}"], cwd=STUDIO, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        r["pool"] = added.stdout.strip().splitlines()[-1:] or added.stderr.strip()[-300:]
    (OUT / f"teach-{args.name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
