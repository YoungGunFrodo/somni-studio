"""Can each problem be solved? (2026-12-09) Plays every problem's reference solution ("ref", written with the
problem) through the real agent on the practice PC with no model (scripts/teach.py --no-model), and says which
problems' checks the reference does not meet: those are broken problems, not hard ones. References are only for
this: own practice never shows them and nothing trains on them.

    python scripts/lessons/problems/verify.py [--only id ...]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO), str(HERE.parent / "first_sleep")]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--files", nargs="*", default=[], help="problem files to check (default: this folder's)")
    a = p.parse_args()
    import common  # the first sleep's lookups: a tool is used only once a lookup has offered it
    files = [Path(f) for f in a.files] or \
        sorted(HERE.glob("*.json")) + [HERE / "long_holdout_refs.json.txt"]   # and the held-out long exam's
    rows = [r for f in files if f.exists() for r in json.loads(f.read_text(encoding="utf-8"))
            if r.get("ref") and (not a.only or r["id"] in a.only)]
    rng = random.Random(7)
    lessons = []
    for r in rows:
        x = {k: v for k, v in r.items() if k != "ref"}
        steps = []
        for st in r["ref"]:                       # a lookup right before each tool, so it is surely offered
            name = st.get("call") if isinstance(st, dict) else None
            if name and name != "find_tools" and name not in common.always_offered():
                need = next((n for n in common.NEEDS.get(name, []) if name in common.found_by(n)), None)
                if need:
                    steps.append({"call": "find_tools", "args": {"need": need}})
            steps.append(st)
        x["steps"] = common.fix_lookups(steps, rng)
        x["asks"] = [f"{x['asks'][0]} (ref {r['id']})"]    # one each: teach.py keys lessons by request
        lessons.append(x)
    tmp = Path(tempfile.mkdtemp(prefix="verify-")) / "refs.json"
    tmp.write_text(json.dumps(lessons, ensure_ascii=False), encoding="utf-8")
    from somni_studio.engine import agent
    agent.GOAL_ROUNDS, agent.GOAL_TIME_S = 60, 3600      # long tasks: the reference may take 25+ steps
    import teach
    sys.argv = ["teach.py", "--no-builtin", "--no-model", "--home", str(STUDIO / "data" / "sim" / "first-sleep-home"),
                "--name", "verify-problems", "--lessons", str(tmp)]
    print(f"[verify] {len(lessons)} references", flush=True)
    return teach.main()


if __name__ == "__main__":
    raise SystemExit(main())
