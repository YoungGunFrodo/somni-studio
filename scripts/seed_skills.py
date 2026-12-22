"""Carry the skills proven in the simulated tests into a real home (2026-12-16, the user's yes).

The tries of the passing runs (wins and failures, the model's own; docs/skills-loop.md) are written to
<home>/skills/seed-tries.jsonl. scripts/skills_night.py replays them every night: their wins in the replay store
(scripts/skill_replay.py) and their failure/success pairs in stage 2, so a retrain from the original model always
rebuilds these skills along with anything new.

    python scripts/seed_skills.py --home data/home
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
PRACTICE = STUDIO / "data" / "sim" / "practice"
# skill: the passing runs' practice tries (round 1 and its retries)
PROVEN = {
    "find the note (fn2: held back 57 -> 147/300)": ["own-fn2-r1", "own-fn2-r1-retry"],
    "find out about yourself (me2: 259 -> 270/300)": ["own-me2-r1", "own-me2-r1-retry"],
    "multi-step (cb3: 118 -> 192/300)": ["own-cb3-r1", "own-cb3-r1-retry"],
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--home", required=True)
    a = p.parse_args(argv)
    out = Path(a.home) / "skills" / "seed-tries.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines, report = [], {}
    for skill, names in PROVEN.items():
        n = won = 0
        for name in names:
            f = PRACTICE / f"{name}.partial.jsonl"
            if not f.exists():                  # no retries that round (nothing failed every time)
                continue
            for x in f.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    t = json.loads(x)
                    lines.append(json.dumps(t, ensure_ascii=False))
                    n += 1
                    won += bool(t.get("kept"))
        report[skill] = {"tries": n, "won": won}
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"seed": str(out), "skills": report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
