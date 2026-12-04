"""Replay recorded detector scores (scene_changes.py --dump) through sight.Steady with several rules: how many
changes each would report, and which. Words and numbers only.

    python scripts/experiments/sight_replay.py .cache/scene-scores.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from somni_studio.mind.sight import Steady  # noqa: E402
from somni_studio.mind.vision import thing_word  # noqa: E402


def run(looks, **kw):
    s = Steady(**kw)
    out = []
    for i, look in enumerate(looks):
        came, went = s.feed(look["scores"])
        if i >= 3 and (came or went):
            out.append((look["t"], came, went))
    return out


def main() -> int:
    looks = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for look in looks:
        look["scores"] = {thing_word(k): v for k, v in look["scores"].items()}
    minutes = (looks[-1]["t"] - looks[0]["t"]) / 60
    print(f"{len(looks)} looks over {minutes:.1f} min; a 90 s timer = {int(minutes * 60 / 90)} scene looks")
    rows = []
    for enter, leave, leave_looks, enter_looks in itertools.product((0.5, 0.6, 0.7), (0.25, 0.35), (2, 3, 4, 6), (2, 3)):
        ch = run(looks, enter=enter, leave=leave, leave_looks=leave_looks, enter_looks=enter_looks,
                 enter_of=max(3, enter_looks))
        rows.append((len(ch), enter, leave, leave_looks, enter_looks, ch))
    rows.sort(key=lambda r: r[0])
    for n, enter, leave, ll, el, _ch in rows:
        print(f"enter {enter} in {el}/{max(3, el)}  leave <{leave} x{ll}:  {n} changes")
    pick = [r for r in rows if r[1:5] == (0.6, 0.35, 4, 2)]
    if pick:
        print("\nwith the default rule:")
        for t, came, went in pick[0][5]:
            print(f"  {t:.0f}  +{came} -{went}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
