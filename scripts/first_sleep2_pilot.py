"""The pilot before the first sleep's full run (2026-12-10): can the plain model solve enough problems by itself to
learn from, and what do long tasks cost?

Own practice keeps only the model's wins, so if it wins almost no long task there is nothing to train long-task
work on, and the full run (hours of practice, training, exams) would be wasted: the answer then is easier stepping
stones, not more runs. This measures that on a fixed sample, one greedy try each, with the limits the full run uses
(30 tool rounds, 15 minutes):

  - solved by area, and for long tasks;
  - per try: seconds, model steps, steps cut off by the token limit, the largest prompt (tokens; a slot has 16K);
  - whether replies come with the model's own thought (what training needs).

Pausable (lab/jobs: data/PAUSE, a game) and resumable (own_practice saves every --chunk tries).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/first_sleep2_pilot.py [--base <model>] [--long 10] [--short 30]

Writes data/home/teach/first-sleep2/pilot-<name>.md.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

OUT = paths.TEACH / "first-sleep2"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"


def sample(n_long: int, n_short: int) -> list[str]:
    """A fixed spread: long tasks across their kinds, the rest across every area."""
    import own_practice
    rows = own_practice.load_problems(sorted(own_practice.PROBLEMS.glob("*.json")))
    rng = random.Random(1210)
    long_ = [r for r in rows if "ref" in r]
    short = [r for r in rows if "ref" not in r]

    def spread(rs, n, key):
        groups: dict[str, list] = {}
        for r in rs:
            groups.setdefault(key(r), []).append(r)
        for g in groups.values():
            rng.shuffle(g)
        out, i = [], 0
        while len(out) < n and any(groups.values()):
            for g in sorted(groups):
                if groups[g] and len(out) < n:
                    out.append(groups[g].pop())
            i += 1
        return out
    picked = spread(long_, n_long, lambda r: r["id"].rsplit("-", 1)[0]) + \
        spread(short, n_short, lambda r: r["id"].split("-")[0])
    return [r["id"] for r in picked]


def report(name: str, ids: list[str]) -> str:
    import own_practice
    rows = {r["id"]: r for r in own_practice.load_problems(sorted(own_practice.PROBLEMS.glob("*.json")))}
    part = paths.PRACTICE / f"own-{name}.partial.jsonl"
    turns = [json.loads(x) for x in part.read_text(encoding="utf-8").splitlines() if x.strip()]
    turns = [t for t in turns if t["id"] in ids]
    long_ = [t for t in turns if "ref" in rows[t["id"]]]
    short = [t for t in turns if "ref" not in rows[t["id"]]]

    def line(ts):
        return f"{sum(t['passed'] for t in ts)}/{len(ts)} passed, {sum(bool(t.get('kept')) for t in ts)} kept"
    areas: dict[str, list] = {}
    for t in short:
        areas.setdefault(t["id"].split("-")[0], []).append(t)
    cost = [t.get("cost") or {} for t in turns]
    lines = [f"# First sleep 2 pilot: {name}", "", f"{len(turns)} of {len(ids)} problems tried, greedy, 30 rounds / "
             "15 min", "", f"- **long tasks:** {line(long_)}", f"- **the rest:** {line(short)}",
             "- by area: " + ", ".join(f"{a} {sum(t['passed'] for t in ts)}/{len(ts)}" for a, ts in sorted(areas.items())),
             f"- steps cut off by the token limit: {sum(c.get('cut', 0) for c in cost)} of "
             f"{sum(c.get('steps', 0) for c in cost)}",
             f"- largest prompt: {max((c.get('max_prompt', 0) for c in cost), default=0)} tokens (a slot holds 16,384)",
             f"- replies with the model's own thought: {sum(bool((t.get('lesson') or [{}])[-1].get('reasoning_content')) for t in turns if t.get('lesson'))}"
             f" of {sum(bool(t.get('lesson')) for t in turns)}"]
    dropped: dict[str, int] = {}
    for t in turns:
        if t["passed"] and not t.get("kept"):
            dropped[t.get("dropped", "?")] = dropped.get(t.get("dropped", "?"), 0) + 1
    if dropped:
        lines.append("- passed but not kept: " + ", ".join(f"{k} {v}" for k, v in dropped.items()))
    if long_:
        secs = [(t.get("cost") or {}).get("seconds", 0) for t in long_]
        lines += [f"- long-task minutes: median {statistics.median(secs) / 60:.1f}, max {max(secs) / 60:.1f}", "",
                  "| long task | reference calls | passed | model calls | steps | minutes | largest prompt | reply |",
                  "|---|---|---|---|---|---|---|---|"]
        for t in long_:
            c = t.get("cost") or {}
            lines.append(f"| {t['id']} | {len(rows[t['id']]['ref'])} | {'yes' if t['passed'] else 'no'} | "
                         f"{len(t.get('calls') or [])} | {c.get('steps', '?')} | {c.get('seconds', 0) / 60:.1f} | "
                         f"{c.get('max_prompt', '?')} | {str(t.get('reply') or '')[:80].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=None)
    p.add_argument("--name", default="pilot2")
    p.add_argument("--long", type=int, default=10)
    p.add_argument("--short", type=int, default=30)
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    base = paths.base(a.base)
    ids = sample(a.long, a.short)
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", a.name, "--temps", "0", "--chunk", "10", "--feedback", "--nudge-ref",
                  "--rounds", "30", "--minutes", "15", "--home", str(HOME), "--base", base, "--only", *ids],
                 OUT / f"pilot-{a.name}.log", cwd=STUDIO, mode="a")
    text = report(a.name, ids)
    (OUT / f"pilot-{a.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
