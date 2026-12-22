"""A skill exam: has a skill been learned, or only its lessons? (2026-11-29)

The lessons of a skill (scripts/lessons/skills/<skill>.json) teach it in five houses; its exam
(scripts/lessons/exams/<skill>.json) asks for the same forms in a house no lesson uses, in other words, and the
model does every step itself, as awake (the real prompt, tools, lookup, checks; the simulated Home Assistant with
its faults). Exam requests are refused as lessons (teach.exam_asks).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/exam.py lights --name k4 [--extra-lora a.gguf] [--night-lora b.gguf]

Prints a line per request, the families it failed, and "[exam] lights: N/M"; saves
data/sim/practice/exam-<skill>-<name>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "scripts")]

import practice  # noqa: E402
import teach  # noqa: E402


def cases_of(rows: list[dict]) -> list[dict]:
    """Exam rows as practice cases (one per ask), for the model to do on its own."""
    out = []
    for raw in rows:
        hist = [teach.said(h["role"], h["content"], h.get("did")) for h in raw.get("history", [])]
        # The jobs already set when the exam starts (2026-11-30: left out, every "what reminders have I got" and
        # "cancel the ... reminder" exam started with nothing scheduled and was failed for saying so)
        jobs = [teach.JOB_PRESETS[x] if isinstance(x, str) else dict(x) for x in raw.get("jobs", [])]
        for i, ask in enumerate(raw["asks"]):
            out.append({"id": raw["id"] if i == 0 else f"{raw['id']}-{i + 1}", "ask": ask, "jobs": list(jobs),
                        "goal": teach.goal_of(raw["goal"]), "house": raw.get("house", "farmhouse"),
                        "faults": dict(raw.get("faults") or {}), "on": tuple(raw.get("on") or ()) or None,
                        "history": hist, "try_no": 0, "temp": 0.0,
                        # the practice PC (scripts/sandbox.py) and the made-up machine's faults
                        **({"pc": raw["pc"]} if raw.get("pc") is not None else {}),
                        **({"machine_faults": raw["machine_faults"]} if raw.get("machine_faults") else {})})
    for c in out:                                     # None: the house's own start (DataHouse)
        if c["on"] is None:
            del c["on"]
        if not c["history"]:
            del c["history"]
        if not c["jobs"]:
            del c["jobs"]
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("skill")
    p.add_argument("--name", default="now")
    p.add_argument("--extra-lora", nargs="*", default=[])
    p.add_argument("--night-lora", nargs="*", default=[])
    p.add_argument("--no-standing", action="store_true")
    p.add_argument("--base", default=None, help="another base model (a Hugging Face snapshot folder): no adapters")
    p.add_argument("--home", default=None, help="run in this home (the practice home), not the real one")
    p.add_argument("--blind", default="X-", help="ids with this prefix are scored but never listed (read scores only)")
    p.add_argument("--rounds", type=int, default=0,
                   help="tool rounds a request may take (live: agent.GOAL_ROUNDS, 8): the long-task exam")
    p.add_argument("--minutes", type=float, default=0, help="and minutes (live: agent.GOAL_TIME_S, 4)")
    args = p.parse_args()
    from somni_studio.engine import agent
    if args.rounds:
        agent.GOAL_ROUNDS = args.rounds
    if args.minutes:
        agent.GOAL_TIME_S = args.minutes * 60
    import sandbox
    sandbox.install()
    args.coach = True                                 # as the measures run (teach_night.measure)
    rows = json.loads((teach.EXAMS / f"{args.skill}.json").read_text(encoding="utf-8"))
    cases = cases_of(rows)
    args.label = f"exam-{args.skill}-{args.name}"
    turns, _summary = practice.collect_cases(args, cases, teach.make_house)
    passed = sum(t["passed"] for t in turns)
    # A blind part (2026-12-08, as set C since 11-28): its cases are scored, never listed, so lessons cannot be
    # written to its failures.
    blind = [t for t in turns if args.blind and t["id"].startswith(args.blind)]
    open_ = [t for t in turns if t not in blind]
    failed = [t["id"] for t in open_ if not t["passed"]]
    fams: dict = {}
    for t in turns:
        fam = "-".join(t["id"].split("-")[:2])
        fams.setdefault(fam, [0, 0])
        fams[fam][0] += t["passed"]
        fams[fam][1] += 1
    out = practice.OUT / f"exam-{args.skill}-{args.name}.json"
    out.write_text(json.dumps({"skill": args.skill, "name": args.name, "passed": passed, "total": len(turns),
                               "failed": failed, "families": fams,
                               "blind": [sum(t["passed"] for t in blind), len(blind)],
                               "turns": [{k: t[k] for k in ("id", "passed", "reply", "calls")} for t in open_]},
                              indent=1, default=str), encoding="utf-8")
    print(f"[exam] failed: {failed}")
    if blind:
        print(f"[exam] blind part: {sum(t['passed'] for t in blind)}/{len(blind)}")
    print("[exam] families: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(fams.items())))
    print(f"[exam] {args.skill}: {passed}/{len(turns)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
