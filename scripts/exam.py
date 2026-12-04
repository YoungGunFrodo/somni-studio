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
                        "history": hist, "try_no": 0, "temp": 0.0})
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
    args = p.parse_args()
    args.coach = True                                 # as the measures run (teach_night.measure)
    rows = json.loads((teach.EXAMS / f"{args.skill}.json").read_text(encoding="utf-8"))
    cases = cases_of(rows)
    args.label = f"exam-{args.skill}-{args.name}"
    turns, _summary = practice.collect_cases(args, cases, teach.make_house)
    passed = sum(t["passed"] for t in turns)
    failed = [t["id"] for t in turns if not t["passed"]]
    out = practice.OUT / f"exam-{args.skill}-{args.name}.json"
    out.write_text(json.dumps({"skill": args.skill, "name": args.name, "passed": passed, "total": len(turns),
                               "failed": failed,
                               "turns": [{k: t[k] for k in ("id", "passed", "reply", "calls")} for t in turns]},
                              indent=1, default=str), encoding="utf-8")
    print(f"[exam] failed: {failed}")
    print(f"[exam] {args.skill}: {passed}/{len(turns)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
