"""Is a curriculum wide enough to learn a skill from? The check every teacher's curriculum passes before it is used.

The teacher (for now Claude, later a model Somni calls for hard problems: the user, 2026-11-30) writes a skill as
lessons (scripts/lessons/skills/<skill>.json, run by scripts/teach.py) and an exam (scripts/lessons/exams/<skill>.json,
run by scripts/exam.py). Whoever wrote it, this checks the same things, the way the user put the idea ("here is
something you need to learn, now can you remember that thing, what if that thing happens but in these different
forms"):

  forms     each lesson says which form of the skill it is (FORMS below); a skill needs the core ones (REQUIRED)
            and a spread of the others, not one form in many words
  words     every lesson asks it at least two ways
  places    lessons in more than one house, so names are not learnt by heart
  exam      a separate exam in a house no lesson uses, asking most of the forms the lessons teach, with no request
            of the lessons in it (nor nearly the same one)
  builds    every lesson and every exam request parses (teach.lessons_from_rows, exam.cases_of)

    python scripts/curriculum.py <skill>            (e.g. lights, reminders; exit 1 when it falls short)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SKILLS = STUDIO / "scripts" / "lessons" / "skills"
EXAMS = STUDIO / "scripts" / "lessons" / "exams"

FORMS = {
    "do": "the plain request, done (one thing, several, all but one, an amount)",
    "find": "finding the right thing: look when it is not clear, ask when two fit",
    "ask": "what cannot be guessed (a time, which one): ask, then act on the answer",
    "followup": "a follow-up or correction that needs the conversation before it",
    "check": "reading back how things are",
    "verify": "making sure it was really done, or owning up when it was not",
    "change": "changing, moving, cancelling or undoing what was done",
    "fails": "when it does not work (a fault, an error, nothing there): said plainly, tried again where it helps",
    "lookalike": "a request that looks like this skill but is another one (or the other way round)",
    "no-tool": "advice or knowledge about the skill, no tool at all",
}
ACTING = ("home_control", "reminder", "schedule", "schedule_cancel", "memory_remember")
REQUIRED = ("do", "followup", "fails")       # every skill has a plain case, a conversation, and a way to go wrong
MIN_FORMS = 6
MIN_LESSONS = 12
MIN_ASKS = 2
MIN_EXAM = 12
EXAM_SHARE = 0.6                              # of the lessons' forms, asked by the exam
NEAR = 0.8                                    # word overlap at which an exam request is a lesson's in other order


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def overlap(a: str, b: str) -> float:
    x, y = words(a), words(b)
    return len(x & y) / max(1, len(x | y))


def check(lessons: list[dict], exam: list[dict], *, lesson_houses=None, exam_houses=None) -> tuple[bool, list[str]]:
    """(passes, report lines). lesson_houses / exam_houses: the house names each may use (None: not checked)."""
    problems, notes = [], []
    forms = {}
    for r in lessons:
        f = r.get("form")
        if f not in FORMS:
            problems.append(f"lesson {r.get('id')}: form {f!r} is not one of {', '.join(FORMS)}")
            continue
        forms.setdefault(f, []).append(r.get("id"))
        if len(r.get("asks", [])) < MIN_ASKS:
            problems.append(f"lesson {r.get('id')}: asked only {len(r.get('asks', []))} way(s)")
        acts = [c.get("call") for s in r.get("steps", []) for c in (s if isinstance(s, list) else [s])
                if isinstance(c, dict) and c.get("call") in ACTING]
        if f == "fails" and acts and "did" not in r:
            # teach.py reads the claims check from the steps: a call that failed still reads as done unless the
            # lesson says what really changed (2026-11-30: R-too-far's honest reply sent back as untrue, 0/4)
            notes.append(f"  WARNING lesson {r.get('id')}: a failure with {', '.join(acts)} and no \"did\" (what "
                         f"really changed; [] for nothing): its reply will be read as claiming the call worked")
    if len(lessons) < MIN_LESSONS:
        problems.append(f"{len(lessons)} lessons (at least {MIN_LESSONS})")
    missing = [f for f in REQUIRED if f not in forms]
    if missing:
        problems.append(f"no lesson of the core form(s): {', '.join(missing)}")
    if len(forms) < MIN_FORMS:
        problems.append(f"{len(forms)} forms (at least {MIN_FORMS}): add {', '.join(f for f in FORMS if f not in forms)}")
    houses = {r.get("house", "teach") for r in lessons}
    in_houses = sum(r.get("house", "teach") != "teach" for r in lessons)
    if len(houses - {"teach"}) < 2 and in_houses >= 4:     # a skill about devices; reminders hardly use any
        problems.append(f"lessons in {len(houses)} house(s): use at least two, so names are not learnt by heart")
    if lesson_houses is not None:
        for r in lessons:
            if r.get("house", "teach") not in lesson_houses:
                problems.append(f"lesson {r.get('id')}: house {r.get('house')!r} is not a lesson house")
    for f in FORMS:
        notes.append(f"  {f:10} {len(forms.get(f, [])):3}  {FORMS[f]}")

    # the exam
    asks = [str(a) for r in lessons for a in r.get("asks", [])]
    exam_forms = {r.get("form") for r in exam}
    n_exam = sum(len(r.get("asks", [])) for r in exam)
    if n_exam < MIN_EXAM:
        problems.append(f"the exam asks {n_exam} requests (at least {MIN_EXAM})")
    taught = set(forms)
    if taught:
        share = len(taught & exam_forms) / len(taught)
        if share < EXAM_SHARE:
            problems.append(f"the exam asks {len(taught & exam_forms)} of the {len(taught)} forms taught "
                            f"(at least {EXAM_SHARE:.0%}): add {', '.join(sorted(taught - exam_forms))}")
    for r in exam:
        if r.get("form") not in FORMS:
            problems.append(f"exam {r.get('id')}: form {r.get('form')!r} is not one of {', '.join(FORMS)}")
        if exam_houses is not None and r.get("house") not in exam_houses:
            problems.append(f"exam {r.get('id')}: house {r.get('house')!r} is not an exam-only house")
        if r.get("house") in houses:
            problems.append(f"exam {r.get('id')}: in house {r.get('house')!r}, which a lesson uses")
        for a in r.get("asks", []):
            near = max(asks, key=lambda x: overlap(a, x), default="")
            if near and (a.lower().strip() == near.lower().strip() or overlap(a, near) >= NEAR):
                problems.append(f"exam {r.get('id')}: {a!r} is nearly the lesson request {near!r}")
    notes.append(f"  exam: {n_exam} requests, forms {', '.join(sorted(f for f in exam_forms if f))}")
    return not problems, notes + [f"PROBLEM: {p}" for p in problems]


def builds(lessons: list[dict], exam: list[dict]) -> list[str]:
    """What does not parse (teach.py would leave a lesson out and say so; an exam case would fail to start)."""
    sys.path[:0] = [str(STUDIO / "scripts"), str(STUDIO)]
    import io
    from contextlib import redirect_stdout

    import exam as exam_mod
    import teach
    out = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        made = teach.lessons_from_rows(lessons)
    out += [ln for ln in buf.getvalue().splitlines() if "left out" in ln]
    want = sum(len(r.get("asks", [])) for r in lessons)
    if len(made) != want and not out:
        out.append(f"{want} lesson requests, {len(made)} built")
    for c in exam_mod.cases_of(exam):
        try:
            teach.make_house(c)
        except Exception as exc:                         # noqa: BLE001 - reported, not raised
            out.append(f"exam {c['id']}: {exc}")
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    skill = sys.argv[1]
    lessons = json.loads((SKILLS / f"{skill}.json").read_text(encoding="utf-8"))
    exam_path = EXAMS / f"{skill}.json"
    exam = json.loads(exam_path.read_text(encoding="utf-8")) if exam_path.exists() else []
    sys.path[:0] = [str(STUDIO / "scripts"), str(STUDIO)]
    import teach
    ok, lines = check(lessons, exam, lesson_houses={"teach", *teach.HOUSES}, exam_houses=set(teach.EXAM_HOUSES))
    broken = builds(lessons, exam)
    print(f"[curriculum] {skill}: {len(lessons)} lessons, {sum(len(r['asks']) for r in lessons)} requests")
    print("\n".join(lines + [f"PROBLEM: does not build: {b}" for b in broken]))
    ok = ok and not broken
    print(f"[curriculum] {skill}: {'wide enough' if ok else 'NOT wide enough'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
