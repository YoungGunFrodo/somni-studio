"""The night's results in plain words (2026-11-30 night): k7c against k7, the repeat nudge on against off, the
capabilities exam, what was taught, the mind replay. Nothing is adopted here; it says what the numbers say.

    python scripts/morning_report.py        -> data/home/teach/after-k7c/report.md (and printed)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
TEACH = STUDIO / "data" / "home" / "teach"
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def score(text: str, skill: str) -> tuple[int, int] | None:
    m = re.search(skill + r" (\d+)/(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def exam_line(name: str, text: str) -> str:
    return f"{name}: {text}" if text else f"{name}: not run"


def main() -> int:
    k7 = read(TEACH / "overnight2" / "results.json").get("k7") or {}
    k7c_r = read(TEACH / "k7c" / "results.json")
    after = read(TEACH / "after-k7c" / "results.json")
    lines = ["# The night of 2026-11-30: results", ""]

    lines += ["## k7c (k7 trained again with the long examples kept) against k7", ""]
    m = k7c_r.get("measure")
    if isinstance(m, dict) and k7:
        try:
            from somni_studio.lab import measure
            ok, said = measure.better(m, k7)
        except Exception as exc:                  # the comparison itself, without the gate code
            ok, said = False, f"(could not compare: {exc})"
        lines += [f"| | practice (59) | set B (32) | set C (blind, 2 runs) | chat replay (2 runs) | skills |",
                  "|---|---|---|---|---|---|",
                  f"| k7 | {k7.get('practice')} | {k7.get('set_b')} | {k7.get('set_c')} | {k7.get('replay')} | "
                  f"{k7.get('skills')} |",
                  f"| k7c | {m.get('practice')} | {m.get('set_b')} | {m.get('set_c')} | {m.get('replay')} | "
                  f"{m.get('skills')} |", "",
                  f"Gate (not worse anywhere, better somewhere, skills held): **{'passes' if ok else 'does not pass'}** "
                  f"({said}).", ""]
        train = k7c_r.get("train") or {}
        bits = [f"{train.get('minutes', '?')} min", train.get("skipped") or "no examples skipped"]
        if train.get("resumed_at"):
            bits.append(f"resumed at step {', '.join(train['resumed_at'])}")
        lines += ["Training: " + "; ".join(bits) + ".", ""]
    else:
        lines += [f"Not measured: {k7c_r.get('stopped') or k7c_r.get('error') or 'k7c has not finished'}.", ""]

    lines += ["## The doubled exams (lights 48, reminders 36)", ""]
    rows = [("k7", after.get("exam_k7", "")), ("k7, repeat nudge on", after.get("exam_k7_nudge", "")),
            ("k7c", k7c_r.get("exam", ""))]
    lines += [f"- {exam_line(n, t)}" for n, t in rows]
    a, b = after.get("exam_k7", ""), after.get("exam_k7_nudge", "")
    diffs = []
    for skill in ("lights", "reminders"):
        sa, sb = score(a, skill), score(b, skill)
        if sa and sb:
            diffs.append(sb[0] - sa[0])
    if len(diffs) == 2:
        verdict = ("helps" if sum(diffs) > 0 and min(diffs) >= 0 else "hurts" if sum(diffs) < 0 else "makes no clear "
                   "difference")
        lines += ["", f"The repeat nudge (agent.REPEAT_NUDGE, off): {verdict} on k7's exams ({diffs[0]:+d} lights, "
                      f"{diffs[1]:+d} reminders). Measured noise on an exam is a few requests; turn it on "
                      "(SOMNI_REPEAT_NUDGE=1 in Studio's environment) only if it helps by more than that."]
    lines += [""]

    lines += ["## New this night", "",
              f"- Capabilities exam (\"can you ...?\", 14 requests), k7 before any teaching: "
              f"{after.get('exam_capabilities_k7', 'not run')}"]
    for key, what in (("teach_capabilities", "Capabilities lessons through teach.py"),
                      ("inbox", "The reminders inbox lessons through teach.py")):
        v = after.get(key)
        if isinstance(v, dict):
            lines += [f"- {what}: {' / '.join(v.get('said') or []) or 'ran'}; turns {'kept' if v.get('turns') else 'none'}"
                      + (f"; skill pool: {v.get('pool')}" if v.get("pool") else "")]
        else:
            lines += [f"- {what}: not run"]
    rp = after.get("replay")
    lines += [f"- Mind replay (55 cases, 6 of them the \"now\" picture): "
              + (json.dumps(rp)[:400] if rp else "not run")]
    if after.get("stopped"):
        lines += [f"- Stopped: {after['stopped']}"]
    lines += ["", "Nothing was adopted. Adopting k7c, or turning on the nudge or skills_in_sleep, waits for the user."]
    text = "\n".join(lines) + "\n"
    out = TEACH / "after-k7c" / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
