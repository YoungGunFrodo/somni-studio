"""How an adapter is measured: the practice sets, the chat replay, the skills and the skill exams."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .jobs import run
from .paths import NIGHT, PY, TEACH

def teach_summary(out: str) -> str:
    """teach.py's "N/M lessons reached their goal" line (its last lines list the lessons not used)."""
    lines = out.strip().splitlines()
    return next((x for x in reversed(lines) if "lessons reached their goal" in x),
                lines[-1] if lines else "teach.py said nothing")

def measure(tag: str, standing, night) -> dict:
    """practice (59), replay x2 (20 each), skills: as Studio runs it (standing on, the night's routed). standing and
    night: a path, a list of paths (a night of several experts), or None."""
    def paths(x):
        return [str(p) for p in (x if isinstance(x, (list, tuple)) else [x] if x else [])]
    standing, night = paths(standing), paths(night)
    extra = (["--extra-lora", *standing] if standing else []) + (["--night-lora", *night] if night else [])
    out = run([PY, "-u", "scripts/practice.py", "collect", "--coach", "--tries", "1", "--name", f"{tag}-eval", *extra],
              TEACH / f"{tag}-practice.log")
    practice_score = int(re.search(r"greedy (\d+)/", out).group(1))
    out = run([PY, "-u", "scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "b", "--name",
               f"{tag}-evalb", *extra], TEACH / f"{tag}-practice-b.log")
    set_b = int(re.search(r"greedy (\d+)/", out).group(1))
    set_c = []                                  # the blind set, twice (it moved by 2 between runs): only scores
    for i in (1, 2):
        out = run([PY, "-u", "scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "c", "--name",
                   f"{tag}-evalc{i}", *extra], TEACH / f"{tag}-practice-c{i}.log")
        set_c.append(int(re.search(r"greedy (\d+)/", out).group(1)))
    replay = []
    for i in (1, 2):
        out = run([PY, "-u", "scripts/chat_replay.py", "--label", f"{tag}-{i}", *extra], TEACH / f"{tag}-replay{i}.log")
        replay.append(int(re.search(r"\[chat-replay\] \S+: (\d+)/", out).group(1)))
    skills_json = TEACH / f"{tag}-skills.json"
    run([PY, "-u", "scripts/skills_check.py", "--runs", "2", "--json", str(skills_json),
         *(["--lora", *standing] if standing else [])], TEACH / f"{tag}-skills.log")
    return {"practice": practice_score, "set_b": set_b, "set_c": set_c, "replay": replay,
            "skills": json.loads(skills_json.read_text())}

def better(new: dict, cur: dict) -> tuple[bool, str]:
    """Not worse on any set (practice, B, the blind C, the replay; C and the replay as the sum of two runs), better
    on one, and every skill gate held (one task of noise allowed: general 2.5, reasoning 5, coding 5, reading
    2.5 points). The blind set decides most: lessons are written knowing the others' kinds of failure."""
    slack = {"general": 2.5, "reasoning": 5.0, "coding": 5.0, "reading": 2.5}
    lost = [k for k, v in slack.items() if new["skills"].get(k, 0) < cur["skills"].get(k, 0) - v]
    if lost:
        return False, f"skill gate(s) fell: {lost}"
    d = {"practice": new["practice"] - cur["practice"], "set B": new.get("set_b", 0) - cur.get("set_b", 0),
         "set C": sum(new.get("set_c", [])) - sum(cur.get("set_c", [])),
         "replay": sum(new["replay"]) - sum(cur["replay"])}
    said = ", ".join(f"{k} {v:+d}" for k, v in d.items())
    if any(v < 0 for v in d.values()):
        return False, said
    if not any(d.values()):
        return False, "no better: " + said
    return True, said

def skipped(log: str) -> str:
    for line in log.splitlines():
        if "example uses of" in line:
            return line.split("]", 1)[-1].strip()
    return "none"

def exam(name: str, standing: Path, out: Path = TEACH / "overnight2") -> str:
    """Both skill exams: "lights 18/24, reminders 12/17"."""
    said = []
    for skill in ("lights", "reminders"):
        text = run([PY, "-u", "scripts/exam.py", skill, "--name", name, "--extra-lora", str(standing),
                    "--night-lora", str(NIGHT)], out / f"exam-{skill}-{name}.log")
        m = re.search(r"\[exam\] " + skill + r": (\d+/\d+)", text)
        said.append(f"{skill} {m.group(1) if m else 'no result'}")
    return ", ".join(said)
