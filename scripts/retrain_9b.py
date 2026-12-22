"""k8 on Qwen3.5-9B: k7's lessons in plain words, plus troubleshooting (2026-12-04).

Two changes from the live adapter (q9-k7, scripts/swap_9b.py), both asked for by the user:
  - no coached manner: k7's recorded lessons with the butler note and every "sir" taken out (scripts/plain_turns.py);
    how it speaks should come from its own life, not the teacher;
  - troubleshooting: the six lessons in scripts/lessons/troubleshooting.json (look at the evidence, say what is
    really wrong, look into it when asked to, restart only when asked), recorded first on the live 9B.
Trained the way q9-k7 was (--per-case 1 --epochs 1, the same length limit, so the comparison is about the lessons),
then the same eight tests and the skills check.

Decision rule, written before any result. q9-k7 scored 236 (practice 55, B 29, C 30, replay 17, lights 43,
reminders 28, capabilities 11, multi-step 23); one run's noise is about 3 a test.
  ADOPT if  (a) the total is at least 233 (q9-k7's less one run's noise: manner should cost nothing), and
            (b) no test is more than 3 below q9-k7's, and
            (c) no skill (general, reasoning, coding, reading) is more than 5 below the plain 9B's, and
            (d) "sir" appears in its test logs less than half as often as in q9-k7's (the point of the change).
Results: data/home/teach/retrain-9b/results.json. Resumable; pauses for games (lab/jobs).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/retrain_9b.py          (detached)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, measure, paths  # noqa: E402

import swap_9b  # noqa: E402

NAME = "q9-k8"
TROUBLE = "teach-trouble"
TURNS = ["teach-k4-plain", "teach-lights2-plain", "teach-reminders-plain", TROUBLE]
OUT = paths.TEACH / "retrain-9b"
RESULTS = OUT / "results.json"
BEFORE = paths.TEACH / "swap-9b"
Q9K7 = {"practice": 55, "set_b": 29, "set_c": 30, "replay": 17, "lights": 43, "reminders": 28, "capabilities": 11,
        "multistep": 23}
LOGS = ("practice", "set_b", "set_c", "replay", "lights", "reminders", "capabilities", "multistep")


def sir_count(folder: Path) -> int:
    n = 0
    for key in LOGS:
        try:
            n += len(re.findall(r"\bsir\b", (folder / f"{key}.log").read_text(encoding="utf-8", errors="replace"),
                                re.I))
        except OSError:
            pass
    return n


def verdict(r: dict) -> dict:
    t = r.get("trained", {})
    got = {k: swap_9b.num(t.get(k, "")) for k in Q9K7}
    plain = json.loads((BEFORE / "plain-skills.json").read_text(encoding="utf-8"))
    if any(v is None for v in got.values()) or "skills" not in t:
        return {"adopt": None, "why": "not all tests ran"}
    total = sum(got.values())
    drops = {k: round(plain[k] - t["skills"][k], 1) for k in plain}
    worse = {k: Q9K7[k] - v for k, v in got.items() if Q9K7[k] - v > 3}
    sir_now, sir_before = sir_count(OUT), sir_count(BEFORE)
    ok = (total >= 233 and not worse and not any(d > 5 for d in drops.values())
          and sir_now * 2 < max(1, sir_before))
    why = [f"total {total} vs q9-k7 236", f"'sir' in test logs {sir_now} vs {sir_before}"]
    if worse:
        why.append(f"tests more than 3 below q9-k7: {worse}")
    if any(d > 5 for d in drops.values()):
        why.append(f"skills fell vs plain 9B: {drops}")
    return {"adopt": ok, "total": total, "skill_drops": drops, "sir": [sir_now, sir_before], "why": "; ".join(why)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    r.setdefault("started", dt.datetime.now().isoformat(timespec="minutes"))
    r.pop("stopped", None)
    save()
    gguf = paths.PRACTICE / NAME / "peft" / "lora-0.gguf"
    try:
        for name in ("teach-k4", "teach-lights2", "teach-reminders"):
            if not (paths.PRACTICE / f"turns-{name}-plain.json").exists():
                jobs.run([paths.PY, "-u", "scripts/plain_turns.py", name], OUT / "plain.log")
        if not (paths.PRACTICE / f"turns-{TROUBLE}.json").exists():
            jobs.wait_for_gpu()
            log = jobs.run([paths.PY, "-u", "scripts/teach.py", "--name", "trouble", "--no-builtin", "--lessons",
                            "scripts/lessons/troubleshooting.json"], OUT / "trouble-record.log")
            r["trouble"] = [x for x in log.splitlines() if x.startswith("[teach]")][-14:]
            save()
        if "train" not in r or not gguf.exists():
            jobs.wait_for_gpu()
            t0 = dt.datetime.now()
            log = ""
            for attempt in range(4):
                if attempt:
                    print(f"[retrain] training stopped to protect the PC; going on (attempt {attempt + 1})", flush=True)
                    jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *TURNS, "--name", NAME,
                                "--per-case", "1", "--epochs", "1", "--base", swap_9b.BASE, "--skip-over", "2823",
                                "--skip-tokenizer", swap_9b.K7_TOKENIZER], OUT / f"train-{attempt}.log")
                if gguf.exists() or "ResumableStop" not in log:
                    break
            r["train"] = {"skipped": measure.skipped(log),
                          "minutes": round((dt.datetime.now() - t0).total_seconds() / 60),
                          "said": [x for x in log.splitlines() if x.startswith("[resources]")][-12:]}
            save()
        if not gguf.exists():
            r["error"] = "training made no adapter"
            return 0
        got = r.setdefault("trained", {})
        lora = ["--extra-lora", str(gguf)]
        steps = [("practice", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--name", f"{NAME}-a"],
                  r"greedy (\d+/\d+)"),
                 ("set_b", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "b", "--name",
                            f"{NAME}-b"], r"greedy (\d+/\d+)"),
                 ("set_c", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "c", "--name",
                            f"{NAME}-c"], r"greedy (\d+/\d+)"),
                 ("replay", ["scripts/chat_replay.py", "--label", NAME], r"\[chat-replay\] \S+: (\d+/\d+)")]
        steps += [(e, ["scripts/exam.py", e, "--name", NAME], r"\[exam\] " + e + r": (\d+/\d+)")
                  for e in swap_9b.EXAMS]
        for key, cmd, pattern in steps:
            if key in got:
                continue
            jobs.wait_for_gpu()
            log = jobs.run([paths.PY, "-u", *cmd, "--base", swap_9b.BASE, *lora], OUT / f"{key}.log")
            m = re.search(pattern, log)
            got[key] = m.group(1) if m else "no result"
            save()
            print(f"[retrain] {key}: {got[key]} (q9-k7 {Q9K7[key]})", flush=True)
        if "skills" not in got:
            jobs.wait_for_gpu()
            js = OUT / "trained-skills.json"
            jobs.run([paths.PY, "-u", "scripts/skills_check.py", "--base", str(swap_9b.BASE_GGUF), "--lora", str(gguf),
                      "--runs", "2", "--json", str(js)], OUT / "trained-skills.log")
            got["skills"] = json.loads(js.read_text(encoding="utf-8"))
            save()
        r["verdict"] = verdict(r)
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc} at {dt.datetime.now():%H:%M}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    r["finished"] = dt.datetime.now().isoformat(timespec="minutes")
    save()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
