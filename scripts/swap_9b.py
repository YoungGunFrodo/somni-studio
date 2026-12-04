"""Qwen3.5-9B as Somni's brain: k7's lessons trained on it, then every test the live model is judged on (2026-12-03).

The plain comparison (scripts/base_compare.py, totals out of 273) chose Qwen3.5-9B: plain 224, against today's base
plain 209 and the live trained 4B (k7) 233; it is ahead on multi-step (22 vs 21) and capabilities (12 vs 9).
This trains k7's recipe on it (teach-k4, teach-lights2, teach-reminders, --per-case 1 --epochs 1, the same
lessons k7 kept: under 2823 tokens; the trainer picks
4-bit and reads long prompts without gradients by itself, framework CHANGES 18), then runs on the trained 9B the
tests the plain bases took, plus the skills check on the plain and the trained 9B (forgetting shows there).

Decision rule, written before any result (the switch must make Somni better as a whole, not on one exam):
  ADOPT if  (a) the trained 9B's total over the eight tests >= k7's total (233), and
            (b) no skill (general, reasoning, coding, reading) falls more than 5 points below the plain 9B's, and
            (c) no single test falls more than 3 below k7's.
Results: data/home/teach/swap-9b/results.json. Resumable: run again and it goes on. Pauses for games (lab/jobs).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/swap_9b.py          (detached)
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

NAME = "q9-k7"
TURNS = ["teach-k4", "teach-lights2", "teach-reminders"]
OUT = paths.TEACH / "swap-9b"
RESULTS = OUT / "results.json"
BASE = str(sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots")
                  .iterdir())[-1])
BASE_GGUF = STUDIO / "data" / "models" / "gguf" / "Qwen3.5-9B-Q8_0.gguf"
# k7 left out its lessons of 2823+ tokens (counted by Qwen3-4B): keeping them made the 4B act unasked (k7c). The 9B
# gets exactly k7's lessons, so the switch is judged on the model, not on a different curriculum.
K7_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"           # the model k7 was trained with (Hugging Face cache)
EXAMS = ("lights", "reminders", "capabilities", "multistep")
# k7, the live model, on the same tests (base-compare's set C and replay are single runs; k7's first runs here).
K7 = {"practice": 55, "set_b": 30, "set_c": 28, "replay": 19, "lights": 40, "reminders": 31, "capabilities": 9,
      "multistep": 21}
K7_TOTAL = 233


def num(s: str) -> int | None:
    m = re.match(r"(\d+)/", s or "")
    return int(m.group(1)) if m else None


def verdict(r: dict) -> dict:
    t = r["trained"]
    got = {k: num(t.get(k, "")) for k in K7}
    if any(v is None for v in got.values()) or "skills" not in r.get("plain", {}) or "skills" not in t:
        return {"adopt": None, "why": "not all tests ran"}
    total = sum(got.values())
    drops = {k: round(r["plain"]["skills"][k] - t["skills"][k], 1) for k in r["plain"]["skills"]}
    worse = {k: K7[k] - v for k, v in got.items() if K7[k] - v > 3}
    why = [f"total {total} vs k7 {K7_TOTAL}"]
    if any(d > 5 for d in drops.values()):
        why.append(f"skills fell vs plain 9B: {drops}")
    if worse:
        why.append(f"tests more than 3 below k7: {worse}")
    return {"adopt": total >= K7_TOTAL and not any(d > 5 for d in drops.values()) and not worse,
            "total": total, "skill_drops": drops, "why": "; ".join(why)}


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
        plain = r.setdefault("plain", {})
        if "skills" not in plain:
            jobs.wait_for_gpu()
            js = OUT / "plain-skills.json"
            jobs.run([paths.PY, "-u", "scripts/skills_check.py", "--base", str(BASE_GGUF), "--runs", "2", "--json",
                      str(js)], OUT / "plain-skills.log")
            plain["skills"] = json.loads(js.read_text(encoding="utf-8"))
            save()
            print(f"[swap] plain 9B skills: {plain['skills']}", flush=True)
        if "train" not in r or not gguf.exists():
            jobs.wait_for_gpu()
            t0 = dt.datetime.now()
            log = ""
            for attempt in range(4):
                # A protective stop (VRAM taken by another program, the planner's out-of-VRAM limit) saves progress:
                # after the card is free again the next run goes on from that save.
                if attempt:
                    print(f"[swap] training stopped to protect the PC; going on (attempt {attempt + 1})", flush=True)
                    jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", *TURNS, "--name", NAME,
                                "--per-case", "1", "--epochs", "1", "--base", BASE, "--skip-over", "2823",
                                "--skip-tokenizer", K7_TOKENIZER], OUT / f"train-{attempt}.log")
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
        steps += [(e, ["scripts/exam.py", e, "--name", NAME], r"\[exam\] " + e + r": (\d+/\d+)") for e in EXAMS]
        for key, cmd, pattern in steps:
            if key in got:
                continue
            jobs.wait_for_gpu()
            log = jobs.run([paths.PY, "-u", *cmd, "--base", BASE, *lora], OUT / f"{key}.log")
            m = re.search(pattern, log)
            got[key] = m.group(1) if m else "no result"
            save()
            print(f"[swap] trained 9B {key}: {got[key]} (k7 {K7[key]})", flush=True)
        if "skills" not in got:
            jobs.wait_for_gpu()
            js = OUT / "trained-skills.json"
            jobs.run([paths.PY, "-u", "scripts/skills_check.py", "--base", str(BASE_GGUF), "--lora", str(gguf),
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
