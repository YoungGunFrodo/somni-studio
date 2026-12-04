"""Two base models, plain (no adapters), on the same tests: is a newer base a better brain to build on? (2026-12-03;
the user OK'd downloading and testing Qwen3.5-4B against today's Qwen3-4B-Instruct-2507.)

Each base runs practice (59), set B (32), the blind set C (32, scores only), the chat replay (20) and the lights,
reminders, capabilities and multi-step exams, with no standing or night adapter: what the model brings by itself.
Results: data/home/teach/base-compare/results.json (resumable: run again and it goes on).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/base_compare.py
"""
from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

OUT = paths.TEACH / "base-compare"
RESULTS = OUT / "results.json"
HUB = Path.home() / ".cache" / "huggingface" / "hub"
BASES = {"qwen3-4b-2507": "models--Qwen--Qwen3-4B-Instruct-2507", "qwen3.5-9b": "models--Qwen--Qwen3.5-9B",
         "qwen3.5-4b": "models--Qwen--Qwen3.5-4B"}
EXAMS = ("lights", "reminders", "capabilities", "multistep")


def snapshot(folder: str) -> str:
    return str(sorted((HUB / folder / "snapshots").iterdir())[-1])


def score(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else "no result"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        r = json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        r = {}

    def save():
        RESULTS.write_text(json.dumps(r, indent=1), encoding="utf-8")
    try:
        for name, folder in BASES.items():
            base = snapshot(folder)
            got = r.setdefault(name, {})
            steps = [("practice", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--name", f"bc-{name}"],
                      r"greedy (\d+/\d+)"),
                     ("set_b", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "b", "--name",
                                f"bc-{name}-b"], r"greedy (\d+/\d+)"),
                     ("set_c", ["scripts/practice.py", "collect", "--coach", "--tries", "1", "--set", "c", "--name",
                                f"bc-{name}-c"], r"greedy (\d+/\d+)"),
                     ("replay", ["scripts/chat_replay.py", "--label", f"bc-{name}"], r"\[chat-replay\] \S+: (\d+/\d+)")]
            steps += [(e, ["scripts/exam.py", e, "--name", f"bc-{name}"], r"\[exam\] " + e + r": (\d+/\d+)")
                      for e in EXAMS]
            for key, cmd, pattern in steps:
                if key in got:
                    continue
                jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", *cmd, "--base", base], OUT / f"{name}-{key}.log")
                got[key] = score(log, pattern)
                save()
                print(f"[compare] {name} {key}: {got[key]}", flush=True)
    except jobs.GameOn as exc:
        r["stopped"] = f"{exc}; run again to go on"
    except Exception as exc:
        r["stopped"] = f"{type(exc).__name__}: {exc}"
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    save()
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
