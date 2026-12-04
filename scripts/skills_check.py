"""Somni's skill gates (general, reasoning, coding, reading), scored with the framework's own probes and scorer,
through llama.cpp, with adapters on as Studio would run them (standing: on for every request).

Why: a standing adapter (scripts/teach.py) is on for every answer, so it must not cost what sleep's gates protect;
sleep measures its own checkpoints in-process, not adapters served by llama.cpp.

    <somni>/.venv-gpu/Scripts/python.exe scripts/skills_check.py [--lora A.gguf ...] [--runs 1] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO)]
PORT = 8095


def score(base_gguf: Path, loras: list[Path], runs: int = 1) -> dict:
    """{skill: percent}, each the mean over `runs` (llama-server's parallel slots are not deterministic: one coding
    task flipped 1 run in 3 on the base model alone, 2026-11-28)."""
    from sleepai import evalsets, reading, skills
    from sleepai.models.llm import LLMStudent
    from sleepai.sleep import evaluation

    from somni_studio.engine import llama
    sets = {"general": (evalsets.general_probes(), "correct"), "reasoning": (skills._reasoning_probes(), "correct"),
            "coding": (evalsets.coding_probes(), "python"), "reading": (reading.probes(), "correct")}
    srv = llama.LlamaServer(llama.server_exe(SOMNI), base_gguf, list(loras), port=PORT,
                            log_path=STUDIO / "data" / "sim" / "skills-check-llama.log")
    srv.start()
    try:
        student = LLMStudent(srv.url)
        return {k: round(100 * sum(evaluation._score(student, p, m).mean() for _ in range(runs)) / runs, 1)
                for k, (p, m) in sets.items()}
    finally:
        srv.stop()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(STUDIO / "data" / "models" / "gguf" / "Qwen3-4B-Instruct-2507-Q8_0.gguf"))
    p.add_argument("--lora", nargs="*", default=[])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--json", default="")
    args = p.parse_args()
    out = score(Path(args.base), [Path(x) for x in args.lora], args.runs)
    print(f"[skills] {out}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
