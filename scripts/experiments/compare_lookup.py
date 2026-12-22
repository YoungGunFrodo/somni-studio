"""Which way of finding tools works best for this model (2026-12-13). Inference only, about 30 minutes per mode.

The plain model (no adapter), the 20 held-back requests of the focus set, 5 sampled tries each (the rounds' own
measurement), once per lookup mode (tools/lookup.lookup_mode):
  words    shared words, 5 tools returned (as every run so far)
  meaning  by meaning (bge-small), 5 returned (FIND_TOOLS_K)
  map      every tool's name in the system prompt; find_tools returns the ones the model names, then by meaning
All three run with the same tool descriptions, so only the lookup differs. The rule, fixed before the runs: the mode
with the most held-back tries solved wins if it does not drop "no tool needed" or "nothing can do it" by more than one
try against words; within 3 tries of words (noise at 100 tries is ~6), words stays.

    <venv>/python -u scripts/experiments/compare_lookup.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import paths  # noqa: E402

HOME = STUDIO / "data" / "sim" / "first-sleep-home"
TEST = STUDIO / "scripts" / "lessons" / "focus" / "tools_first_test.json"
OUT = STUDIO / "data" / "home" / "teach" / "lookup"


def main() -> int:
    from sim_days import table
    OUT.mkdir(parents=True, exist_ok=True)
    base = paths.base("")
    want = len(json.loads(TEST.read_text(encoding="utf-8"))) * 5
    results = {}
    for mode in ("words", "meaning", "map"):
        name = f"lookup-{mode}"
        got = paths.PRACTICE / f"own-{name}.partial.jsonl"
        n = len(got.read_text(encoding="utf-8").splitlines()) if got.exists() else 0
        if n < want:
            with open(OUT / f"{name}.log", "a", encoding="utf-8") as f:
                subprocess.run([sys.executable, "-u", "scripts/own_practice.py", "--name", name,
                                "--temps", *["0.7"] * 5, "--chunk", "40", "--rounds", "8", "--minutes", "4",
                                "--home", str(HOME), "--base", base, "--problems", str(TEST), "--all-tries"],
                               cwd=str(STUDIO), stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, "SOMNI_TOOL_LOOKUP": mode})
        tries = [json.loads(x) for x in got.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(tries) < want:
            raise SystemExit(f"[lookup] {mode}: {len(tries)} of {want} tries; run again to finish")
        results[mode] = table(tries)
        print(f"[lookup] {mode}: {results[mode]}", flush=True)
        (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    w = results["words"]
    best = max(results, key=lambda m: results[m]["all"][0])
    keep = "words"
    if best != "words" and results[best]["all"][0] - w["all"][0] > 3 and all(
            results[best].get(k, [0])[0] >= w.get(k, [0])[0] - 1 for k in ("plain", "cannot")):
        keep = best
    print(f"[lookup] verdict: {keep} (best {best})", flush=True)
    results["verdict"] = keep
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
