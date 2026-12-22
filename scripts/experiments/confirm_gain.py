"""Is the trained model really better on requests it never practised? (2026-12-14). Inference only.

300 sampled tries a side on the 20 held-back requests (temp 0.7, as the rounds measure), meaning lookup, pooling the
tries already made under exactly these conditions:
  plain     own-lookup-meaning (100) + own-days3-d0-test (100) + confirm-plain-1 (100, new)
  trained   own-days3-r1-test (100) + confirm-r1-1 + confirm-r1-2 (200, new): the round-1 adapter
The rule, fixed before the new tries: the gain is real if the 95% interval of (trained - plain) solve rate is above 0;
the interval is a stratified bootstrap (tries resampled within each request, the 20 requests fixed: the test set is
fixed, the uncertainty is in the sampled tries; Efron & Tibshirani 1993, ch. 6). The same for "cannot" and "no tool":
a drop whose interval lies wholly below 0 is a real cost.

    SOMNI_TOOL_LOOKUP=meaning <venv>/python -u scripts/experiments/confirm_gain.py --adapter <round-1 lora.gguf>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import paths  # noqa: E402

HOME = STUDIO / "data" / "sim" / "first-sleep-home"
TEST = STUDIO / "scripts" / "lessons" / "focus" / "tools_first_test.json"
OUT = STUDIO / "data" / "home" / "teach" / "confirm"


def tries(name: str) -> list[dict]:
    f = paths.PRACTICE / f"own-{name}.partial.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def run(name: str, lora: list[str], base: str, want: int) -> None:
    if len(tries(name)) >= want:
        return
    with open(OUT / f"{name}.log", "a", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-u", "scripts/own_practice.py", "--name", name, "--temps", *["0.7"] * 5,
                        "--chunk", "40", "--rounds", "8", "--minutes", "4", "--home", str(HOME), "--base", base,
                        "--problems", str(TEST), "--all-tries", *(["--lora", *lora] if lora else [])],
                       cwd=str(STUDIO), stdout=f, stderr=subprocess.STDOUT)
    if len(tries(name)) < want:
        raise SystemExit(f"[confirm] {name}: {len(tries(name))} of {want} tries; run again to finish")


def by_request(rows: list[dict], kind_of: dict[str, str], kind: str | None) -> dict[str, list[int]]:
    out = defaultdict(list)
    for t in rows:
        if kind is None or kind_of.get(t["id"]) == kind:
            out[t["id"]].append(int(bool(t["passed"])))
    return out


def interval(a: dict[str, list[int]], b: dict[str, list[int]], n: int = 10000, seed: int = 1) -> tuple[float, float, float]:
    """(b - a) solve rate and its 95% stratified-bootstrap interval."""
    rng = random.Random(seed)
    ids = sorted(set(a) & set(b))

    def rate(d, resample):
        s = c = 0
        for i in ids:
            x = d[i]
            pick = [rng.choice(x) for _ in x] if resample else x
            s += sum(pick)
            c += len(pick)
        return s / c
    point = rate(b, False) - rate(a, False)
    diffs = sorted(rate(b, True) - rate(a, True) for _ in range(n))
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    a = p.parse_args()
    if os.environ.get("SOMNI_TOOL_LOOKUP") != "meaning":
        raise SystemExit("[confirm] set SOMNI_TOOL_LOOKUP=meaning (the pooled tries were made with it)")
    OUT.mkdir(parents=True, exist_ok=True)
    base = paths.base("")
    run("confirm-plain-1", [], base, 100)
    run("confirm-r1-1", [a.adapter], base, 100)
    run("confirm-r1-2", [a.adapter], base, 100)
    plain = tries("lookup-meaning") + tries("days3-d0-test") + tries("confirm-plain-1")
    trained = tries("days3-r1-test") + tries("confirm-r1-1") + tries("confirm-r1-2")
    from sim_days import kind
    probs = json.loads(TEST.read_text(encoding="utf-8"))
    kind_of = {x["id"]: kind(x["id"]) for x in probs}
    result = {"plain_tries": len(plain), "trained_tries": len(trained), "kinds": sorted(set(kind_of.values()))}
    for kind in [None, *sorted(set(kind_of.values()))]:
        pa, ta = by_request(plain, kind_of, kind), by_request(trained, kind_of, kind)
        point, lo, hi = interval(pa, ta)
        key = kind or "all"
        result[key] = {"plain": [sum(map(sum, pa.values())), sum(map(len, pa.values()))],
                       "trained": [sum(map(sum, ta.values())), sum(map(len, ta.values()))],
                       "diff": round(point, 3), "ci95": [round(lo, 3), round(hi, 3)]}
        print(f"[confirm] {key}: plain {result[key]['plain']} trained {result[key]['trained']} "
              f"diff {point:+.3f} (95% {lo:+.3f} .. {hi:+.3f})", flush=True)
    result["verdict"] = "real gain" if result["all"]["ci95"][0] > 0 else "no clear gain"
    print(f"[confirm] verdict: {result['verdict']}", flush=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
