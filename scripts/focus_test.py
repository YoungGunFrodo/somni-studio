"""Can sleep teach a skill the model has only sometimes? The focused test (2026-12-11).

The sanity check (docs/experiments.md) trained on wins the model already makes 83% of the time, from greedy tries:
nothing to correct, and nothing changed. This one takes the skill the pilots missed most, looking for a tool before
saying "I can't" (scripts/lessons/focus/make_tools_first.py: 60 practice requests, 20 held back), and trains only on
wins the model makes rarely.

  1. base     the plain model, `--tries` sampled tries (temperature 0.7) on all 80 requests
  2. pick     practice requests it won 1 to `--max-won` times of `--tries`: its rare wins are the training
  3. train    a layer on those wins (format auto, its own thoughts and words), the settings that did not crash the
              card (docs/gpu-crashes.md: examples under 2,048 tokens, 0.6 of the card)
  4. after    the same tries with the layer on: the 20 held-back requests (did the habit carry to new ones?) and
              the picked ones (did the rare wins become common?)

Passes when the held-back pass rate rises and the "nothing is needed" rows do not fall (looking things up blindly
is not the skill). Pausable and resumable; each step's results kept in results-<name>.json.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/focus_test.py [--name focus1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

OUT = paths.TEACH / "focus"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"
FOCUS = STUDIO / "scripts" / "lessons" / "focus"
TRAIN, TEST = FOCUS / "tools_first.json", FOCUS / "tools_first_test.json"


def tries_of(name: str) -> list[dict]:
    part = paths.PRACTICE / f"own-{name}.partial.jsonl"
    return [json.loads(x) for x in part.read_text(encoding="utf-8").splitlines() if x.strip()] if part.exists() else []


def kind(pid: str) -> str:
    """tool (a tool can do it), cannot (nothing can), plain (nothing is needed)."""
    return "cannot" if pid.startswith("tf-no-") else "plain" if pid.startswith("tf-plain-") else "tool"


def table(tries: list[dict], ids: set[str]) -> dict:
    out = {}
    for k in ("tool", "cannot", "plain"):
        x = [t for t in tries if t["id"] in ids and kind(t["id"]) == k]
        out[k] = [sum(bool(t["passed"]) for t in x), len(x)]
    x = [t for t in tries if t["id"] in ids]
    out["all"] = [sum(bool(t["passed"]) for t in x), len(x)]
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="focus1")
    p.add_argument("--base", default=None)
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--max-won", type=int, default=3, help="a practice request counts as rare up to this many wins")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--skip-over", type=int, default=2048)
    p.add_argument("--vram-fraction", type=float, default=0.6)
    p.add_argument("--targets", nargs="*", default=[], help="extra LoRA targets (e.g. the DeltaNet projections)")
    p.add_argument("--adapter", default="", help="a LoRA GGUF trained elsewhere (scripts/vulkan/train_lora.py): "
                                                 "measured instead of training one here")
    p.add_argument("--label", default="after", help="the results key for this adapter's measurement")
    a = p.parse_args()
    base = paths.base(a.base)
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / f"results-{a.name}.json"
    r = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}

    def save():
        results.write_text(json.dumps(r, indent=1), encoding="utf-8")
    train_rows = json.loads(TRAIN.read_text(encoding="utf-8"))
    test_ids = {x["id"] for x in json.loads(TEST.read_text(encoding="utf-8"))}
    train_ids = {x["id"] for x in train_rows}
    r["model"] = base

    def measure(label: str, files: list[Path], ids: set[str], lora: list[str]) -> None:
        if label in r:
            return
        name = f"{a.name}-{label}"
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", name, "--all-tries",
                  "--temps", *(["0.7"] * a.tries), "--chunk", "40", "--rounds", "8", "--minutes", "4",
                  "--home", str(HOME), "--base", base, "--lora", *lora, "--problems", *map(str, files),
                  *(["--only", *sorted(ids)] if ids else [])],
                 OUT / f"{name}.log", cwd=STUDIO, mode="a")
        got = tries_of(name)
        want = (len(ids) if ids else sum(len(json.loads(f.read_text(encoding="utf-8"))) for f in files)) * a.tries
        if len(got) < want:
            # A killed run comes back like a finished one (2026-12-11, a Windows Update restart): count the tries.
            raise SystemExit(f"[focus] {label}: {len(got)} of {want} tries; run again to finish it")
        r[label] = {"test": table(got, test_ids), "practice": table(got, train_ids)}
        save()
        print(f"[focus] {label}: {json.dumps(r[label])}", flush=True)

    measure("base", [TRAIN, TEST], set(), [])
    if "picked" not in r:
        base_tries = tries_of(f"{a.name}-base")
        won = {pid: sum(bool(t["passed"]) for t in base_tries if t["id"] == pid) for pid in train_ids}
        r["won_of_tries"] = won
        r["picked"] = sorted(pid for pid, n in won.items() if 1 <= n <= a.max_won)
        save()
        print(f"[focus] picked {len(r['picked'])} practice requests won 1-{a.max_won} of {a.tries}", flush=True)
    if not r["picked"]:
        r["stopped"] = "no practice request was won rarely: nothing to train"
        save()
        return 1
    gguf = Path(a.adapter) if a.adapter else paths.PRACTICE / f"{a.name}-train" / "peft" / "lora-0.gguf"
    if a.adapter:
        r.setdefault("adapters", {})[a.label] = str(gguf)
    if not gguf.exists() and not a.adapter:
        turns = [t for t in tries_of(f"{a.name}-base") if t["id"] in set(r["picked"])]
        (paths.PRACTICE / f"turns-own-{a.name}-picked.json").write_text(json.dumps(turns, default=str),
                                                                       encoding="utf-8")
        jobs.wait_for_gpu()
        log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", f"own-{a.name}-picked",
                        "--name", f"{a.name}-train", "--per-case", str(a.tries), "--epochs", str(a.epochs),
                        "--base", base, "--format", "auto", "--skip-over", str(a.skip_over),
                        *(["--targets", *a.targets] if a.targets else [])],
                       OUT / f"{a.name}-train.log", cwd=STUDIO,
                       env={"SOMNI_TRAIN_VRAM_FRACTION": str(a.vram_fraction)})
        r["train"] = next((x for x in log.splitlines() if "cases solved; examples" in x), "")
        save()
    if not gguf.exists():
        r["stopped"] = "training made no layer (see its log)"
        save()
        return 1
    measure(a.label, [TRAIN, TEST], test_ids | set(r["picked"]), [str(gguf)])
    b, f = r["base"], r[a.label]
    print(f"[focus] held back: {b['test']['all'] if isinstance(b, dict) else '?'} -> {f['test']['all']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
