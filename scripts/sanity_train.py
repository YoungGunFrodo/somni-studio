"""Does training lock in what the model already does? The sanity check under every skill sleep (2026-12-10).

Seven skill layers (k1-k8, the first sleep) were trained and none clearly beat the plain model, and the link under
all of them was never tested on its own: does training on the model's own wins make those wins reliable? If it
cannot even do that, no lesson design will help, and the training itself is what to fix.

  1. before   the plain model, `--tries` sampled tries (temperature 0.7) on every problem the practice run won,
              and on `--others` problems it never solved (to see side effects)
  2. train    one small layer per arm on the practice run's wins only (format auto, its own thoughts), `--epochs`
                - default:  Somni's default layers (attention in 8 of Qwen3.5-9B's 32 layers, every MLP)
                - deltanet: those plus the DeltaNet projections of the other 24 (in_proj_qkv, in_proj_z, out_proj)
  3. after    the same tries with each layer

Passes when the won problems become reliable (their sampled pass rate rises well above "before") and the others do
not fall. Pausable and resumable (lab/jobs; each step's results kept in results-<name>.json).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/sanity_train.py --from pilot2 [--base <model>]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

OUT = paths.TEACH / "sanity"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"
ARMS = {"default": [], "deltanet": ["in_proj_qkv", "in_proj_z", "out_proj"]}


def rate(name: str, ids: set[str]) -> tuple[int, int]:
    part = paths.PRACTICE / f"own-{name}.partial.jsonl"
    turns = [json.loads(x) for x in part.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if part.exists() else []
    turns = [t for t in turns if t["id"] in ids]
    return sum(bool(t["passed"]) for t in turns), len(turns)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="src", default="pilot2", help="the own-practice run whose wins are trained")
    p.add_argument("--name", default="")
    p.add_argument("--base", default=None)
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--others", type=int, default=10)
    p.add_argument("--epochs", type=int, default=3)
    # 2026-12-10: 9B training crashed the card 5 of 6 times; the run that lived (12-04) had short examples and ~8 GB.
    # These keep a sanity run as close to that as an agent's steps allow (the system prompt and tools are ~1.4K).
    p.add_argument("--skip-over", type=int, default=2048, help="leave out training examples this long or longer")
    p.add_argument("--vram-fraction", type=float, default=0.6, help="of the card the trainer may plan for")
    p.add_argument("--arms", nargs="*", default=["default"], help=f"which of {list(ARMS)} to train")
    a = p.parse_args()
    name = a.name or f"sanity-{a.src}"
    base = paths.base(a.base)
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / f"results-{name}.json"
    r = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}

    def save():
        results.write_text(json.dumps(r, indent=1), encoding="utf-8")
    turns = json.loads((paths.PRACTICE / f"turns-own-{a.src}.json").read_text(encoding="utf-8"))
    won = sorted({t["id"] for t in turns if t.get("passed")})
    lost = sorted({t["id"] for t in turns} - set(won))
    others = sorted(random.Random(7).sample(lost, min(a.others, len(lost))))
    r.update(won=won, others=others, base=base)
    save()
    if not won:
        r["stopped"] = "the practice run won nothing: nothing to train"
        save()
        return 1
    ids = won + others

    def measure(label: str, lora: list[str]) -> None:
        if label in r:
            return
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", f"{name}-{label}", "--all-tries",
                  "--temps", *(["0.7"] * a.tries), "--chunk", "10", "--rounds", "30", "--minutes", "15",
                  "--home", str(HOME), "--base", base, "--lora", *lora, "--only", *ids],
                 OUT / f"{name}-{label}.log", cwd=STUDIO, mode="a")
        part = paths.PRACTICE / f"own-{name}-{label}.partial.jsonl"
        tried = sum(1 for x in part.read_text(encoding="utf-8").splitlines() if x.strip()) if part.exists() else 0
        if tried < len(ids) * a.tries:
            # 2026-12-11: Windows Update restarted the PC mid-measurement; the killed run was read as finished and
            # "before" was 2 rounds of 3. A measurement counts only when every try is there.
            raise SystemExit(f"[sanity] {label}: {tried} of {len(ids) * a.tries} tries; run again to finish it")
        r[label] = {"won": rate(f"{name}-{label}", set(won)), "others": rate(f"{name}-{label}", set(others))}
        save()
        print(f"[sanity] {label}: won problems {r[label]['won']}, others {r[label]['others']}", flush=True)

    # Training first: if the card is going to fail, it fails while someone is watching, before the hour of measuring.
    for arm, targets in ((k, v) for k, v in ARMS.items() if k in a.arms):
        gguf = paths.PRACTICE / f"{name}-{arm}" / "peft" / "lora-0.gguf"
        if not gguf.exists():
            for attempt in range(6):
                jobs.wait_for_gpu()
                log = jobs.run([paths.PY, "-u", "scripts/practice.py", "train", "--turns", f"own-{a.src}",
                                "--name", f"{name}-{arm}", "--per-case", "1", "--epochs", str(a.epochs),
                                "--base", base, "--format", "auto", "--skip-over", str(a.skip_over),
                                *(["--targets", *targets] if targets else [])],
                               OUT / f"{name}-train-{arm}-{attempt}.log", cwd=STUDIO,
                               env={"SOMNI_TRAIN_VRAM_FRACTION": str(a.vram_fraction)})
                if gguf.exists() or "ResumableStop" not in log:
                    break
            r[f"train-{arm}"] = next((x for x in log.splitlines() if "cases solved; examples" in x), "")
            save()
        if not gguf.exists():
            r[f"error-{arm}"] = "training made no adapter (see its log)"
            save()
            continue
    measure("before", [])
    for arm in (k for k in ARMS if k in a.arms):
        gguf = paths.PRACTICE / f"{name}-{arm}" / "peft" / "lora-0.gguf"
        if gguf.exists():
            measure(f"after-{arm}", [str(gguf)])
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
