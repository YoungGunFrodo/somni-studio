"""The weighted trainer's checks on the card, before any real run (docs/skills-loop.md, checks 2 and 3). Minutes, 4B.

2. Same as before: one example, the old build (<train-work>/fabric/build) and the weighted build (build-w) with
   no weight given: the losses must match (the weight defaults to 1 and the loss is then the old one).
3. Each way: the example repeated, two passes, weight +1 and weight -1. The trainer logs -w log p averaged over a
   pass: with +1 it is -log p, which must fall (the completion grew likelier); with -1 it is log p, which must fall
   too (the completion grew less likely).

    python scripts/vulkan/check_weights.py [--model C:/.../Qwen3.5-4B-Q8_0.gguf] [--data <train-work>/reward1/reward.jsonl]
Exit 0 when all pass. Run it with the watchdog on (scripts/experiments/gpu_watchdog.ps1).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

OLD = Path(r"<train-work>/fabric\build\bin\Release\llama-finetune-lora.exe")
NEW = Path(r"<train-work>/fabric\build-w\bin\Release\llama-finetune-lora.exe")
MODEL = r"C:/Users/you/somni-studio\data\models\gguf\Qwen3.5-4B-Q8_0.gguf"
LINE = re.compile(r"train: .*?data=(\d+)/(\d+) loss=([-0-9.]+)")


def pass_losses(log: str) -> list[float]:
    """The running loss at the end of each pass through the data."""
    out, last_n, last_loss = [], None, None
    for line in log.replace("\r", "\n").splitlines():
        m = LINE.search(line)
        if not m:
            continue
        n, loss = int(m.group(1)), float(m.group(3))
        if last_n is not None and n < last_n:
            out.append(last_loss)
        last_n, last_loss = n, loss
    if last_loss is not None:
        out.append(last_loss)
    return out


def step_losses(log: str) -> list[float]:
    """The running loss at each step, in order (one value per micro-batch)."""
    out, seen = [], set()
    for line in log.replace("\r", "\n").splitlines():
        m = LINE.search(line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(float(m.group(3)))
    return out


def train(exe: Path, model: str, data: Path, out: Path, epochs: int) -> list[float]:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), "-m", model, "-f", str(data), "--no-escape", "--assistant-loss-only", "-dev", "Vulkan0",
           "-ngl", "999", "-fa", "off", "-c", "2048", "-b", "2048", "-ub", "512", "--lora-rank", "16",
           "--lora-alpha", "32", "--lora-modules", "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down",
           "--learning-rate", "5e-4", "--weight-decay", "0", "--num-epochs", str(epochs), "--lora-seed", "11",
           "--output-adapter", str(out / "lora.gguf")]
    import os
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "SOMNI_VAL_SPLIT": "0"})
    (out / "train.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode != 0:
        raise SystemExit(f"trainer failed ({done.returncode}): see {out / 'train.log'}")
    return pass_losses(done.stdout + done.stderr)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--data", default="<train-work>/reward1/reward.jsonl")
    p.add_argument("--work", default="<train-work>/checkw")
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    # one short example (prompt and completion well inside 1,024 tokens)
    ex = min(rows, key=lambda r: len(r["prompt"]) + len(r["completion"]))
    plain = {"prompt": ex["prompt"], "completion": ex["completion"]}

    def write(name: str, row: dict, copies: int) -> Path:
        f = work / f"{name}.jsonl"
        f.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for _ in range(copies)), encoding="utf-8")
        return f
    ok = True
    old = train(OLD, a.model, write("plain", plain, 4), work / "old", 1)
    new = train(NEW, a.model, work / "plain.jsonl", work / "new", 1)
    # Step by step on the steps both ran: the old build ignores SOMNI_VAL_SPLIT and keeps one example back, so its
    # pass is shorter and its pass loss is over different data (2026-12-12: 0.267 vs 0.184, yet every shared step equal).
    so = step_losses((work / "old" / "train.log").read_text(encoding="utf-8", errors="replace"))
    sn = step_losses((work / "new" / "train.log").read_text(encoding="utf-8", errors="replace"))
    k = min(len(so), len(sn))
    same = k > 4 and all(abs(x - y) <= 1e-3 * max(1.0, abs(x)) for x, y in zip(so[:k], sn[:k]))
    print(f"2. no weight, old vs new build, {k} shared steps: {so[:k]} vs {sn[:k]}: {'SAME' if same else 'DIFFERENT'}")
    ok &= same
    up = train(NEW, a.model, write("up", {**plain, "weight": 1.0}, 6), work / "up", 2)
    down = train(NEW, a.model, write("down", {**plain, "weight": -1.0}, 6), work / "down", 2)
    rose = len(up) >= 2 and up[1] < up[0]
    fell = len(down) >= 2 and down[1] < down[0]
    print(f"3. weight +1, -log p by pass: {up}: {'likelier' if rose else 'NOT likelier'}")
    print(f"   weight -1,  log p by pass: {down}: {'less likely' if fell else 'NOT less likely'}")
    ok &= rose and fell
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
