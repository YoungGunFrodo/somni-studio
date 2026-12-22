"""Batched training counted right, and a resume that is exact (2026-12-13). Minutes, on the 4B.

Found on 2026-12-13: (1) the LR schedule counted one step per sample while SOMNI_ACCUM=k makes one optimizer step per
k samples, so the 4% warmup lasted ~31% of training and the linear decay barely started; (2) a resume used the
optimizer's iteration count as the sample position (k times too small) and restarted a pass with a half-trained
adapter; (3) every pass skipped its first sample (resume_batch 0 meant "start at 1"). The trainer now counts optimizer
steps, saves checkpoints only right after one (with samples_done) and resumes from there.

Checks, on short real wins examples with the settings the rounds use (accum, skip-pad, fwd-prompt, pieces):
  A. one run, uninterrupted: the first piece of each pass is piece 1 (no sample skipped); the scheduler's total steps
     equal the optimizer steps the trainer actually takes
  B. the same run stopped after its first checkpoint, then resumed: the adapter equals A's (difference 0)
Exit 0 when all hold. Run it with the watchdog on.

    python scripts/vulkan/check_resume.py [--n 10] [--accum 4] [--epochs 2]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_speed import EXE, MODEL, adapter_diff  # noqa: E402

FIRST = re.compile(r"train: .*?data=(\d+)/(\d+)")


def cmd(data: Path, out: Path, a, ub: int) -> list[str]:
    return [str(EXE), "-m", a.model, "-f", str(data), "--no-escape", "--assistant-loss-only", "-dev", "Vulkan0",
            "-ngl", "999", "-fa", "off", "-c", str(a.ctx), "-b", str(a.ctx), "-ub", str(ub), "--lora-rank", "16",
            "--lora-alpha", "32", "--lora-modules", "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down",
            "--learning-rate", "4e-5", "--weight-decay", "0", "--num-epochs", str(a.epochs), "--lora-seed", "11",
            "--lr-scheduler", "linear", "--warmup-ratio", "0.04",
            "--checkpoint-save-steps", "1", "--checkpoint-save-dir", str(out / "checkpoints"), "--auto-resume",
            "--output-adapter", str(out / "lora.gguf")]


def env(a) -> dict:
    return {**os.environ, "SOMNI_VAL_SPLIT": "0", "SOMNI_ACCUM": str(a.accum), "SOMNI_SKIP_PAD": "1",
            "SOMNI_FWD_PROMPT": "1"}


def run(c: list[str], log: Path, e: dict, stop_at_checkpoint: Path | None = None) -> int:
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT, env=e)
        while p.poll() is None:
            if stop_at_checkpoint and stop_at_checkpoint.exists() and any(
                    (d / "metadata.txt").exists() and (d / "optimizer.gguf").exists()
                    for d in stop_at_checkpoint.glob("checkpoint_step_*")):
                time.sleep(3)                                    # let the save finish writing
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                p.wait()
                return -1
            time.sleep(0.5)
        return p.returncode


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--data", default="<train-work>/simdays/days2/r2/wins.jsonl")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--ctx", type=int, default=3072)
    p.add_argument("--work", default="<train-work>/check-resume")
    a = p.parse_args()
    from train_lora import auto_ubatch
    ub = auto_ubatch(a.ctx)
    work = Path(a.work)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    rows = [json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows.sort(key=lambda r: len(json.dumps(r)))                 # the shortest: minutes, not hours
    data = work / "data.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[: a.n]), encoding="utf-8")
    ok = True

    A = work / "A"
    A.mkdir()
    if run(cmd(data, A, a, ub), A / "train.log", env(a)) != 0:
        raise SystemExit(f"A: trainer failed; see {A / 'train.log'}")
    text = (A / "train.log").read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    firsts = []
    prev = None
    for line in text.splitlines():
        m = FIRST.search(line)
        if m:
            d = int(m.group(1))
            if prev is None or d < prev:
                firsts.append(d)
            prev = d
    pps = a.ctx // ub
    total = re.search(r"total_steps=(\d+)", text)
    steps = len(re.findall(r"optimizer step after sample", text))
    print(f"A: each pass's first piece {firsts} (pieces per sample {pps}); scheduler total_steps "
          f"{total.group(1) if total else '?'}; optimizer steps taken {steps}")
    if not firsts or any(f > pps for f in firsts):
        print("FAIL: a pass did not start at its first sample")
        ok = False
    if not total or int(total.group(1)) != steps:
        print("FAIL: the schedule's steps differ from the optimizer steps taken")
        ok = False

    B = work / "B"
    B.mkdir()
    rc = run(cmd(data, B, a, ub), B / "train.log", env(a), stop_at_checkpoint=B / "checkpoints")
    if rc == -1:
        meta = sorted((B / "checkpoints").glob("checkpoint_step_*"))[-1] / "metadata.txt"
        print(f"B: stopped after a checkpoint ({meta.read_text(encoding='utf-8').split()[-1]}); resuming")
        if run(cmd(data, B, a, ub), B / "train.log", env(a)) != 0:
            raise SystemExit(f"B: resumed trainer failed; see {B / 'train.log'}")
    else:
        print("FAIL: B finished before any checkpoint was saved")
        ok = False
    d = adapter_diff(A / "lora.gguf", B / "lora.gguf") if (B / "lora.gguf").exists() else float("inf")
    print(f"B: stopped + resumed vs uninterrupted: difference {d:.3g}")
    if d > 1e-6:
        print("FAIL: the resumed adapter differs")
        ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
