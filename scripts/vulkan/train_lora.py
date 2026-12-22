"""Run the Vulkan LoRA trainer (Tether's llama.cpp fork, built at <train-work>/fabric) so it can be paused.

The trainer saves a checkpoint every --save-steps steps. When data\\PAUSE appears (the user, or gpu_watchdog.ps1 on a
hot card) the trainer is stopped; when it goes, training goes on from the last checkpoint (--auto-resume). Settings
default to Somni's PyTorch trainer's (rank 16, alpha 32, lr 2e-4, no weight decay, attention + MLP, answer-only loss).

    python scripts/vulkan/train_lora.py --model X.gguf --data train.jsonl --out <train-work>/run [--epochs 3]

Data lines are {"prompt", "completion"} with an optional "weight" (scripts/reward_dataset.py): the trainer (the build
in build-w, patched: scripts/vulkan/fabric-somni.patch) trains -w log p, so a negative weight pushes a completion down.
Reward-weighted data is trained one pass (--epochs 1): every example on the model that made it.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAUSE = ROOT / "data" / "PAUSE"
sys.path.insert(0, str(ROOT))
from somni_studio.lab import paths as lab_paths  # noqa: E402
sys.path.insert(0, str(ROOT / "framework"))
from sleepai.models.llamacpp_trainer import shuffled_passes  # noqa: E402

EXE = lab_paths.trainer_exe()          # this install's trainer (the home's config.json, or tools/vulkan-trainer/bin)


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def auto_ubatch(ctx: int, budget: int = 512 * 2048) -> int:
    """Training memory grows with piece x context: keep it at what was measured to fit."""
    ub = 512
    while ub > 128 and ub * ctx > budget:
        ub //= 2
    return min(ub, ctx)


KEEP_CHECKPOINTS = 2


def prune_checkpoints(ckpt: Path, keep: int = KEEP_CHECKPOINTS) -> int:
    """Keep only the newest `keep` checkpoints saved whole (model, optimizer and metadata present). The fork keeps
    every one (334 MB each for the 9B, one per 10 steps): on 2026-12-13 they filled D: (217 GB) and a round stopped.
    Resuming needs only the newest. Returns how many were removed."""
    import shutil
    if not ckpt.exists():
        return 0
    whole = sorted(d for d in ckpt.glob("checkpoint_step_*")
                   if all((d / f).exists() for f in ("model.gguf", "optimizer.gguf", "metadata.txt")))
    gone = 0
    for d in whole[:-keep] if keep else whole:
        shutil.rmtree(d, ignore_errors=True)
        gone += 1
    return gone


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--ubatch", type=int, default=0,
                   help="piece size; 0: the largest power of two with piece x context <= 512 x 2048 (measured to fit "
                        "the 9B on 16 GB: 512 at 2048, 256 at 3072 peaks 14.1 GB with the desktop)")
    p.add_argument("--modules", default="attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down")
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--device", default=lab_paths.trainer_device(),
                   help="llama.cpp device (e.g. Vulkan0); empty lets llama.cpp choose")
    p.add_argument("--exe", default=str(EXE))
    p.add_argument("--from-adapter", default="", help="go on training this adapter (the night before's)")
    p.add_argument("--val-split", type=float, default=0.05,
                   help="share held back to measure (the fork's own 5%%); 0 trains on everything")
    p.add_argument("--accum", type=int, default=1,
                   help="tries per optimizer step (SOMNI_ACCUM; gradients summed); 1 is one step per example")
    p.add_argument("--warmup-ratio", type=float, default=0.0, help="share of steps the learning rate warms up over")
    p.add_argument("--scheduler", default="constant", choices=["constant", "cosine", "linear"])
    p.add_argument("--fwd-prompt", action="store_true",
                   help="pieces before the first trained token run forward only (SOMNI_FWD_PROMPT; check_speed.py)")
    p.add_argument("--skip-pad", action="store_true",
                   help="skip a sample's padding pieces (SOMNI_SKIP_PAD; check it on the card before relying on it)")
    p.add_argument("--one-piece", action="store_true",
                   help="each example in one piece (piece = context): exact gradients through attention's K/V and "
                        "across the whole example, with flash attention (its backward pass) and the vocabulary scores "
                        "only at trained positions (SOMNI_OUT_ROWS) so it fits; check_exact.py before relying on it")
    a = p.parse_args()
    if a.one_piece:
        a.ubatch = a.ctx

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"
    adapter = out / "lora.gguf"
    # every pass in its own shuffled order, written out and trained as one pass (shuffled_passes says why)
    data = out / "train.shuffled.jsonl"
    # The fork holds back the file's tail to measure (SOMNI_VAL_SPLIT); that tail stays the same examples, once,
    # after the shuffled passes, and the share is set so exactly those are held back.
    lines = [x + "\n" for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    n_val = int(len(lines) * a.val_split) if a.val_split > 0 else 0
    train_lines, val_lines = lines[:len(lines) - n_val], lines[len(lines) - n_val:]
    passes = shuffled_passes(train_lines, a.epochs, out.name)
    data.write_text("".join(passes + val_lines), encoding="utf-8")
    val_share = n_val / (len(passes) + n_val) if n_val else 0.0
    cmd = [str(a.exe), "-m", a.model, "-f", str(data), "--no-escape", "--assistant-loss-only",
           *(["-dev", a.device] if a.device else []), "-ngl", "999", "-fa", "on" if a.one_piece else "off",
           *(["--train-flash-attn"] if a.one_piece else []),   # without it training turns flash attention off
           "-c", str(a.ctx), "-b", str(a.ctx), "-ub", str(a.ubatch or auto_ubatch(a.ctx)),
           "--lora-rank", str(a.rank), "--lora-alpha", str(2 * a.rank), "--lora-modules", a.modules,
           "--learning-rate", str(a.lr), "--lr-scheduler", a.scheduler, "--warmup-ratio", str(a.warmup_ratio),
           "--weight-decay", "0", "--num-epochs", "1", "--lora-seed", "11",
           "--checkpoint-save-steps", str(a.save_steps), "--checkpoint-save-dir", str(ckpt),
           "--auto-resume", "--output-adapter", str(adapter),
           *(["--lora", a.from_adapter] if a.from_adapter else [])]
    log = out / "train.log"
    while True:
        while PAUSE.exists():
            time.sleep(5)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== start {time.strftime('%H:%M:%S')}: {' '.join(cmd)}\n")
            f.flush()
            env = {**os.environ, "SOMNI_VAL_SPLIT": repr(val_share), **({"SOMNI_SKIP_PAD": "1"} if a.skip_pad else {}),
                   **({"SOMNI_FWD_PROMPT": "1"} if a.fwd_prompt else {}),
                   **({"SOMNI_ACCUM": str(a.accum)} if a.accum > 1 else {}),
                   **({"SOMNI_OUT_ROWS": "1"} if a.one_piece else {})}
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            paused = False
            while proc.poll() is None:
                if PAUSE.exists():
                    kill_tree(proc.pid)
                    proc.wait()
                    paused = True
                    f.write(f"\n=== paused {time.strftime('%H:%M:%S')} (data/PAUSE); resumes from the last checkpoint\n")
                    break
                time.sleep(2)
                if int(time.time()) % 60 < 2:
                    prune_checkpoints(ckpt)
        if paused:
            continue
        if adapter.exists():
            prune_checkpoints(ckpt, keep=0)              # done: the adapter is saved, nothing left to resume
        else:
            prune_checkpoints(ckpt)
        print(f"trainer exited {proc.returncode}; adapter {adapter if adapter.exists() else '(none)'}", flush=True)
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
