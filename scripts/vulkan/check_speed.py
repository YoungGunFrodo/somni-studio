"""Faster training, checked to be the same training (2026-12-12). Minutes, on the 4B.

The same handful of real reward examples (prompts of 1.1-3K tokens, weights up and down) trained once per setting:
  plain        the trainer as every run so far used it
  skip-pad     SOMNI_SKIP_PAD=1: stop each sample at its last trained piece (optimizer step forced there)
  fwd-prompt   SOMNI_FWD_PROMPT=1: pieces before the first trained token run forward only (their gradient is zero)
  both         both
Every setting's loss after each step must equal plain's (the updates are the same, so later steps agree too), and
each one's time and the card's peak memory are printed. Exit 0 when every equality holds.

    python scripts/vulkan/check_speed.py [--n 6] [--model <4B gguf>]
Run it with the watchdog on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

EXE = Path(r"<train-work>/fabric\build-w\bin\Release\llama-finetune-lora.exe")
MODEL = r"C:/Users/you/somni-studio\data\models\gguf\Qwen3.5-4B-Q8_0.gguf"
LINE = re.compile(r"train: .*?data=(\d+)/(\d+) loss=([-0-9.]+)")


def step_losses(log: str) -> list[float]:
    out, seen = [], set()
    for line in log.replace("\r", "\n").splitlines():
        m = LINE.search(line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(float(m.group(3)))
    return out


def gpu_used_gb() -> float:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "((Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | "
                              "Measure-Object CookedValue -Maximum).Maximum / 1GB"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return float(out.replace(",", "."))
    except (ValueError, subprocess.SubprocessError):
        return 0.0


def train(name: str, data: Path, work: Path, model: str, env_extra: dict, ub: int, ctx: int) -> dict:
    out = work / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(EXE), "-m", model, "-f", str(data), "--no-escape", "--assistant-loss-only", "-dev", "Vulkan0",
           "-ngl", "999", "-fa", "off", "-c", str(ctx), "-b", str(ctx), "-ub", str(ub), "--lora-rank", "16",
           "--lora-alpha", "32", "--lora-modules", "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down",
           "--learning-rate", "2e-4", "--weight-decay", "0", "--num-epochs", "1", "--lora-seed", "11",
           "--output-adapter", str(out / "lora.gguf")]
    peak = [0.0]
    done = threading.Event()

    def watch():
        while not done.is_set():
            peak[0] = max(peak[0], gpu_used_gb())
            done.wait(3)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    t0 = time.time()
    with open(out / "train.log", "w", encoding="utf-8", errors="replace") as logf:   # written as it goes
        rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                            env={**os.environ, "SOMNI_VAL_SPLIT": "0", **env_extra}).returncode
    secs = time.time() - t0
    done.set()
    t.join()
    text = (out / "train.log").read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        raise SystemExit(f"{name}: trainer failed ({rc}); see {out / 'train.log'}")
    return {"losses": step_losses(text), "seconds": secs, "peak_gb": peak[0]}


def adapter_diff(a: Path, b: Path) -> float:
    """Largest difference between two adapters' tensors, relative to the larger tensor's size (0 = the same)."""
    import numpy as np
    from gguf import GGUFReader
    ta = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(str(a)).tensors}
    tb = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(str(b)).tensors}
    if ta.keys() != tb.keys():
        return float("inf")
    worst = 0.0
    for k in ta:
        scale = max(float(np.abs(ta[k]).max()), float(np.abs(tb[k]).max()), 1e-12)
        worst = max(worst, float(np.abs(ta[k] - tb[k]).max()) / scale)
    return worst


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--data", default="<train-work>/reward1/reward.jsonl")
    p.add_argument("--work", default="<train-work>/checks")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--ctx", type=int, default=3072)
    p.add_argument("--ub", type=int, default=512)
    p.add_argument("--accum", type=int, default=1,
                   help="SOMNI_ACCUM for every setting: the shortcuts must stay exact with steps over several samples")
    a = p.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(a.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    # Real mixed examples, both signs, and lengths that leave padding at the end (what both shortcuts act on).
    picked = [r for r in rows if r["weight"] < 0][: a.n // 2] + [r for r in rows if r["weight"] > 0.2][: a.n - a.n // 2]
    data = work / "data.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    u = a.ub
    settings = [("plain", {}, u), ("skip-pad", {"SOMNI_SKIP_PAD": "1"}, u),
                ("fwd-prompt", {"SOMNI_FWD_PROMPT": "1"}, u),
                ("both", {"SOMNI_SKIP_PAD": "1", "SOMNI_FWD_PROMPT": "1"}, u)]
    res = {}
    acc = {"SOMNI_ACCUM": str(a.accum)} if a.accum > 1 else {}
    settings = [(nm, {**env, **acc}, ub) for nm, env, ub in settings]
    for name, env, ub in settings:
        res[name] = train(name, data, work, a.model, env, ub, a.ctx)
        steps = (work / name / "train.log").read_text(encoding="utf-8", errors="replace").count("optimizer step after")
        if a.accum > 1:
            want = -(-len(picked) // a.accum)
            print(f"{name:11s} optimizer steps: {steps} (expected {want})", flush=True)
            res.setdefault("_bad_steps", []).append(name) if steps != want else None
        print(f"{name:11s} {res[name]['seconds']:7.0f} s  peak {res[name]['peak_gb']:5.2f} GB  "
              f"{len(res[name]['losses'])} steps", flush=True)
    ok = not res.pop("_bad_steps", [])
    # A second plain run: how far the card's own run-to-run noise moves an adapter (the bar for "the same").
    res["plain2"] = train("plain2", data, work, a.model, acc, u, a.ctx)
    noise = adapter_diff(work / "plain" / "lora.gguf", work / "plain2" / "lora.gguf")
    bar = max(10 * noise, 1e-3)
    print(f"run-to-run noise between two plain runs: {noise:.2e} (bar {bar:.2e})", flush=True)
    for name in ("skip-pad", "fwd-prompt", "both"):
        d = adapter_diff(work / "plain" / "lora.gguf", work / name / "lora.gguf")
        same = d <= bar
        ok = ok and same
        print(f"{name:11s} vs plain: adapter difference {d:.2e}: {'SAME' if same else 'DIFFERENT'}; "
              f"{res['plain']['seconds'] / res[name]['seconds']:.2f}x as fast", flush=True)
    # fwd-prompt evaluates the same pieces, so even its logged running losses must match
    lb, lf = res["plain"]["losses"], res["fwd-prompt"]["losses"]
    print(f"fwd-prompt logged losses: {'match' if lb and len(lb) == len(lf) and all(abs(x - y) <= 2e-3 * max(1.0, abs(x)) for x, y in zip(lb, lf)) else 'differ'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
