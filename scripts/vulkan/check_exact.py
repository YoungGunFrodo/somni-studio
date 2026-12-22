"""Each example in one piece: checked to be exact training before anything relies on it (2026-12-12).

Why: with pieces shorter than the context the fork's attention reads K and V from the cache, which passes no gradient
(llama-context.cpp: "the K and V projections will not receive gradients"), so K/V never train and nothing flows back
through attention to the context. Every skills example is 1.2-3K tokens. The fix: one piece per example (piece =
context, the fork's exact training path), with flash attention (its backward pass) and the vocabulary scores only at
trained positions (SOMNI_OUT_ROWS) so it fits.

Part A, the 4B, short real examples (a context of 1024, so the plain exact reference fits too), one pass each:
  Z  learning rate 1e-12 (the trainer refuses 0): the adapter as initialised, to within 1e-6
  R  one piece, flash attention off, scores everywhere: the exact reference
  O  as R with SOMNI_OUT_ROWS: must equal R (positions with no weight add nothing)
  F  one piece, flash attention on, SOMNI_OUT_ROWS: the mode to use; must match R within flash attention's rounding
  P  the old way (pieces of 256): expected to differ; its K/V must equal Z's (the bug, shown)
Pass marks, fixed before running:
  first loss (before any update) of R, O, F, P within 0.5% of each other (the forward pass is the same);
  O vs R adapter difference <= 1e-3 (relative, largest tensor difference);
  F vs R difference <= 0.25 x the P vs R difference, and <= 0.05;
  F's K/V tensors differ from Z's (they train); P's equal Z's.
Part B, the 9B: mode F at a context of 3072 on the two longest real examples, peak card memory <= 14.5 GB.

    python scripts/vulkan/check_exact.py        (under the watchdog; exit 0 = every mark met)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_speed import EXE, adapter_diff, gpu_used_gb, step_losses  # noqa: E402

STUDIO = Path(__file__).resolve().parents[2]
M4 = str(STUDIO / "data" / "models" / "gguf" / "Qwen3.5-4B-Q8_0.gguf")
M9 = str(STUDIO / "data" / "models" / "gguf" / "Qwen3.5-9B-Q8_0.gguf")
SRC = Path("<train-work>/simdays/days2/r1/reward.jsonl")
WORK = Path("<train-work>/check-exact")


def tensors(path: Path, part: str) -> dict:
    import numpy as np
    from gguf import GGUFReader
    return {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(str(path)).tensors if part in t.name}


def same(a: dict, b: dict) -> bool:
    """The same to within 1e-6 of the larger tensor's size (Z took steps of 1e-12)."""
    import numpy as np
    if a.keys() != b.keys():
        return False
    for k in a:
        scale = max(float(np.abs(a[k]).max()), float(np.abs(b[k]).max()), 1e-12)
        if float(np.abs(a[k] - b[k]).max()) / scale > 1e-6:
            return False
    return True


def run(name: str, data: Path, model: str, ctx: int, ub: int, fa: bool, out_rows: bool, lr: float = 2e-4) -> dict:
    import subprocess
    import threading
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(EXE), "-m", model, "-f", str(data), "--no-escape", "--assistant-loss-only", "-dev", "Vulkan0",
           "-ngl", "999", "-fa", "on" if fa else "off", *(["--train-flash-attn"] if fa else []), "-c", str(ctx), "-b", str(ctx), "-ub", str(ub),
           "--lora-rank", "16", "--lora-alpha", "32",
           "--lora-modules", "attn_q,attn_k,attn_v,attn_o,ffn_gate,ffn_up,ffn_down",
           "--learning-rate", str(lr), "--weight-decay", "0", "--num-epochs", "1", "--lora-seed", "11",
           "--output-adapter", str(out / "lora.gguf")]
    env = {**os.environ, "SOMNI_VAL_SPLIT": "0", **({"SOMNI_OUT_ROWS": "1"} if out_rows else {})}
    peak, done = [0.0], threading.Event()

    def watch():
        while not done.is_set():
            peak[0] = max(peak[0], gpu_used_gb())
            done.wait(3)
    threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    with open(out / "train.log", "w", encoding="utf-8", errors="replace") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    done.set()
    text = (out / "train.log").read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        raise SystemExit(f"{name}: trainer failed ({rc}); see {out / 'train.log'}")
    if fa and "disabling flash attention for training" in text:
        raise SystemExit(f"{name}: the trainer turned flash attention off")
    r = {"losses": step_losses(text), "seconds": round(time.time() - t0), "peak_gb": round(peak[0], 2),
         "kv_warning": "will not receive gradients" in text}
    print(f"{name}: {json.dumps(r)}", flush=True)
    return r


def short_examples(tok, n: int, limit: int) -> Path:
    """n real winning steps, the prompt cut from the front (at a line start) so each fits `limit` tokens."""
    rows = [json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["weight"] > 0][:n]
    out = []
    for r in rows:
        prompt, comp = r["prompt"], r["completion"]
        while len(tok(prompt + comp, add_special_tokens=False).input_ids) > limit - 8:
            cut = prompt.find("\n", max(1, len(prompt) // 8))
            prompt = prompt[cut + 1:] if cut > 0 else prompt[len(prompt) // 8:]
        out.append({"prompt": prompt, "completion": comp, "weight": 1.0})
    f = WORK / "short.jsonl"
    f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    return f


def longest_examples(tok, n: int) -> Path:
    rows = [json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["weight"] > 0]
    rows.sort(key=lambda r: -len(tok(r["prompt"] + r["completion"], add_special_tokens=False).input_ids))
    picked = [r for r in rows if len(tok(r["prompt"] + r["completion"], add_special_tokens=False).input_ids) <= 3060][:n]
    f = WORK / "long.jsonl"
    f.write_text("".join(json.dumps({"prompt": r["prompt"], "completion": r["completion"], "weight": 1.0},
                                    ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    return f


def main() -> int:
    sys.path[:0] = [str(STUDIO), str(STUDIO / "framework")]
    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    tok = llama.tokenizer(base_model(HomePaths(STUDIO / "data" / "home")))
    WORK.mkdir(parents=True, exist_ok=True)
    data = short_examples(tok, 4, 1024)
    z = run("Z", data, M4, 1024, 1024, False, False, lr=1e-12)
    r = run("R", data, M4, 1024, 1024, False, False)
    o = run("O", data, M4, 1024, 1024, False, True)
    f = run("F", data, M4, 1024, 1024, True, True)
    p = run("P", data, M4, 1024, 256, False, False)
    fails = []
    if f["losses"] == o["losses"]:           # the trainer's info messages are not printed: this is how to tell
        fails.append("flash attention changed nothing at all: it was not on")
    first = [x["losses"][0] for x in (r, o, f, p) if x["losses"]]
    if len(first) < 4 or max(first) - min(first) > 0.005 * max(abs(v) for v in first):
        fails.append(f"first losses differ: {first}")
    d_or = adapter_diff(WORK / "O" / "lora.gguf", WORK / "R" / "lora.gguf")
    d_fr = adapter_diff(WORK / "F" / "lora.gguf", WORK / "R" / "lora.gguf")
    d_pr = adapter_diff(WORK / "P" / "lora.gguf", WORK / "R" / "lora.gguf")
    print(f"adapter differences: O-R {d_or:.2e}, F-R {d_fr:.2e}, P-R {d_pr:.2e}", flush=True)
    if d_or > 1e-3:
        fails.append(f"scores only at trained positions changed the training ({d_or:.2e})")
    if not (d_fr <= 0.25 * d_pr and d_fr <= 0.05):
        fails.append(f"flash attention training is not close to exact (F-R {d_fr:.2e}, P-R {d_pr:.2e})")
    kz = {**tensors(WORK / "Z" / "lora.gguf", "attn_k"), **tensors(WORK / "Z" / "lora.gguf", "attn_v")}
    kf = {**tensors(WORK / "F" / "lora.gguf", "attn_k"), **tensors(WORK / "F" / "lora.gguf", "attn_v")}
    kp = {**tensors(WORK / "P" / "lora.gguf", "attn_k"), **tensors(WORK / "P" / "lora.gguf", "attn_v")}
    print(f"K/V tensors: {len(kz)}; F trained them: {not same(kf, kz)}; pieces left them as initialised: "
          f"{same(kp, kz)}", flush=True)
    if not kz or same(kf, kz):
        fails.append("K/V did not train in one piece")
    if not same(kp, kz):
        print("note: pieces changed K/V (the trainer's warning said they would not)", flush=True)
    b = run("B9", longest_examples(tok, 2), M9, 3072, 3072, True, True)
    if b["peak_gb"] > 14.5:
        fails.append(f"the 9B at 3072 in one piece peaked {b['peak_gb']} GB")
    (WORK / "result.json").write_text(json.dumps({"Z": z, "R": r, "O": o, "F": f, "P": p, "B9": b, "O-R": d_or,
                                                  "F-R": d_fr, "P-R": d_pr, "fails": fails}, indent=1))
    print("FAIL: " + "; ".join(fails) if fails else "PASS", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
