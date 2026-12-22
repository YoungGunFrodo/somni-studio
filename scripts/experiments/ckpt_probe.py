"""Why does the 9B cost 4.3 MB of VRAM a training token with gradient checkpointing on? (2026-12-04)

The transfer sleep measured 4.29 MB a token at 64 and 128 tokens both before and after it turned checkpointing on,
so long examples train in 128-token windows. On the CPU, a tiny Qwen3.5 with Somni's expert layers saves 98% less
with checkpointing (265 -> 5 MB at 512 tokens), so something on the GPU path differs: the 4-bit layers, the
multimodal wrapper, or memory that is not activations. This loads the 9B at 4 bits as the trainer does, adds one
expert, and measures at 128 and 512 tokens, checkpointing off and on: the peak VRAM a forward+backward adds, and the
bytes autograd saves in the forward. Small (at most 512 tokens, one sequence), capped like training.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/ckpt_probe.py
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]

import torch  # noqa: E402

from sleepai.models.experts import DEFAULT_TARGETS, add_expert, chunked_vocab_loss, wrap  # noqa: E402
from sleepai.models.hf import load_kwargs  # noqa: E402
from sleepai.resources import cap_vram  # noqa: E402

BASE = str(sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-9B" / "snapshots")
                  .iterdir())[-1])
OUT = STUDIO / "data" / "home" / "teach" / "ckpt-probe.json"


def measure(model, length: int) -> dict:
    ids = torch.randint(1000, 50000, (1, length), device="cuda")
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    saved = [0]

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = model.model(input_ids=ids).last_hidden_state[:, :-1]
    t = ids[:, 1:].reshape(-1)
    loss = chunked_vocab_loss(model.lm_head, h.reshape(-1, h.size(-1)), t).mean()
    after_fwd = torch.cuda.max_memory_allocated() - before
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    model.zero_grad(set_to_none=True)
    return {"tokens": length, "saved_mb": round(saved[0] / 2**20, 1), "peak_fwd_mb": round(after_fwd / 2**20, 1),
            "peak_mb": round(peak / 2**20, 1), "mb_per_token": round(peak / 2**20 / length, 2)}


def main() -> int:
    from somni_studio.lab import jobs
    jobs.wait_for_gpu()                    # never beside a game
    cap_vram(0.8)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(BASE, low_cpu_mem_usage=True, device_map="cuda",
                                                 **load_kwargs("cuda", torch.bfloat16, 4))
    print(f"[probe] {type(model).__name__}, model {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    ctx = {"record": False, "gates": []}
    wrapped = wrap(model, DEFAULT_TARGETS, ctx)
    add_expert(wrapped, 8, 16.0, 0.0)
    model.train()
    out = {"model": type(model).__name__, "wrapped": len(wrapped), "runs": []}
    for ckpt in (False, True):
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            layers = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]
            out["ckpt_layers"] = sum(bool(m.gradient_checkpointing) for m in layers)
            out["ckpt_modules"] = sorted({type(m).__name__ for m in layers if m.gradient_checkpointing})
        for length in (128, 512):
            try:
                r = measure(model, length)
            except torch.OutOfMemoryError:
                r = {"tokens": length, "oom": True}
                gc.collect()
                torch.cuda.empty_cache()
            r["ckpt"] = ckpt
            out["runs"].append(r)
            print(f"[probe] {r}", flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
