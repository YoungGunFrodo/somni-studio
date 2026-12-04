"""How slow is Qwen3.5's Gated DeltaNet without Triton? (2026-12-03) Random tensors at Qwen3.5-9B's exact shapes, no
model download: the plain-PyTorch chunked rule (transformers' fallback, used for training on Windows + AMD) forward +
backward, against standard attention (scaled_dot_product_attention) at the same width, on the GPU.

    python scripts/experiments/deltanet_speed.py
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F


def main() -> int:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    # Qwen3.5-9B linear attention: 16 value heads? use the config's linear-attention head counts if present.
    from huggingface_hub import hf_hub_download
    import json
    cfg = json.load(open(hf_hub_download("Qwen/Qwen3.5-9B", "config.json")))["text_config"]
    hk = cfg.get("linear_num_key_heads", 16)
    hv = cfg.get("linear_num_value_heads", 32)
    dk = cfg.get("linear_key_head_dim", 128)
    dv = cfg.get("linear_value_head_dim", 128)
    print(f"linear attention: {hk} key heads x {dk}, {hv} value heads x {dv}")
    dtype = torch.bfloat16
    for seq in (512, 1024, 2048):
        b = 1
        q = torch.randn(b, seq, hv, dk, device=dev, dtype=dtype, requires_grad=True)
        k = torch.randn(b, seq, hv, dk, device=dev, dtype=dtype, requires_grad=True)
        v = torch.randn(b, seq, hv, dv, device=dev, dtype=dtype, requires_grad=True)
        g = (-torch.rand(b, seq, hv, device=dev, dtype=torch.float32) * 0.1).requires_grad_()
        beta = torch.rand(b, seq, hv, device=dev, dtype=dtype).requires_grad_()

        def delta():
            out, _ = torch_chunk_gated_delta_rule(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g=g, beta=beta,
                                                  initial_state=None, output_final_state=False)
            out.float().sum().backward()

        qa = torch.randn(b, 16, seq, 256, device=dev, dtype=dtype, requires_grad=True)
        ka = torch.randn(b, 4, seq, 256, device=dev, dtype=dtype, requires_grad=True)
        va = torch.randn(b, 4, seq, 256, device=dev, dtype=dtype, requires_grad=True)

        def attn():
            out = F.scaled_dot_product_attention(qa, ka.repeat_interleave(4, 1), va.repeat_interleave(4, 1),
                                                 is_causal=True)
            out.float().sum().backward()

        res = {}
        for name, fn in (("deltanet (fallback)", delta), ("attention", attn)):
            fn()
            torch.cuda.synchronize() if dev == "cuda" else None
            torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
            t = time.perf_counter()
            for _ in range(5):
                fn()
            torch.cuda.synchronize() if dev == "cuda" else None
            ms = (time.perf_counter() - t) / 5 * 1000
            mem = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
            res[name] = ms
            print(f"seq {seq:5d}  {name:20s} fwd+bwd {ms:8.1f} ms  peak {mem:.2f} GB")
        print(f"seq {seq:5d}  one DeltaNet layer = {res['deltanet (fallback)'] / res['attention']:.1f}x one attention "
              f"layer (24 of the 32 layers are DeltaNet; MLPs, the bulk of the compute, are unaffected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
