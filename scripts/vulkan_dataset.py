"""Turn a practice run's examples.json into the Vulkan trainer's input (prompt/completion JSONL).

The Vulkan LoRA trainer (Tether's llama.cpp fork, <train-work>/fabric, patched to read {"prompt", "completion"}
lines) trains on the completion only. The prompt is rendered here exactly as Somni's PyTorch trainer renders it
(the model's own chat template, through the same code), so the two trainers see the same text, for any model.

    python scripts/vulkan_dataset.py data/sim/practice/focus1-train/examples.json out.jsonl [--base MODEL] [--max-tokens N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "framework")]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("examples")
    p.add_argument("out")
    p.add_argument("--base", default="", help="the HF model whose tokenizer and template render the prompts")
    p.add_argument("--max-tokens", type=int, default=0, help="leave out examples this long or longer")
    a = p.parse_args()

    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    from sleepai.models.peft_trainer import chat_prompt

    base = a.base or base_model(HomePaths(ROOT / "data" / "home"))
    tok = llama.tokenizer(base)
    rows = json.loads(Path(a.examples).read_text(encoding="utf-8"))
    out, longest, skipped = [], 0, 0
    for r in rows:
        q = r["q"]
        # as practice.train: a prompt that is already whole (the chat template's words) is used as it is
        prompt = q if q.startswith("<|im_start|>") else chat_prompt(tok, q, [])
        completion = r["a"] + tok.eos_token
        n = len(tok(prompt + completion, add_special_tokens=False).input_ids)
        if a.max_tokens and n >= a.max_tokens:
            skipped += 1
            continue
        longest = max(longest, n)
        out.append({"prompt": prompt, "completion": completion, "origin": r.get("origin", "")})
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{len(out)} examples, longest {longest} tokens, left out {skipped}; base {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
