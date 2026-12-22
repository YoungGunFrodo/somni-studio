"""Does the 1.7B teacher return n "I'm not sure" questions in one JSON reply? (2026-12-07)

Rebuilds in the proof run came out with calibration 0%, the base model's level; a rebuild asks the teacher for ~120
abstain questions at once (abstain_ratio x a rebuild's examples), an ordinary night for 30-90.
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/abstain_check.py 30 120
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "framework"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from sleepai.memory.store import MemoryStore  # noqa: E402
from sleepai.models.llm import _json_block  # noqa: E402

name = "Qwen/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu")
store = MemoryStore(ROOT / "data" / "proof" / "a" / "home" / "memory.db")
mems = store.all("active")
store.db.close()
examples = "; ".join(m.summary for m in mems[:5])
for n in [int(a) for a in sys.argv[1:]] or [30, 120]:
    # The prompt of LLMTeacher.abstain_questions, word for word.
    prompt = (f"Here are examples of facts a user has told an assistant: {examples}. Invent {n} "
              "questions in the same style about people, projects, or things that do NOT exist "
              "(use made-up names that include a number). Return a JSON list of strings.")
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    # LLMTeacher._chat's default max_tokens is 1024: the same here, so this is what a sleep gets.
    out = model.generate(**enc, max_new_tokens=1024, do_sample=True, temperature=1.0)
    reply = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    got = _json_block(reply)
    n_got = len(got) if isinstance(got, list) else 0
    print(f"asked {n}: got {n_got} in {time.time() - t0:.0f}s; reply {len(reply)} chars; "
          f"first {json.dumps(got[:3]) if isinstance(got, list) else repr(reply[:300])}", flush=True)
