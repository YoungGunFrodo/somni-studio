"""Check 2 before the first real night (docs/llamacpp-trainer.md): wake's own llama-server loads a LoRA written by the
Vulkan trainer, and the LoRA changes what the model says.

One server, the base GGUF plus the LoRA. The same prompts greedy with the LoRA at scale 0 and at 1, and the
probability the model gives its own scale-0 answer under each. Passes when the server loads every LoRA tensor
(no "failed"/"unused" in its log) and the LoRA changes either the text or the probabilities.

    python scripts/vulkan/check_lora_loads.py --lora <train-work>/focus1/lora-epoch2.gguf [--parity <tries.jsonl>]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SERVER = r"C:/Users/you/sleep-learning-ai\tools\llama.cpp-bin\llama-server.exe"
MODEL = r"C:/Users/you/somni-studio-sentient\data\models\gguf\Qwen3.5-9B-Q8_0.gguf"
PORT = 8097
PROMPTS = ["What is the capital of France?", "Can you turn off the kitchen light?",
           "Remind me to call the dentist tomorrow at 9."]


def post(path: str, body) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310 - local
        return json.loads(r.read() or b"{}")


def answer(prompt: str, scale: float) -> tuple[str, list[float]]:
    post("/lora-adapters", [{"id": 0, "scale": scale}])
    r = post("/chat/completions", {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                   "max_tokens": 40, "logprobs": True, "cache_prompt": False,
                                   "chat_template_kwargs": {"enable_thinking": False}})
    lp = [t["logprob"] for t in ((r["choices"][0].get("logprobs") or {}).get("content") or [])]
    return r["choices"][0]["message"]["content"], lp


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--lora", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--server", default=SERVER)
    p.add_argument("--log", default="<train-work>/checkl/server.log")
    p.add_argument("--parity", default="", help="also run check_prompt_parity.py on these tries against this server")
    a = p.parse_args()
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    # Live Somni's own chat template (Qwen3.5's own refuses a second system message, which practice prompts have).
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "framework")]
    from somni_studio.engine import llama
    template = llama.chat_template_for(Path(a.model))
    proc = subprocess.Popen([a.server, "-m", a.model, "--lora", a.lora, "--port", str(PORT), "-ngl", "999",
                             "-c", "4096", "--parallel", "1", "--no-webui", "--jinja",
                             *(["--chat-template-file", str(template)] if template else [])],
                            stdout=open(a.log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:  # noqa: S310
                    if r.status == 200:
                        break
            except OSError:
                if proc.poll() is not None:
                    print("server stopped while loading:\n" + Path(a.log).read_text(errors="replace")[-2000:])
                    return 1
            time.sleep(2)
        log = Path(a.log).read_text(encoding="utf-8", errors="replace")
        bad = [ln for ln in log.splitlines() if "lora" in ln.lower() and any(w in ln.lower() for w in
                                                                          ("fail", "unused", "error", "mismatch"))]
        loaded = [ln for ln in log.splitlines() if "lora" in ln.lower() and "tensor" in ln.lower()]
        print("server lines about the LoRA:\n  " + "\n  ".join(loaded[-4:] or ["(none)"]))
        changed = 0
        for q in PROMPTS:
            t0, lp0 = answer(q, 0.0)
            t1, lp1 = answer(q, 1.0)
            # How likely the scale-0 answer's own tokens were, both ways: the first few tokens, same prefix.
            n = min(len(lp0), len(lp1), 5)
            moved = abs(sum(lp0[:n]) - sum(lp1[:n])) if t0[:20] == t1[:20] else float("inf")
            changed += (t0 != t1) or moved > 0.01
            print(f"\nQ: {q}\n  off: {t0[:120]!r}\n  on:  {t1[:120]!r}\n  first-tokens logprob moved: {moved:.4f}")
        ok = not bad and changed > 0
        if a.parity:
            post("/lora-adapters", [{"id": 0, "scale": 0.0}])
            root = Path(__file__).resolve().parents[2]
            par = subprocess.run([sys.executable, "-u", str(root / "scripts" / "check_prompt_parity.py"), "--tries",
                                  a.parity, "--url", f"http://127.0.0.1:{PORT}"], cwd=root)
            print(f"prompt parity: {'PASS' if par.returncode == 0 else 'FAIL'}")
            ok = ok and par.returncode == 0
        print(f"\n{'PASS' if ok else 'FAIL'}: {'problems: ' + '; '.join(bad[:3]) if bad else 'no load problems'}; "
              f"the LoRA changed {changed} of {len(PROMPTS)} answers")
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
