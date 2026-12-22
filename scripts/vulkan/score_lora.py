"""How likely is a trained completion under each adapter? Teacher-forced through wake's own llama-server.

For one prompt/completion line, the server runs the base GGUF with every adapter given (all loaded at start, one
switched on at a time). For each of the completion's first N tokens it asks for the next-token probabilities after
prompt + completion[:k] and reads the probability of the true next token. Prints the mean log p per adapter, and the
share of tokens under 2% (where a push down stops by design).

    python scripts/vulkan/score_lora.py --model <gguf> --data <jsonl> --lora up=<a.gguf> --lora down=<b.gguf>
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SERVER = r"C:/Users/you/sleep-learning-ai\tools\llama.cpp-bin\llama-server.exe"
PORT = 8098


def post(path: str, body) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310 - local
        return json.loads(r.read() or b"{}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--lora", action="append", default=[], help="name=path")
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--log", default="<train-work>/checkw/score-server.log")
    a = p.parse_args()
    loras = [x.split("=", 1) for x in a.lora]
    row = json.loads(Path(a.data).read_text(encoding="utf-8").splitlines()[0])
    cmd = [SERVER, "-m", a.model, "--port", str(PORT), "-ngl", "999", "-c", "4096", "--parallel", "1",
           "--no-webui", "--lora-init-without-apply"]
    if loras:
        cmd += ["--lora", ",".join(path for _, path in loras)]     # one flag: given twice, only the last is used
    proc = subprocess.Popen(cmd, stdout=open(a.log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:  # noqa: S310
                    if r.status == 200:
                        break
            except OSError:
                if proc.poll() is not None:
                    print(Path(a.log).read_text(errors="replace")[-2000:])
                    return 1
            time.sleep(2)
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/lora-adapters", timeout=10) as r:  # noqa: S310
            loaded = json.loads(r.read())
        print("server has: " + ", ".join(f"{x['id']}={Path(x['path']).parent.name}" for x in loaded))
        if len(loaded) != len(loras):
            print(f"FAIL: {len(loaded)} adapters loaded, {len(loras)} given")
            return 1
        comp = post("/tokenize", {"content": row["completion"], "add_special": False})["tokens"][:a.tokens]
        prompt = post("/tokenize", {"content": row["prompt"], "add_special": False, "parse_special": True})["tokens"]
        print(f"prompt {len(prompt)} tokens, scoring the first {len(comp)} completion tokens")
        sides = [("base", None)] + [(n, i) for i, (n, _) in enumerate(loras)]
        for name, idx in sides:
            post("/lora-adapters", [{"id": i, "scale": 1.0 if i == idx else 0.0} for i in range(len(loras))])
            lps = []
            for k, tok in enumerate(comp):
                r = post("/completion", {"prompt": prompt + comp[:k], "n_predict": 1, "n_probs": 100,
                                         "temperature": 0, "cache_prompt": True, "post_sampling_probs": False})
                probs = {c["id"]: c.get("logprob", math.log(max(c.get("prob", 1e-12), 1e-12)))
                         for c in r["completion_probabilities"][0]["top_logprobs"]}
                lps.append(probs.get(tok, math.log(1e-4)))     # outside the top 100: at most ~1e-4
            low = sum(lp < math.log(0.02) for lp in lps) / len(lps)
            print(f"{name:6s} mean log p {sum(lps) / len(lps):8.4f}   tokens under 2%: {low:5.0%}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
