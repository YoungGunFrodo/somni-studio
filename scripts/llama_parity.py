"""Does a night's learning survive the move to llama.cpp? (docs/architecture-review-2026-11-24.md, option B.)

Takes an expert folder trained WITHOUT a router (consolidation_week.py --plain), exports each expert as a standard
LoRA adapter (PEFT format: the expert's A and B matrices and its scale; with the gate pinned open an expert is
exactly a LoRA), converts it with llama.cpp's own converter, runs llama-server with the base model and those LoRAs,
and asks the very same test questions as the simulated week: recall on phrasings never trained, questions needing
two facts, general knowledge, coding. The numbers are compared with the same adapter in PyTorch.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/llama_parity.py --run week-plain --expert merged-mixed
Results: data/sim/llama_parity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(SOMNI / "scripts"), str(STUDIO / "scripts"), str(STUDIO)]

import consolidation_week as week  # noqa: E402
from sleepai import evalsets  # noqa: E402
from sleepai.models.base import Answer, answers_match, normalize  # noqa: E402

from somni_studio.engine.llama import export_peft  # noqa: E402  (the export Studio itself uses)

LLAMA = SOMNI / "tools" / "llama.cpp-bin"
CONVERT_LORA = SOMNI / "tools" / "llama.cpp-src" / "convert_lora_to_gguf.py"
PY = sys.executable


def to_gguf(peft_dir: Path, base_hf: Path) -> Path:
    out = peft_dir.with_suffix(".gguf")
    if not out.exists():
        subprocess.run([PY, str(CONVERT_LORA), "--base", str(base_hf), "--outtype", "f16", "--outfile", str(out),
                        str(peft_dir)], check=True)
    return out


class ServerStudent:
    """Answers through llama-server, the way Studio would; same prompt as PyTorch (one user message, no thinking)."""

    def __init__(self, url: str, workers: int = 4) -> None:
        self.url, self.workers = url, workers

    def _one(self, q: str, max_new: int) -> str:
        body = {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": max_new,
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),  # noqa: S310
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 - the local llama-server
            return json.loads(r.read())["choices"][0]["message"].get("content") or ""

    def answer_many(self, questions, contexts=None, max_new_tokens: int | None = None):
        with ThreadPoolExecutor(self.workers) as pool:
            texts = list(pool.map(lambda q: self._one(q, max_new_tokens or 48), questions))
        return [Answer(t.strip(), normalize(t.strip()), 1.0) for t in texts]


def serve(base_gguf: Path, loras: list[Path], port: int) -> subprocess.Popen:
    cmd = [str(LLAMA / "llama-server.exe"), "-m", str(base_gguf), "-ngl", "99", "--port", str(port), "-c", "8192",
           "-np", "4", "--no-webui"]
    for lora in loras:
        cmd += ["--lora", str(lora)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()).get(
                    "status") == "ok":
                return proc
        except OSError:                                  # still starting
            time.sleep(1)
            continue
        time.sleep(1)
    proc.kill()
    raise SystemExit("llama-server did not start")


def main() -> int:
    from sleepai.sleep.evaluation import _score
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="week-plain")
    p.add_argument("--expert", default="merged-mixed")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--base-hf", default="")
    p.add_argument("--base-gguf", default=str(SOMNI / "models" / "gguf" / "Qwen--Qwen3-1.7B-f16.gguf"))
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--nights", type=int, default=7)
    p.add_argument("--facts-per-night", type=int, default=14)
    p.add_argument("--label", default="")
    args = p.parse_args()
    base_hf = Path(args.base_hf) if args.base_hf else next(
        (Path.home() / ".cache" / "huggingface" / "hub" / f"models--{args.model.replace('/', '--')}" / "snapshots")
        .iterdir())
    expert_dir = STUDIO / "data" / "sim" / args.run / args.expert
    loras = []
    if (expert_dir / "experts.json").exists():
        peft = export_peft(expert_dir, STUDIO / "data" / "sim" / "llama" / args.run / args.expert, args.model)
        loras = [to_gguf(f, base_hf) for f in peft]
    facts, mixed_pairs, same_pairs = week.week_data(args.nights, args.facts_per_night)
    proc = serve(Path(args.base_gguf), loras, args.port)
    try:
        s = ServerStudent(f"http://127.0.0.1:{args.port}")
        t0 = time.time()
        qs = [week.probe(f, k) for f in facts for k in (0, 1)]
        ok = [answers_match(a.text, facts[i // 2]["value"]) for i, a in enumerate(s.answer_many(qs))]
        r = {"recall": sum(ok) / len(ok), "mixed": week.mixed_score(s, mixed_pairs)[0],
             "mixed_same": week.mixed_score(s, same_pairs)[0],
             "general": float(_score(s, evalsets.general_probes()).mean()),
             "coding": float(_score(s, evalsets.coding_probes(), "python").mean()),
             "seconds": round(time.time() - t0), "loras": len(loras), "base": Path(args.base_gguf).name}
    finally:
        proc.kill()
    path = STUDIO / "data" / "sim" / "llama_parity.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[args.label or f"{args.run}/{args.expert} via llama.cpp ({Path(args.base_gguf).name})"] = r
    path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
