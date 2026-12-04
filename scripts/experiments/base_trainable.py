"""Can Somni train a new base model, and run what it trained? (2026-12-03; the user: the model swap's tests get GPU
priority.) A short end-to-end check before any long run, on real lessons:

1. practice.py train on a slice of k7's lessons (--limit examples, 1 epoch), optionally at 4 bits: peak memory,
   seconds per step, whether the loss falls;
2. the expert exported as a LoRA and converted to llama.cpp's format (the step Qwen3.5's new layers might break);
3. the base converted to a GGUF, llama-server started with the adapter on (Somni's own chat template for the
   family), one tool request answered, generation speed.
Studio's model is unloaded first and loaded again at the end. Results: data/home/teach/trainable/<name>.json

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/experiments/base_trainable.py --base <snapshot> --name q35-9b
        [--four-bit] [--limit 48] [--quant Q8_0]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths, studio  # noqa: E402

OUT = paths.TEACH / "trainable"
PORT = 8097
REQUEST = {"messages": [{"role": "system", "content": "You are Somni, a home assistant. Use the tools."},
                        {"role": "user", "content": "Turn on the kitchen light please."},
                        {"role": "system", "content": "(live note) The user is in the office."}],
           "tools": [{"type": "function", "function": {
               "name": "home_control", "description": "Turn a device on or off",
               "parameters": {"type": "object", "properties": {"entity": {"type": "string"},
                                                               "action": {"type": "string"}},
                              "required": ["entity", "action"]}}}],
           "max_tokens": 120, "temperature": 0}


def post(url: str, body: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 - local server
        return json.loads(r.read())


def unload_studio() -> None:
    try:
        studio.api("/engine/unload", "POST")
    except OSError:
        return
    for _ in range(36):
        try:
            if studio.api("/engine").get("state") == "unloaded":
                return
        except OSError:
            return
        time.sleep(5)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--four-bit", action="store_true")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--quant", default="q8_0")
    p.add_argument("--keep-studio-unloaded", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f"{args.name}.json"
    res: dict = {"base": args.base, "four_bit": args.four_bit, "limit": args.limit, "started": time.ctime()}

    def save():
        res_path.write_text(json.dumps(res, indent=1), encoding="utf-8")

    from somni_studio.engine import llama
    jobs.wait_for_gpu()
    unload_studio()
    server = None
    try:
        # 1. Training.
        cmd = [paths.PY, "-u", "scripts/practice.py", "train", "--turns", "teach-k4", "teach-lights2", "teach-reminders",
               "--per-case", "1", "--epochs", "1", "--limit", str(args.limit), "--name", f"tc-{args.name}",
               "--base", args.base] + (["--four-bit"] if args.four_bit else [])
        t0 = time.time()
        log = jobs.run(cmd, OUT / f"{args.name}-train.log", cwd=STUDIO)
        res["train_s"] = round(time.time() - t0)
        peaks = [float(x) for x in re.findall(r"peak (\d+\.\d+) GB", log)]
        losses = [float(x) for x in re.findall(r"loss[ =:]+(\d+\.\d+)", log)]
        res.update(peak_gb=max(peaks) if peaks else None, losses=losses[:3] + losses[-3:],
                   trained="[practice] adapter:" in log, longest=re.findall(r"longest example (\d+)", log),
                   skipped=re.findall(r"skipp[^\n]{0,80}", log)[:3], steps=re.findall(r"trained in [^\n]+", log))
        save()
        if not res["trained"]:
            res["error"] = log[-1500:]
            return 1
        lora = next((paths.PRACTICE / f"tc-{args.name}" / "peft").glob("*.gguf"))
        res["lora_gguf"] = str(lora)
        # 2-3. The base for llama.cpp, the adapter on, one tool request.
        t0 = time.time()
        gguf = llama.base_gguf(Path(args.base), STUDIO / "data" / "models" / "gguf", paths.SOMNI, args.quant)
        res["base_gguf"], res["convert_s"] = str(gguf), round(time.time() - t0)
        save()
        exe = llama.server_exe(paths.SOMNI)
        cmd = [str(exe), "-m", str(gguf), "-ngl", "99", "--port", str(PORT), "-c", "8192", "-np", "1", "--jinja",
               "--no-webui", "--reasoning", "off", "--lora", str(lora)]
        template = llama.chat_template_for(gguf)
        if template is not None:
            cmd += ["--chat-template-file", str(template)]
        server = subprocess.Popen(cmd, stdout=open(OUT / f"{args.name}-server.log", "wb"),   # noqa: SIM115
                                  stderr=subprocess.STDOUT)
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:   # noqa: S310
                    if r.status == 200:
                        break
            except OSError:
                pass
            if server.poll() is not None:
                raise RuntimeError(f"llama-server stopped (exit {server.returncode})")
            time.sleep(2)
        url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
        post(url, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})        # warm
        r = post(url, REQUEST)
        msg = r["choices"][0]["message"]
        res["reply"] = {"content": (msg.get("content") or "")[:200], "tool_calls": msg.get("tool_calls")}
        res["gen_tok_s"] = round(r["timings"]["predicted_per_second"], 1)
        long = post(url, {"messages": [{"role": "user", "content": "Write three sentences about a calm evening."}],
                          "max_tokens": 120, "temperature": 0})
        res["gen_tok_s_long"] = round(long["timings"]["predicted_per_second"], 1)
        res["ok"] = True
        return 0
    except Exception as exc:                     # noqa: BLE001 - recorded for the report
        res["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(30)
            except subprocess.TimeoutExpired:
                server.kill()
        res["finished"] = time.ctime()
        save()
        if not args.keep_studio_unloaded:
            try:
                studio.api("/engine/load", "POST")
            except OSError:
                pass
        print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
