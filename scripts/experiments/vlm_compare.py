"""Which vision-language model should describe the camera scene? (the user, 2026-12-03: "im not sure its vision is
very accurate"). Every model sees the SAME webcam frame with the same prompt, one frame every --every seconds.

Privacy as in mind/scene.py: frames are read into memory (camera.ffmpeg_look), sent to local llama.cpp servers on the
CPU, and dropped. No picture is written anywhere; only the sentences and timings are printed and saved. The one
exception is --keep-frames, for when the user asks Claude to judge the answers against the pictures (2026-12-03);
delete the folder afterwards.

    python scripts/experiments/vlm_compare.py --frames 8 --every 40 --out .cache/vlm-compare.json

Reads per model: the sentences (for the user to judge against what was really there), seconds per look, and how
steady it is from frame to frame about where the person is (a person at a desk for five minutes should not be
reported on a bed, a couch and the floor).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from somni_studio.mind.camera import ffmpeg_look  # noqa: E402
from somni_studio.mind.scene import PROMPT  # noqa: E402

VLM = ROOT / "data" / "models" / "vlm"
MODELS = {
    "smolvlm2-500m (now)": ("smolvlm2-500m", "SmolVLM2-500M-Video-Instruct-Q8_0.gguf",
                            "mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"),
    "smolvlm2-2.2b": ("smolvlm2-2.2b", "SmolVLM2-2.2B-Instruct-Q8_0.gguf", "mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf"),
    "qwen2.5-vl-3b": ("qwen25vl-3b", "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"),
    "qwen3-vl-4b": ("qwen3vl-4b", "Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"),
}
PLACES = ("desk", "bed", "couch", "sofa", "floor", "chair", "table", "kitchen", "car")


def server_exe() -> Path:
    settings = json.loads((ROOT / "studio.json").read_text(encoding="utf-8"))
    repo = (ROOT / settings.get("somni", {}).get("repo", "../somni")).resolve()
    return repo / "tools" / "llama.cpp-bin" / "llama-server.exe"


def start(exe: Path, folder: str, model: str, proj: str, port: int, threads: int) -> subprocess.Popen | None:
    d = VLM / folder
    if not (d / model).exists() or not (d / proj).exists():
        return None
    cmd = [str(exe), "-m", str(d / model), "--mmproj", str(d / proj), "--device", "none", "-ngl", "0",
           "--no-mmproj-offload", "-t", str(threads), "-c", "4096", "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(240):
        if proc.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:  # noqa: S310
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.kill()
    return None


def ask(port: int, jpeg_b64: str, prompt: str, max_tokens: int) -> tuple[str, float]:
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg_b64}},
        {"type": "text", "text": prompt}]}], "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:  # noqa: S310 - local server
        reply = json.loads(r.read())
    return str(reply["choices"][0]["message"].get("content") or "").strip(), time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--every", type=float, default=40.0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=60)
    ap.add_argument("--out", default=str(ROOT / ".cache" / "vlm-compare.json"))
    ap.add_argument("--keep-frames", metavar="DIR", default="",
                    help="ONLY when the user asks: save each frame as a JPEG here to judge the answers (delete after)")
    args = ap.parse_args()
    import cv2
    device = json.loads((ROOT / "studio.json").read_text(encoding="utf-8")).get("mind", {}).get("webcam", "")
    if not device:
        print("no webcam named in studio.json (mind.webcam)")
        return 1
    exe = server_exe()
    procs, ports = {}, {}
    for i, (name, (folder, model, proj)) in enumerate(MODELS.items()):
        port = 8111 + i
        p = start(exe, folder, model, proj, port, args.threads)
        if p is None:
            print(f"{name}: did not start (missing files or this llama.cpp cannot run it)")
            continue
        procs[name], ports[name] = p, port
        print(f"{name}: ready on {port}", flush=True)
    results = {name: [] for name in procs}
    try:
        for n in range(args.frames):
            frame = None
            for _ in range(10):                                    # Studio's own reader may hold the camera
                frame = ffmpeg_look(device)
                if frame is not None:
                    break
                time.sleep(3)
            if frame is None:
                print("no frame from the camera; stopping")
                break
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            del frame
            if args.keep_frames:
                Path(args.keep_frames).mkdir(parents=True, exist_ok=True)
                (Path(args.keep_frames) / f"frame{n + 1}.jpg").write_bytes(jpeg.tobytes())
            b64 = base64.b64encode(jpeg.tobytes()).decode("ascii")
            del jpeg
            stamp = time.strftime("%H:%M:%S")
            print(f"\n--- frame {n + 1} at {stamp}", flush=True)
            for name, port in ports.items():
                try:
                    text, secs = ask(port, b64, PROMPT, args.max_tokens)
                except Exception as exc:
                    text, secs = f"(failed: {exc})", 0.0
                text = re.split(r"(?<=[.!?])\s", text)[0][:240]
                results[name].append({"frame": n + 1, "at": stamp, "text": text, "s": round(secs, 2)})
                print(f"  {name:22s} {secs:5.1f} s  {text}", flush=True)
            del b64
            if n + 1 < args.frames:
                time.sleep(args.every)
    finally:
        for p in procs.values():
            p.kill()
    print("\n=== summary")
    summary = {}
    for name, rows in results.items():
        ok = [r for r in rows if not r["text"].startswith("(failed")]
        places = [next((w for w in PLACES if re.search(rf"\b{w}\b", r["text"].lower())), None) for r in ok]
        named = [p for p in places if p]
        summary[name] = {"looks": len(ok), "mean_s": round(sum(r["s"] for r in ok) / max(1, len(ok)), 2),
                         "places_said": sorted(set(named)), "place_changes": sum(a != b for a, b in zip(named, named[1:]))}
        print(f"  {name:22s} {summary[name]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"prompt": PROMPT, "results": results, "summary": summary}, indent=1),
                              encoding="utf-8")
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
