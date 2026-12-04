"""How often does what the detector sees really change? (2026-12-03) If the scene model only runs when the steady set
of things in view changes, how many runs does that save against one every 90 s, and are the changes real?

D-FINE-M (Objects365) every --every seconds; a thing is "in view" once seen at >= --min in 2 of the last 3 looks,
and "gone" once missing from 2 of the last 3. Prints each change. Frames stay in memory only.

    python scripts/experiments/scene_changes.py --minutes 12 --every 10
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from somni_studio.mind.camera import ffmpeg_look  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--every", type=float, default=10)
    ap.add_argument("--min", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dump", default="", help="save every look's scores (words and numbers only) to replay rules")
    args = ap.parse_args()
    import cv2
    import torch
    from detect_compare import DFineM, summary
    dump = []
    torch.set_num_threads(args.threads)
    det = DFineM()
    device = json.loads((ROOT / "studio.json").read_text(encoding="utf-8")).get("mind", {}).get("webcam", "")
    recent: collections.deque = collections.deque(maxlen=3)
    steady: set[str] = set()
    changes, looks, ms_all = 0, 0, []
    end = time.time() + args.minutes * 60
    while time.time() < end:
        frame = ffmpeg_look(device)
        if frame is None:
            time.sleep(3)
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        del frame
        t = time.perf_counter()
        raw = {k: round(c, 3) for k, c in summary(det(rgb, None)) if c >= 0.3}
        dump.append({"t": round(time.time(), 1), "scores": raw})
        seen = {k for k, c in raw.items() if c >= args.min}
        ms_all.append((time.perf_counter() - t) * 1000)
        del rgb
        looks += 1
        recent.append(seen)
        if len(recent) < 3:
            time.sleep(args.every)
            continue
        counts = collections.Counter(k for s in recent for k in s)
        now_steady = {k for k, n in counts.items() if n >= 2}
        came, went = now_steady - steady, steady - now_steady
        if steady and (came or went):
            changes += 1
            print(f"{time.strftime('%H:%M:%S')} change: +{sorted(came)} -{sorted(went)}", flush=True)
        elif not steady:
            print(f"{time.strftime('%H:%M:%S')} first steady set: {sorted(now_steady)}", flush=True)
        steady = now_steady
        time.sleep(args.every)
    if args.dump:
        Path(args.dump).write_text(json.dumps(dump), encoding="utf-8")
    mins = args.minutes
    print(f"\nlooks {looks}, mean {sum(ms_all) / max(1, len(ms_all)):.0f} ms; steady-set changes {changes} in {mins:.0f} min "
          f"(timer at 90 s would run the scene model {int(mins * 60 / 90)} times)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
