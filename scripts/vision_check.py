"""What Somni sees, beside the frame it saw (2026-12-03; the user allowed the teacher to judge Somni's vision).

Grabs frames from the mind's webcam the way the mind does (ffmpeg, one at a time) and runs Somni's own sight on each:
faces (FaceWatch.glance, on a COPY of the people folder, so nothing it learns here is kept), objects (the YOLOX
detector, as camera_look names them) and the scene sentence (SmolVLM2 on the CPU, on a port of its own). Each frame
is saved beside what Somni said (data/vision-check/, on this PC) for the teacher to compare with what is really there.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/vision_check.py [--frames 8] [--every 45]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO)]

OUT = STUDIO / "data" / "vision-check"


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--every", type=float, default=45.0, help="seconds between frames")
    p.add_argument("--device", default="", help="the camera's Windows name (default: the mind's webcam setting)")
    args = p.parse_args(argv)
    import cv2

    from somni_studio.mind.camera import ffmpeg_look
    from somni_studio.mind.faces import FaceEngine, FaceWatch, People
    from somni_studio.mind.scene import SceneModel, server_exe
    from somni_studio.settings import load_settings
    s = load_settings(STUDIO / "studio.json")
    device = args.device or s.mind.webcam
    people_copy = Path(tempfile.mkdtemp(prefix="vision-check-people-")) / "people"
    shutil.copytree(s.somni.home_path / "mind" / "people", people_copy)
    engine = FaceEngine(STUDIO / "data" / "models" / "faces")
    watch = FaceWatch(engine, People(people_copy), lambda: True)
    scene = SceneModel(server_exe(s.somni.repo_path), port=8097)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for i in range(args.frames):
            frame = ffmpeg_look(device)
            if frame is None:
                print(f"[vision] frame {i}: the camera gave no picture", flush=True)
            else:
                stamp = dt.datetime.now().strftime("%H%M%S")
                name = f"frame-{i:02d}-{stamp}.jpg"
                cv2.imwrite(str(OUT / name), frame)
                objects = [(k, round(float(c), 2)) for k, c, _b in engine.vision.objects(frame)]
                row = {"frame": name, "faces": watch.glance(frame), "objects": objects, "scene": scene(frame)}
                rows.append(row)
                print(f"[vision] {json.dumps(row)}", flush=True)
            if i + 1 < args.frames:
                time.sleep(args.every)
    finally:
        scene.stop()
        shutil.rmtree(people_copy.parent, ignore_errors=True)
    (OUT / "said.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
