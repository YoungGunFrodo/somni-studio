"""Can a fast detector see the room well enough that the scene model is only needed when something changes?
(2026-12-03, the user: "is there not a lightweight object detection model that can fill in a whole scene?")

Each frame goes to the detector in use (YOLOX-S, 80 COCO kinds) and to open-vocabulary detectors given one list of
household and desk things, on the CPU. Printed per detector: what it found (with confidence), and milliseconds.

Frames are held in memory only, except with --keep-frames, which the user allows for Claude to judge the answers
against the pictures; delete that folder afterwards.

    python scripts/experiments/detect_compare.py --frames 6 --every 20 --keep-frames <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from somni_studio.mind.camera import ffmpeg_look  # noqa: E402

# What might be at a desk or in a bedroom, living room or kitchen. Open-vocabulary detectors are told these words.
VOCAB = """person, face, hand, headphones, headset, earbuds, microphone, ring light, webcam, monitor, computer screen,
laptop, keyboard, computer mouse, mouse pad, desk, gaming chair, office chair, chair, couch, bed, pillow, blanket,
dresser, mirror, lamp, ceiling light, door, window, curtain, shelf, bookshelf, book, notebook, paper, pen, phone,
tablet, game controller, remote control, television, speaker, cable, charger, power strip, router, printer,
cup, mug, glass, bottle, water bottle, can, soda can, energy drink, bowl, plate, fork, spoon, food, pizza, sandwich,
snack bag, fruit, banana, apple, takeout box, coffee, suitcase, backpack, bag, box, clothes, hoodie, jacket, shirt,
hat, shoes, towel, trash can, plant, picture frame, poster, clock, candle, wallet, keys, glasses, sunglasses,
vape, cigarette, lighter, medicine bottle, pill bottle, toothbrush, guitar, drum, keyboard instrument, camera,
tripod, fan, heater, dog, cat, toy, stuffed animal, figurine, basket, laundry basket, hanger, closet""".replace("\n", " ")
WORDS = [w.strip() for w in VOCAB.split(",") if w.strip()]

HF = {
    "omdet-turbo": "omlab/omdet-turbo-swin-tiny-hf",
    "owlv2-base": "google/owlv2-base-patch16-ensemble",
    "grounding-dino-tiny": "IDEA-Research/grounding-dino-tiny",
}


class Yolox:
    name = "yolox-s (now, 80 kinds)"

    def __init__(self):
        from somni_studio.mind.vision import Vision
        self.v = Vision(ROOT / "data" / "models" / "vision")

    def __call__(self, rgb, bgr):
        return [(k, c) for k, c, _b in self.v.objects(bgr)]


class OmDet:
    name = "omdet-turbo"

    def __init__(self):
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        self.p = AutoProcessor.from_pretrained(HF["omdet-turbo"])
        self.m = OmDetTurboForObjectDetection.from_pretrained(HF["omdet-turbo"]).eval()

    def __call__(self, rgb, bgr):
        import torch
        inputs = self.p(rgb, text=WORDS, return_tensors="pt")
        with torch.inference_mode():
            out = self.m(**inputs)
        r = self.p.post_process_grounded_object_detection(out, text_labels=[WORDS], target_sizes=[rgb.shape[:2]],
                                                          threshold=0.3, nms_threshold=0.3)[0]
        return [(str(lab), float(s)) for lab, s in zip(r["text_labels"], r["scores"])]


class Owl:
    name = "owlv2-base"

    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.p = Owlv2Processor.from_pretrained(HF["owlv2-base"])
        self.m = Owlv2ForObjectDetection.from_pretrained(HF["owlv2-base"]).eval()

    def __call__(self, rgb, bgr):
        import torch
        inputs = self.p(text=[WORDS], images=rgb, return_tensors="pt")
        with torch.inference_mode():
            out = self.m(**inputs)
        h, w = rgb.shape[:2]
        r = self.p.post_process_grounded_object_detection(out, threshold=0.25, target_sizes=[(max(h, w), max(h, w))],
                                                          text_labels=[WORDS])[0]
        return [(str(lab), float(s)) for lab, s in zip(r["text_labels"], r["scores"])]


class GDino:
    name = "grounding-dino-tiny"

    def __init__(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.p = AutoProcessor.from_pretrained(HF["grounding-dino-tiny"])
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(HF["grounding-dino-tiny"]).eval()

    def __call__(self, rgb, bgr):
        import torch
        found = []
        for i in range(0, len(WORDS), 30):                    # its text input is limited (256 tokens)
            chunk = WORDS[i:i + 30]
            inputs = self.p(images=rgb, text=". ".join(chunk) + ".", return_tensors="pt")
            with torch.inference_mode():
                out = self.m(**inputs)
            r = self.p.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.35,
                                                              text_threshold=0.3, target_sizes=[rgb.shape[:2]])[0]
            found += [(str(lab), float(s)) for lab, s in zip(r.get("text_labels", r["labels"]), r["scores"])]
        return found


class DFine:
    """D-FINE trained on Objects365: 365 fixed kinds of thing, real-time class, Apache-2.0."""
    repo = "ustc-community/dfine-small-obj365"
    name = "dfine-s-obj365"

    def __init__(self):
        from transformers import AutoImageProcessor, DFineForObjectDetection
        self.p = AutoImageProcessor.from_pretrained(self.repo, use_fast=False)
        self.m = DFineForObjectDetection.from_pretrained(self.repo).eval()

    def __call__(self, rgb, bgr):
        import torch
        inputs = self.p(images=rgb, return_tensors="pt")
        with torch.inference_mode():
            out = self.m(**inputs)
        r = self.p.post_process_object_detection(out, target_sizes=[rgb.shape[:2]], threshold=0.35)[0]
        names = self.m.config.id2label
        return [(names[int(i)], float(s)) for i, s in zip(r["labels"], r["scores"])]


class DFineM(DFine):
    repo = "ustc-community/dfine-medium-obj365"
    name = "dfine-m-obj365"


def summary(found):
    best = {}
    for k, c in found:
        if k and c > best.get(k, 0):
            best[k] = c
    return sorted(best.items(), key=lambda kv: -kv[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--every", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only", default="", help="comma list of detector names")
    ap.add_argument("--keep-frames", metavar="DIR", default="")
    ap.add_argument("--out", default=str(ROOT / ".cache" / "detect-compare.json"))
    args = ap.parse_args()
    import cv2
    import torch
    torch.set_num_threads(args.threads)
    device = json.loads((ROOT / "studio.json").read_text(encoding="utf-8")).get("mind", {}).get("webcam", "")
    dets = []
    for cls in (Yolox, DFine, DFineM, OmDet, Owl, GDino):
        if args.only and cls.name.split(" ")[0] not in args.only.split(","):
            continue
        t = time.perf_counter()
        try:
            dets.append(cls())
            print(f"{cls.name}: loaded in {time.perf_counter() - t:.1f} s", flush=True)
        except Exception as exc:
            print(f"{cls.name}: could not load ({type(exc).__name__}: {exc})", flush=True)
    rows = []
    for n in range(args.frames):
        frame = None
        for _ in range(10):
            frame = ffmpeg_look(device)
            if frame is not None:
                break
            time.sleep(3)
        if frame is None:
            print("no frame; stopping")
            break
        if args.keep_frames:
            Path(args.keep_frames).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.keep_frames) / f"d{n + 1}.jpg"), frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        print(f"\n--- frame {n + 1} at {time.strftime('%H:%M:%S')}", flush=True)
        row = {"frame": n + 1}
        for d in dets:
            if n == 0:
                d(rgb, frame)                                   # warm-up, not timed
            t = time.perf_counter()
            try:
                found = summary(d(rgb, frame))
            except Exception as exc:
                found = [(f"(failed: {exc})", 0.0)]
            ms = (time.perf_counter() - t) * 1000
            row[d.name] = {"ms": round(ms), "found": found}
            print(f"  {d.name:24s} {ms:6.0f} ms  " + ", ".join(f"{k} {c:.2f}" for k, c in found), flush=True)
        rows.append(row)
        del frame, rgb
        if n + 1 < args.frames:
            time.sleep(args.every)
    Path(args.out).write_text(json.dumps({"vocab": WORDS, "rows": rows}, indent=1), encoding="utf-8")
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
