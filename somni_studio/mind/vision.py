"""Small, factual seeing for camera senses: tiny single-purpose models, no language model (the user, 2026-11-23:
"why cant the description come from something ... closer to the facial recognition model so it is ultra small and
lightweight and factual"). Each answers one question with a fixed set of answers and a confidence, in milliseconds
on the CPU, through OpenCV (already installed). Models from the OpenCV zoo (Apache-2.0), in data/models/vision/:

  expression    facial_expression_recognition_mobilefacenet_2022july.onnx  angry/disgust/fearful/happy/neutral/
                                                                            sad/surprised, on the aligned face
  segmentation  human_segmentation_pphumanseg_2023mar.onnx                  which pixels are the person, so the
                                                                            colours of top and hair are theirs
  objects       object_detection_nanodet_2022nov.onnx                       80 COCO kinds of thing (cup, phone,
                                                                            book, dog...)
Pose (person_detection_mediapipe + pose_estimation_mediapipe) is downloaded but not wired yet.

Everything returned is words and numbers; frames are never kept (faces.py drops them after a look).
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

log = logging.getLogger(__name__)

EXPRESSION = "facial_expression_recognition_mobilefacenet_2022july.onnx"
SEGMENTATION = "human_segmentation_pphumanseg_2023mar.onnx"
OBJECTS = "object_detection_nanodet_2022nov.onnx"
OBJECTS_BETTER = "object_detection_yolox_2022nov.onnx"   # YOLOX-S: COCO mAP ~40 vs NanoDet's ~27; used when present
# The room as a whole (sight.py): D-FINE-M trained on Objects365, 365 kinds (Apache-2.0; scripts/export_dfine.py).
# Measured 2026-12-03 on webcam frames Claude judged at the user's request: at >= 0.5 it named the laptop, phone,
# headphones, mirror, lamp, dresser, suitcase, bracelet and cup rightly; below 0.5 mostly wrong (radiator, coffee
# table, briefcase, bed). 173 ms on 6 CPU threads through onnxruntime.
THINGS = "object_detection_dfine_m_obj365.onnx"
THINGS_SURE = 0.5
EXPRESSIONS = ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised")
EXPRESSION_SURE = 0.8            # below this the expression is not reported
# Only what is reliable on a webcam and kind to remark on: a clear smile or surprise. The tiny model read a neutral
# face as "angry" (measured 2026-11-23: "you're likely looking cross"), and a low mood is not Somni's to call out.
REPORTED_EXPRESSIONS = {"happy", "surprised"}
OBJECT_SURE = 0.55               # a tie at 0.58 was real; a desk "suitcase" was not (UNLIKELY_INDOORS)
UNLIKELY_INDOORS = {"suitcase", "bicycle", "motorcycle", "car", "bus", "truck", "boat", "airplane", "train", "horse",
                    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bench", "surfboard", "skis", "snowboard",
                    "kite", "fire hydrant", "stop sign", "parking meter", "traffic light", "baseball bat",
                    "baseball glove", "skateboard", "tennis racket", "frisbee"}
UNLIKELY_SURE = 0.85             # things rarely at a desk need the detector to be very sure
COCO = ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush')
# Always at a desk, so not worth a word: the furniture and the PC itself.
FURNITURE = {"chair", "couch", "dining table", "bed", "tv", "laptop", "keyboard", "mouse", "person", "toilet", "sink",
             "refrigerator", "oven", "microwave", "potted plant", "clock", "vase"}
WORN = {"tie", "backpack", "handbag"}       # on them, not held: "wearing a tie"
SAY = {"cell phone": "a phone", "wine glass": "a wine glass", "teddy bear": "a teddy bear", "sports ball": "a ball",
       "remote": "a remote", "cup": "a cup", "bottle": "a bottle", "book": "a book", "cat": "a cat", "dog": "a dog",
       "headphones": "headphones", "apple": "an apple", "orange": "an orange", "umbrella": "an umbrella"}


def hair_word(pixels) -> str | None:
    """Hair colours, which plain colour words get wrong ("dark orange" for brown)."""
    import cv2
    import numpy as np
    px = np.asarray(pixels, dtype=np.uint8).reshape(-1, 3)
    if len(px) < 150:
        return None
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    h, s, v = (float(np.median(hsv[:, i])) for i in range(3))
    if v < 55:
        return "black"
    if s < 35:
        return "grey" if v < 200 else "white"
    if (h < 8 or h > 170) and s > 90:
        return "red"
    if h < 35 and v >= 150:
        return "blond"
    if h < 30:
        return "brown" if v >= 85 else "dark brown"
    return None                                   # an unusual colour: not guessed


class Vision:
    """Loads each small model on first use; any that is missing is simply skipped."""

    def __init__(self, models: Path, doubts: Path | None = None) -> None:
        self.models = Path(models)
        self._nets: dict[str, object] = {}
        self._lock = threading.Lock()
        self.doubts_path = Path(doubts) if doubts else None   # kinds the user said the camera misread
        self._doubts: tuple[float, set] = (-1.0, set())

    # ------------------------------------------------------------ what the user said it got wrong
    def doubt(self, words) -> list[str]:
        """The user said the camera misread these ("no I don't have a cup"): from now on a thing of that kind is
        reported only when the detector is very sure (UNLIKELY_SURE), as for things rarely at a desk. Measured
        2026-11-24: a cup was reported, and greeted, after the user had said three times there was none."""
        kinds = [k for k in COCO for w in words if k == w or k.endswith(" " + w)]
        if not kinds or self.doubts_path is None:
            return kinds
        known = self._doubted() | set(kinds)
        try:
            self.doubts_path.parent.mkdir(parents=True, exist_ok=True)
            self.doubts_path.write_text(json.dumps(sorted(known)), encoding="utf-8")
        except OSError:
            log.warning("could not save what the camera misread")
        return kinds

    def _doubted(self) -> set:
        if self.doubts_path is None:
            return set()
        try:
            stamp = self.doubts_path.stat().st_mtime
        except OSError:
            return set()
        if stamp != self._doubts[0]:
            try:
                self._doubts = (stamp, set(json.loads(self.doubts_path.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                return set()
        return self._doubts[1]

    def _unsure(self, kind: str, conf: float) -> bool:
        return conf < OBJECT_SURE or ((kind in UNLIKELY_INDOORS or kind in self._doubted()) and conf < UNLIKELY_SURE)

    def available(self) -> list[str]:
        return [n for n in (EXPRESSION, SEGMENTATION, OBJECTS_BETTER, OBJECTS) if (self.models / n).exists()]

    def _net(self, name: str):
        if name not in self._nets:
            path = self.models / name
            if not path.exists():
                self._nets[name] = None
            else:
                import cv2
                self._nets[name] = cv2.dnn.readNet(str(path))
        return self._nets[name]

    # ------------------------------------------------------------ one question each
    def expression(self, face112) -> tuple[str, float] | None:
        """The expression of an aligned 112x112 face (SFace's alignCrop uses the same five-point template)."""
        import cv2
        import numpy as np
        net = self._net(EXPRESSION)
        if net is None or face112 is None:
            return None
        img = cv2.cvtColor(face112, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = cv2.dnn.blobFromImage((img - 0.5) / 0.5)
        with self._lock:
            net.setInput(blob, "data")
            out = np.asarray(net.forward(["label"])[0]).reshape(-1)
        p = np.exp(out - out.max())
        p /= p.sum()
        i = int(p.argmax())
        return EXPRESSIONS[i], float(p[i])

    def person_mask(self, frame):
        """Which pixels are a person (H x W, 1 = person), or None."""
        import cv2
        import numpy as np
        net = self._net(SEGMENTATION)
        if net is None:
            return None
        h, w = frame.shape[:2]
        img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (192, 192)).astype(np.float32) / 255.0
        blob = cv2.dnn.blobFromImage((img - 0.5) / 0.5)
        with self._lock:
            net.setInput(blob)
            out = net.forward()[0]
        out = cv2.resize(out.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR)
        return np.argmax(out, axis=2).astype(np.uint8)

    def objects(self, frame) -> list[tuple[str, float, list]]:
        """Things in view: (kind, confidence, [x1, y1, x2, y2]) in the frame's pixels. YOLOX when it is there
        (more accurate; the user, 2026-11-23: worth it if under a second), else NanoDet."""
        import cv2
        import numpy as np
        if (self.models / OBJECTS_BETTER).exists():
            return self._yolox(frame)
        net = self._net(OBJECTS)
        if net is None:
            return []
        img, (top, left, newh, neww) = _letterbox(frame)
        img = (img.astype(np.float32) - np.array([103.53, 116.28, 123.675], np.float32)) / \
            np.array([57.375, 57.12, 58.395], np.float32)
        with self._lock:
            net.setInput(cv2.dnn.blobFromImage(img))
            outs = net.forward(net.getUnconnectedOutLayersNames())
        dets = _nanodet_post(outs)
        h, w = frame.shape[:2]
        out = []
        for x1, y1, x2, y2, conf, cls in dets:
            if self._unsure(COCO[int(cls)], float(conf)):
                continue
            box = [max((x1 - left) * w / neww, 0), max((y1 - top) * h / newh, 0),
                   min((x2 - left) * w / neww, w), min((y2 - top) * h / newh, h)]
            out.append((COCO[int(cls)], float(conf), box))
        return out

    def _yolox(self, frame) -> list[tuple[str, float, list]]:
        """YOLOX-S as in the OpenCV zoo (yolox.py): pad to 640 x 640 with grey, raw BGR values, decode on grids."""
        import cv2
        import numpy as np
        net = self._net(OBJECTS_BETTER)
        h, w = frame.shape[:2]
        ratio = min(640 / h, 640 / w)
        padded = np.full((640, 640, 3), 114.0, np.float32)
        padded[: int(h * ratio), : int(w * ratio)] = cv2.resize(frame, (int(w * ratio), int(h * ratio)),
                                                                interpolation=cv2.INTER_LINEAR)
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis]
        with self._lock:
            net.setInput(blob)
            dets = np.array(net.forward(net.getUnconnectedOutLayersNames())[0][0])
        if getattr(self, "_grids", None) is None:
            self._grids = _yolox_grids()
        grids, strides = self._grids
        dets[:, :2] = (dets[:, :2] + grids) * strides
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * strides
        xyxy = np.column_stack([dets[:, 0] - dets[:, 2] / 2, dets[:, 1] - dets[:, 3] / 2,
                                dets[:, 0] + dets[:, 2] / 2, dets[:, 1] + dets[:, 3] / 2])
        scores = dets[:, 4:5] * dets[:, 5:]
        best, cls = scores.max(axis=1), scores.argmax(axis=1)
        keep = cv2.dnn.NMSBoxesBatched(xyxy.tolist(), best.tolist(), cls.tolist(), 0.35, 0.5)
        out = []
        for i in np.asarray(keep).reshape(-1) if len(keep) else []:
            conf, kind = float(best[i]), COCO[int(cls[i])]
            if self._unsure(kind, conf):
                continue
            x1, y1, x2, y2 = (xyxy[i] / ratio).tolist()
            out.append((kind, conf, [max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)]))
        return out

    def things_available(self) -> bool:
        return (self.models / THINGS).exists() and (self.models / THINGS).with_suffix(".labels.json").exists()

    def things(self, frame) -> list[tuple[str, float, list]]:
        """The things in the whole room: (kind, confidence, [x1, y1, x2, y2]) from D-FINE-M (365 kinds), best per
        kind. Kinds the user said it misread need UNLIKELY_SURE. [] when the model is not there."""
        import cv2
        import numpy as np
        if not self.things_available():
            return []
        if self._nets.get(THINGS) is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 6
            self._nets[THINGS] = (ort.InferenceSession(str(self.models / THINGS), opts,
                                                       providers=["CPUExecutionProvider"]),
                                  [thing_word(w) for w in json.loads((self.models / THINGS).with_suffix(
                                      ".labels.json").read_text(encoding="utf-8"))])
        sess, labels = self._nets[THINGS]
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]
        with self._lock:
            logits, boxes = sess.run(None, {"pixel_values": x})
        p = 1.0 / (1.0 + np.exp(-logits[0]))
        doubted = self._doubted()
        best: dict[str, tuple[float, list]] = {}
        for q, c in zip(*np.where(p >= THINGS_SURE), strict=False):
            kind, conf = labels[c], float(p[q, c])
            if kind in doubted and conf < UNLIKELY_SURE:
                continue
            if conf > best.get(kind, (0.0, None))[0]:
                cx, cy, bw, bh = boxes[0, q].tolist()
                best[kind] = (conf, [max((cx - bw / 2) * w, 0), max((cy - bh / 2) * h, 0),
                                     min((cx + bw / 2) * w, w), min((cy + bh / 2) * h, h)])
        return sorted(((k, c, b) for k, (c, b) in best.items()), key=lambda t: -t[1])

    # ------------------------------------------------------------ a person, described
    def describe(self, frame, face_row, face112, mask=None, objects=None) -> dict:
        """What code can tell about one person in view, in words: {"top", "hair", "expression", "with"}."""
        from .faces import colour_word
        out: dict = {}
        x, y, w, h = (int(round(float(v))) for v in face_row[:4])
        fh, fw = frame.shape[:2]
        if mask is None:
            mask = self.person_mask(frame)

        def theirs(y0, y1, x0, x1):
            y0, y1, x0, x1 = max(0, y0), min(fh, y1), max(0, x0), min(fw, x1)
            if y1 - y0 < 8 or x1 - x0 < 8:
                return None
            region = frame[y0:y1, x0:x1].reshape(-1, 3)
            if mask is not None:
                keep = mask[y0:y1, x0:x1].reshape(-1) > 0
                region = region[keep]
            return region
        top = theirs(y + int(1.3 * h), y + int(2.6 * h), x - int(0.2 * w), x + int(1.2 * w))
        if top is not None:
            out["top"] = colour_word(top)
        hair = theirs(y - int(0.3 * h), y + int(0.1 * h), x + int(0.1 * w), x + int(0.9 * w))
        if hair is not None:
            out["hair"] = hair_word(hair)
        expr = self.expression(face112)
        if expr and expr[1] >= EXPRESSION_SURE and expr[0] in REPORTED_EXPRESSIONS:
            out["expression"] = expr[0]
        near, worn = [], []
        cx = x + w / 2
        for kind, _conf, (x1, y1, x2, y2) in objects if objects is not None else self.objects(frame):
            if kind in FURNITURE:
                continue
            ox, oy = (x1 + x2) / 2, (y1 + y2) / 2
            if kind in ("cat", "dog") or (abs(ox - cx) < 3.5 * w and oy > y - h):     # beside or below them
                word = SAY.get(kind, f"a {kind}")
                bucket = worn if kind in WORN else near
                if word not in bucket:
                    bucket.append(word)
        if near:
            out["with"] = near[:3]
        if worn:
            out["wearing"] = worn[:2]
        return {k: v for k, v in out.items() if v}


def thing_word(label: str) -> str:
    """An Objects365 label as a plain word: "Monitor/TV" -> "monitor", "Head Phone" -> "headphones"."""
    word = label.split("/")[0].strip().lower()
    return {"head phone": "headphones", "trash bin can": "trash can", "canned": "can", "cell phone": "phone"}.get(word, word)


def _yolox_grids(size=(640, 640), strides=(8, 16, 32)):
    import numpy as np
    grids, expanded = [], []
    for stride in strides:
        h, w = size[0] // stride, size[1] // stride
        xv, yv = np.meshgrid(np.arange(w), np.arange(h))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        expanded.append(np.full((h * w, 1), stride))
    return np.concatenate(grids), np.concatenate(expanded)


def _letterbox(frame, size=(416, 416)):
    """As the OpenCV zoo's NanoDet demo: resize keeping the aspect, pad to a square."""
    import cv2
    h, w = frame.shape[:2]
    top, left, newh, neww = 0, 0, size[0], size[1]
    if h == w:
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), (0, 0, size[0], size[1])
    scale = h / w
    if scale > 1:
        newh, neww = size[0], int(size[1] / scale)
        img = cv2.resize(frame, (neww, newh), interpolation=cv2.INTER_AREA)
        left = int((size[1] - neww) * 0.5)
        img = cv2.copyMakeBorder(img, 0, 0, left, size[1] - neww - left, cv2.BORDER_CONSTANT, value=0)
    else:
        newh, neww = int(size[0] * scale), size[1]
        img = cv2.resize(frame, (neww, newh), interpolation=cv2.INTER_AREA)
        top = int((size[0] - newh) * 0.5)
        img = cv2.copyMakeBorder(img, top, size[0] - newh - top, 0, 0, cv2.BORDER_CONSTANT, value=0)
    return img, (top, left, newh, neww)


def _nanodet_post(preds, strides=(8, 16, 32, 64), size=(416, 416), reg_max=7, prob=0.35, iou=0.6):
    """NanoDet's decoding, as in the OpenCV zoo (nanodet.py): rows of x1, y1, x2, y2, confidence, class."""
    import cv2
    import numpy as np
    project = np.arange(reg_max + 1)
    # The outputs are matched by shape, not by order: OpenCV 5 returns them in another order than the zoo's
    # demo expects (measured: 2704 box rows against 1690 score rows). Per stride: n x 80 scores, n x 32 boxes.
    outs = [p.squeeze(axis=0) if p.ndim == 3 else p for p in preds]
    by_rows: dict[int, dict] = {}
    for p in outs:
        by_rows.setdefault(p.shape[0], {})["box" if p.shape[1] == 4 * (reg_max + 1) else "cls"] = p
    boxes, scores = [], []
    for stride in strides:
        fh, fw = size[0] // stride, size[1] // stride
        pair = by_rows.get(fh * fw, {})
        if "cls" not in pair or "box" not in pair:
            continue
        cls_score, bbox_pred = pair["cls"], pair["box"]
        xv, yv = np.meshgrid(np.arange(fw) * stride, np.arange(fh) * stride)
        anchors = np.column_stack((xv.flatten() + 0.5 * (stride - 1), yv.flatten() + 0.5 * (stride - 1)))
        e = np.exp(bbox_pred.reshape(-1, reg_max + 1))
        dist = (e / e.sum(axis=1, keepdims=True)) @ project
        dist = dist.reshape(-1, 4) * stride
        x1 = np.clip(anchors[:, 0] - dist[:, 0], 0, size[1])
        y1 = np.clip(anchors[:, 1] - dist[:, 1], 0, size[0])
        x2 = np.clip(anchors[:, 0] + dist[:, 2], 0, size[1])
        y2 = np.clip(anchors[:, 1] + dist[:, 3], 0, size[0])
        boxes.append(np.column_stack([x1, y1, x2, y2]))
        scores.append(cls_score)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    wh = boxes.copy()
    wh[:, 2:4] -= wh[:, 0:2]
    cls, conf = scores.argmax(axis=1), scores.max(axis=1)
    keep = cv2.dnn.NMSBoxes(wh.tolist(), conf.tolist(), prob, iou)
    if len(keep) == 0:
        return []
    keep = np.asarray(keep).reshape(-1)
    return [(*boxes[i], conf[i], cls[i]) for i in keep]
