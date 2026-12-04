"""Export D-FINE-M (Objects365, Apache-2.0, ustc-community/dfine-medium-obj365) to ONNX for mind/vision.py, so Studio
runs it through onnxruntime like its other small models and never loads torch for seeing.

    python scripts/export_dfine.py            -> data/models/vision/object_detection_dfine_m_obj365.onnx (+ .labels.json)

Then it checks the ONNX model against the torch one on a synthetic picture.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "ustc-community/dfine-medium-obj365"
OUT = ROOT / "data" / "models" / "vision" / "object_detection_dfine_m_obj365.onnx"


def main() -> int:
    import numpy as np
    import torch
    from transformers import DFineForObjectDetection

    model = DFineForObjectDetection.from_pretrained(REPO).eval()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            out = self.m(pixel_values=pixel_values)
            return out.logits, out.pred_boxes

    wrap = Wrap(model)
    x = torch.rand(1, 3, 640, 640)
    torch.onnx.export(wrap, (x,), str(OUT), input_names=["pixel_values"], output_names=["logits", "boxes"],
                      opset_version=17, dynamo=False)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    OUT.with_suffix(".labels.json").write_text(json.dumps(labels), encoding="utf-8")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    lo, bo = sess.run(None, {"pixel_values": x.numpy()})
    with torch.inference_mode():
        lt, bt = wrap(x)
    print("saved", OUT, f"{OUT.stat().st_size / 1e6:.0f} MB; max diff logits {np.abs(lo - lt.numpy()).max():.4f}, "
          f"boxes {np.abs(bo - bt.numpy()).max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
