"""Export microsoft/wavlm-base-plus-sv (MIT) to ONNX for speech/voices.py: fixed 3 s windows (a variable length
export gave different vectors from the original), checked against the original model.

    python scripts/export_voice.py     (needs the `onnx` package where it runs)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "models" / "audio" / "speaker_wavlm_base_plus_sv.onnx"
REPO = "microsoft/wavlm-base-plus-sv"
N = 48000


def main() -> int:
    import onnxruntime as ort
    import torch
    from transformers import WavLMForXVector

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, v):
            return self.m(input_values=v).embeddings

    torch.onnx.export(Wrap(WavLMForXVector.from_pretrained(REPO).eval()), (torch.randn(1, N) * 0.1,), str(OUT),
                      input_names=["input_values"], output_names=["embedding"], opset_version=17, dynamo=False)
    ref = WavLMForXVector.from_pretrained(REPO).eval()       # a fresh copy: the export changes the traced one
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    x = (np.random.default_rng(0).standard_normal((1, N)) * 0.1).astype(np.float32)
    a = sess.run(None, {"input_values": x})[0][0]
    with torch.inference_mode():
        b = ref(input_values=torch.from_numpy(x)).embeddings.numpy()[0]
    print("saved", OUT, "cosine to the original", round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
