"""Tone of voice (docs/sentient-design.md, W8): how the user said it, relative to how they usually sound.

No emotion model. Speech-emotion models are trained on actors and score poorly on one real person's everyday voice,
and a wrong "you sound angry" does more harm than none. What is measured instead is cheap and honest, on the CPU, in
about a millisecond per second of audio:
  * loudness: RMS energy of the voiced frames, in dB
  * pace: words per second of voiced audio (from the transcript)
  * pitch movement: spread of a frame-wise pitch estimate (autocorrelation), in semitones
Each is compared with the user's own running baseline (mean and spread, slowly updated). The reading is a z-score per
feature and one number, `energy`: how much more animated than usual (-1..1). It moves arousal only (never valence),
and a strong reading becomes a proposal ("you sound more animated than usual") that has to win the stage like anything
else. Whether it helps is measured: readings are logged with the reaction that follows (concepts.py, calibration).
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

SR = 16000
FRAME = 512                 # 32 ms
HOP = 256
VOICED_DB = -45.0           # frames quieter than this are silence
BASE_ALPHA = 0.05           # how fast the baseline follows (about the last 20 utterances)
MIN_UTTERANCES = 5          # no reading until the baseline has this many
STRONG = 0.6                # |energy| at or above this becomes a proposal
FEATURES = ("loudness", "pace", "pitch_spread")


def _pitch(frame) -> float | None:
    """A frame's pitch in Hz by autocorrelation, 70..400 Hz, or None if not clearly voiced."""
    import numpy as np
    f = frame - frame.mean()
    if not f.any():
        return None
    ac = np.correlate(f, f, mode="full")[len(f) - 1:]
    lo, hi = SR // 400, SR // 70
    if hi >= len(ac):
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < 0.3 * ac[0]:
        return None
    return SR / lag


def features(samples, words: int) -> dict | None:
    import numpy as np
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < FRAME * 4:
        return None
    n = 1 + (len(x) - FRAME) // HOP
    frames = np.stack([x[i * HOP:i * HOP + FRAME] for i in range(n)])
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    voiced = db > VOICED_DB
    if voiced.sum() < 8:
        return None
    seconds = voiced.sum() * HOP / SR
    pitches = [p for p in (_pitch(f) for f in frames[voiced][::2]) if p]
    spread = 0.0
    if len(pitches) >= 4:
        semis = 12 * np.log2(np.array(pitches) / np.median(pitches))
        spread = float(np.std(semis))
    return {"loudness": float(db[voiced].mean()), "pace": words / max(0.5, seconds), "pitch_spread": spread}


class Tone:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.base = {f: {"mean": 0.0, "var": 1.0} for f in FEATURES}
        self.count = 0
        self.last: dict | None = None
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.base.update(d["base"])
            self.count = int(d["count"])
        except (OSError, ValueError, KeyError):
            pass

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            text = json.dumps({"base": self.base, "count": self.count})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(text, encoding="utf-8")
        except OSError:
            pass

    def hear(self, samples, text: str) -> dict | None:
        """One utterance. Returns the reading (or None while the baseline is still forming)."""
        feats = features(samples, len(text.split()))
        if feats is None:
            return None
        with self._lock:
            reading = None
            if self.count >= MIN_UTTERANCES:
                z = {f: (feats[f] - self.base[f]["mean"]) / math.sqrt(max(self.base[f]["var"], 1e-6)) for f in FEATURES}
                energy = max(-1.0, min(1.0, (z["loudness"] + z["pace"] + 0.5 * z["pitch_spread"]) / 5.0))
                reading = {"z": {f: round(v, 2) for f, v in z.items()}, "energy": round(energy, 3),
                           "words": self.words(energy)}
                self.last = reading
            for f in FEATURES:                           # then learn this utterance into the baseline
                b = self.base[f]
                if self.count == 0:
                    b["mean"], b["var"] = feats[f], 1.0
                else:
                    d = feats[f] - b["mean"]
                    b["mean"] += BASE_ALPHA * d
                    b["var"] = (1 - BASE_ALPHA) * (b["var"] + BASE_ALPHA * d * d)
            self.count += 1
        return reading

    @staticmethod
    def words(energy: float) -> str:
        if energy >= STRONG:
            return "more animated than usual (louder, faster)"
        if energy <= -STRONG:
            return "quieter and slower than usual"
        return "as usual"

    def snapshot(self) -> dict:
        with self._lock:
            return {"utterances": self.count, "ready": self.count >= MIN_UTTERANCES, "last": self.last}
