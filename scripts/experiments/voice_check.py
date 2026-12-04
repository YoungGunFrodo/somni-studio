"""Can the speaker model tell voices apart? (2026-12-03, the user: "telling people by their voice is an important
skill people have for when you cant see a person or when multiple are talking at once")

A sanity check with synthetic voices (Kokoro, Studio's own text-to-speech): same-voice vs different-voice
similarity of whole utterances, and whether the windows of an utterance with two voices disagree. Synthetic voices
are not people; real thresholds come from the user's own voice over time (speech/voices.py keeps its scores).

    python scripts/experiments/voice_check.py
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from somni_studio.speech.voices import VoicePrint, cosine  # noqa: E402

VOICES = ["am_michael", "am_adam", "am_eric", "af_heart", "af_bella", "bf_emma"]
SAY = ["Hey, can you turn the office lights down a little?",
       "I think I'm going to grab something to eat and then get back to work on the project.",
       "What's the weather supposed to be like tomorrow morning?",
       "Remind me in twenty minutes to check on the laundry, please."]


def resample(x: np.ndarray, sr: int, to: int = 16000) -> np.ndarray:
    n = int(len(x) * to / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def main() -> int:
    from kokoro_onnx import Kokoro
    tts = Kokoro(str(ROOT / "data/models/tts/kokoro-v1.0.onnx"), str(ROOT / "data/models/tts/voices-v1.0.bin"))
    vp = VoicePrint(ROOT / "data/models/audio")
    clips: dict[str, list[np.ndarray]] = {}
    for v in VOICES:
        clips[v] = []
        for s in SAY:
            audio, sr = tts.create(s, voice=v, speed=1.0, lang="en-us" if v[0] == "a" else "en-gb")
            clips[v].append(resample(np.asarray(audio, np.float32), sr))
    t = time.perf_counter()
    prints = {v: [vp.utterance(c)[0] for c in cs] for v, cs in clips.items()}
    n = sum(len(c) for c in clips.values())
    print(f"{n} utterances embedded in {time.perf_counter() - t:.1f} s")
    same = [cosine(a, b) for v in VOICES for a, b in itertools.combinations(prints[v], 2)]
    diff = [cosine(a, b) for v, w in itertools.combinations(VOICES, 2) for a in prints[v] for b in prints[w]]
    print(f"same voice:      min {min(same):.3f}  mean {np.mean(same):.3f}")
    print(f"different voice: max {max(diff):.3f}  mean {np.mean(diff):.3f}")
    gap_ok = min(same) > max(diff)
    print("separable by one threshold:", gap_ok, f"(any threshold between {max(diff):.3f} and {min(same):.3f})")
    # Enrol each voice from 2 utterances, identify the other 2.
    right = total = 0
    for v in VOICES:
        for p in prints[v][2:]:
            scores = {w: max(cosine(p, q) for q in prints[w][:2]) for w in VOICES}
            right += max(scores, key=scores.get) == v
            total += 1
    print(f"identify from 2 enrolled utterances: {right}/{total}")
    # Two voices in one recording: windows should split.
    mix = np.concatenate([clips["am_michael"][1], clips["af_bella"][1]])
    _whole, windows = vp.utterance(mix)
    enrolled = {w: prints[w][0] for w in VOICES}
    said = [max(enrolled, key=lambda w: cosine(win, enrolled[w])) for win in windows]
    print("two voices, one after the other: windows ->", said)
    return 0


if __name__ == "__main__":
    sys.exit(main())
