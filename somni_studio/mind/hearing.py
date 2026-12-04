"""Hearing: what kind of sound is around the PC (the user, 2026-11-30: "im mostly interested in it being more aware of
things that it can actively see or hear").

Every EVERY_S seconds, LISTEN_S seconds of the microphone named in settings (mind.microphone, its Windows name) are
read through ffmpeg into memory and labelled by YAMNet (521 kinds of sound from AudioSet: speech, music, a doorbell,
typing, a dog, a kettle..., data/models/audio/yamnet, MIT), about 16 ms on the CPU. Then the audio is dropped:
  * nothing heard is written anywhere, sent anywhere or kept after the check; no words are transcribed;
  * what is kept is the kind of sound ("Music", "Speech") and when it changed.
A change is a percept for the journal: a new sound at once ("heard near the PC: music"), quiet only after it has
lasted QUIET_CHECKS checks (talk has pauses), and the same sound again only after SOUND_MEMORY_S. What a sound
means and whether it is worth a word is the mind's to decide, not this file's.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

EVERY_S = 20.0
LISTEN_S = 3.0
BUSY_BACKOFF_S = 300.0
RATE = 16_000
CONFIDENT = -1.0               # YAMNet's score (a logit) above which a kind of sound is taken as heard
QUIET_CHECKS = 2               # quiet this many checks in a row before "it went quiet" is said
SOUND_MEMORY_S = 300.0         # the same sound coming back within this is not news again
QUIET_LABELS = {"Silence"}
MODEL = Path(__file__).resolve().parents[2] / "data" / "models" / "audio" / "yamnet"


def ffmpeg_listen(device: str, seconds: float = LISTEN_S):
    """`seconds` of the microphone as 16 kHz mono floats (numpy), in memory only; None if it cannot be read."""
    import numpy as np
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"audio={device}", "-t", str(seconds),
           "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=seconds + 15,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or len(out.stdout) < RATE:            # under half a second: not a reading
        return None
    return np.frombuffer(out.stdout, dtype=np.int16).astype(np.float32) / 32768.0


FAILED_AFTER = 3              # listens in a row that gave nothing: the device is reported (mind/scout.py)

class SoundLabels:
    """YAMNet: audio in, the kinds of sound heard out. Its front end (log-mel, 25 ms windows every 10 ms, 64 bands
    125-7500 Hz, 0.96 s patches) is computed here; checked 2026-11-30 on a tone (Beep), noise (White noise) and a
    quiet room (Silence)."""

    def __init__(self, folder: Path = MODEL) -> None:
        self.folder = folder
        self._session = None
        self._labels: list[str] = []
        self._mel = None

    def available(self) -> bool:
        return (self.folder / "yamnet_onnx" / "yamnet.onnx").exists()

    def _load(self) -> None:
        import numpy as np
        import onnxruntime as ort
        self._labels = [x.strip() for x in (self.folder / "labels.txt").read_text(encoding="utf-8").splitlines()]
        self._session = ort.InferenceSession(str(self.folder / "yamnet_onnx" / "yamnet.onnx"),
                                             providers=["CPUExecutionProvider"])
        hz2mel = lambda f: 1127.0 * np.log1p(f / 700.0)  # noqa: E731
        mel = hz2mel(np.linspace(0, RATE / 2, 257))[:, None]
        edges = np.linspace(hz2mel(125.0), hz2mel(7500.0), 66)
        lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
        w = np.maximum(0, np.minimum((mel - lower) / (center - lower), (upper - mel) / (upper - center)))
        w[0] = 0
        self._mel = w.astype(np.float32)

    def __call__(self, audio) -> list[tuple[str, float]]:
        """The kinds of sound heard, most certain first, each above CONFIDENT."""
        import numpy as np
        if self._session is None:
            self._load()
        if audio is None or len(audio) < 400 + 95 * 160:
            return []
        window = np.hanning(402)[1:-1].astype(np.float32)
        n = 1 + (len(audio) - 400) // 160
        frames = np.stack([audio[i * 160:i * 160 + 400] * window for i in range(n)])
        logmel = np.log(np.abs(np.fft.rfft(frames, 512)) @ self._mel + 0.001).astype(np.float32)
        patches = [self._session.run(None, {"audio": logmel[s:s + 96][None, None]})[0][0]
                   for s in range(0, logmel.shape[0] - 95, 48)]
        scores = np.mean(patches, 0)
        return [(self._labels[i], float(scores[i])) for i in np.argsort(-scores)[:5] if scores[i] > CONFIDENT]


class HearingWatch:
    """The microphone as a sense: listens now and then, and says when the kind of sound around changes."""

    def __init__(self, device: Callable[[], str], classify: Callable | None = None, clock=time.time,
                 listen: Callable = ffmpeg_listen, on_percept: Callable[[str, str], None] | None = None,
                 on_change: Callable[[str], None] | None = None) -> None:
        self.device, self.clock, self.listen, self.on_percept = device, clock, listen, on_percept
        self.on_change = on_change                    # every change of the kind of sound, said or not (now.py)
        self.classify = classify if classify is not None else SoundLabels()
        self.state = "off"                            # "quiet", a kind of sound, "busy" or "off"
        self.since = 0.0
        self._quiet_run = 0
        self._said: dict[str, float] = {}             # sound -> when last said
        self._next = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.on_failed: Callable[[], None] | None = None   # FAILED_AFTER listens gave nothing
        self._failures = 0

    def check(self) -> str:
        before = self.state
        state = self._check()
        if state != before and self.on_change is not None:
            self.on_change(state)                     # the picture follows the sound even when it is not news
        return state

    def _check(self) -> str:
        device = self.device()
        if not device:
            self.state = "off"
            return self.state
        audio = self.listen(device)
        if audio is None:
            self.state, self._next = "busy", self.clock() + BUSY_BACKOFF_S
            self._failures += 1
            if self._failures >= FAILED_AFTER and self.on_failed is not None:
                self._failures = 0
                self.on_failed()
            return self.state
        self._failures = 0
        heard = [label for label, _score in self.classify(audio) if label not in QUIET_LABELS]
        del audio                                     # the sound is gone; kinds of sound only from here
        now = self.clock()
        if not heard:
            self._quiet_run += 1
            if self.state not in ("quiet", "off", "busy") and self._quiet_run >= QUIET_CHECKS:
                self._say(f'it went quiet near the PC (the microphone "{device}")', "quiet")
            if self.state in ("off", "busy"):
                self.state, self.since = "quiet", now
            return self.state
        self._quiet_run = 0
        main = heard[0]
        if main != self.state:
            also = f" ({heard[1].lower()})" if len(heard) > 1 else ""
            if now - self._said.get(main, -1e12) > SOUND_MEMORY_S:
                self._said[main] = now
                self._say(f'heard near the PC: {main.lower()}{also} (the microphone "{device}")', main)
            else:
                self.state, self.since = main, now
        return self.state

    def _say(self, text: str, state: str) -> None:
        self.state, self.since = state, self.clock()
        if self.on_percept is not None:
            self.on_percept(text, state)

    def describe(self) -> str:
        if self.state in ("off", "busy"):
            return self.state
        return f"{self.state.lower()} for {int(self.clock() - self.since)} s"

    # ------------------------------------------------------------ background
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="somni-hearing", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(2.0):
            if self.clock() < self._next:
                continue
            self._next = self.clock() + EVERY_S
            try:
                self.check()
            except Exception:
                log.exception("the microphone check failed")
                self._next = self.clock() + BUSY_BACKOFF_S
