"""Telling people by their voice (2026-12-03, the user: "telling people by their voice is an important skill people
have for when you cant see a person or when multiple are talking at once").

A voiceprint is a 512-number vector from WavLM-base-plus-sv (Microsoft, MIT), exported to ONNX for fixed 3 s windows
(scripts/export_voice.py; same vectors as the original, ~120 ms a window on the CPU). An utterance is cut into 3 s
windows every 1.5 s; its print is the mean of the windows' prints, and windows that do not agree with each other
are how two voices in one recording are noticed.

Prints are learned the way faces are (mind/faces.py): from utterances whose speaker is known some other way (the
camera sees exactly one known person, or the speaker said who they are), a few per person, kept in
<home>/mind/people/voices.json (numbers and names only; the audio is never kept). Each match's score is kept too,
so the threshold can be set from the user's own voice rather than guessed (MATCH is the model card's 0.86 until
then).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL = "speaker_wavlm_base_plus_sv.onnx"
RATE = 16000
WINDOW = 3 * RATE
HOP = RATE * 3 // 2
MIN_SPEECH = int(1.0 * RATE)      # shorter than this: too little to tell a voice by
MATCH = 0.86                      # microsoft/wavlm-base-plus-sv model card; replaced by measurement
PRINTS_PER_PERSON = 24
CLOSE = 0.95                      # nearly the same as a print already kept: not kept again


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


class VoicePrint:
    """The speaker model, loaded on first use."""

    def __init__(self, models: Path, threads: int = 4) -> None:
        self.path = Path(models) / MODEL
        self.threads = threads
        self._sess = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.path.exists()

    def _session(self):
        if self._sess is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            self._sess = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        return self._sess

    def _window(self, x: np.ndarray) -> np.ndarray:
        # Raw samples, as the model's own feature extractor gives them (do_normalize is False for this model).
        with self._lock:
            out = self._session().run(None, {"input_values": x.astype(np.float32)[np.newaxis]})[0]
        return unit(out)

    def utterance(self, audio) -> tuple[np.ndarray | None, list[np.ndarray]]:
        """(print of the whole utterance, print of each window) for 16 kHz mono float audio; (None, []) if too short."""
        x = np.asarray(audio, np.float32).reshape(-1)
        if x.dtype != np.float32:
            x = x.astype(np.float32)
        if np.abs(x).max(initial=0) > 1.5:              # int16 samples
            x = x / 32768.0
        if len(x) < MIN_SPEECH:
            return None, []
        if len(x) < WINDOW:                             # repeat a short utterance to fill the window
            x = np.tile(x, WINDOW // len(x) + 1)[:WINDOW]
        starts = list(range(0, len(x) - WINDOW + 1, HOP))
        if starts[-1] + WINDOW < len(x) and len(x) - (starts[-1] + WINDOW) > HOP // 2:
            starts.append(len(x) - WINDOW)
        windows = [self._window(x[s:s + WINDOW]) for s in starts]
        return unit(np.mean(windows, axis=0)), windows


class Voices:
    """Whose voice it is: prints per person, matched by cosine similarity."""

    def __init__(self, path: Path, clock=time.time) -> None:
        self.path, self.clock = Path(path), clock
        self._lock = threading.Lock()
        self.people: dict[str, list[list[float]]] = {}
        self.scores: list[dict] = []                    # recent match scores, for setting MATCH from real use
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.people = data.get("people", {})
                self.scores = data.get("scores", [])[-500:]
            except (OSError, ValueError):
                log.warning("could not read %s; starting with no voices", self.path)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"people": self.people, "scores": self.scores[-500:]}), encoding="utf-8")
        tmp.replace(self.path)

    def known(self) -> list[str]:
        with self._lock:
            return sorted(self.people)

    def match(self, vec) -> tuple[str | None, float]:
        """The closest known person and the score (best over their prints)."""
        v = unit(vec)
        best, score = None, -1.0
        with self._lock:
            for name, prints in self.people.items():
                s = max((float(v @ unit(p)) for p in prints), default=-1.0)
                if s > score:
                    best, score = name, s
        return best, score

    def who(self, vec, threshold: float = MATCH) -> str | None:
        name, score = self.match(vec)
        return name if name is not None and score >= threshold else None

    def learn(self, name: str, vec) -> bool:
        """Keep a print for someone known by other means; False if it adds nothing new."""
        v = unit(vec)
        with self._lock:
            prints = self.people.setdefault(name, [])
            if any(float(v @ unit(p)) >= CLOSE for p in prints):
                return False
            prints.append([round(float(x), 5) for x in v])
            if len(prints) > PRINTS_PER_PERSON:
                prints.pop(0)
            self._save()
        return True

    def record(self, known_as: str | None, best: str | None, score: float) -> None:
        """A score with what it really was (known_as: the speaker by other means, or None), for calibration."""
        with self._lock:
            self.scores.append({"t": round(self.clock()), "known": known_as, "best": best, "score": round(score, 4)})
            self.scores = self.scores[-500:]
            self._save()

    def forget(self, name: str) -> bool:
        with self._lock:
            gone = self.people.pop(name, None) is not None
            if gone:
                self._save()
        return gone


def voices_in(windows: list[np.ndarray], same: float = MATCH) -> int:
    """How many different voices the windows of one utterance hold (greedy grouping by similarity)."""
    groups: list[np.ndarray] = []
    for w in windows:
        if not any(cosine(w, g) >= same for g in groups):
            groups.append(w)
    return len(groups)


FOLLOW_ON = 0.70                  # once someone has SETTLED prints, a new print must be at least this close to keep
SETTLED = 3
FRESH_S = 20.0                    # a voice result belongs to the request that follows it this soon


class VoiceWatch:
    """Each utterance said to Somni: whose voice, how many voices, and learning voices from the camera.

    Learning: when the camera matched exactly one named person in the last 30 s and the utterance holds one voice,
    its print is kept for them; once they have SETTLED prints, only a print that follows on from theirs (FOLLOW_ON)
    is kept, so a video playing nearby or someone off camera is not learned as them (as faces.py's baseline does).
    """

    def __init__(self, printer: VoicePrint, voices: Voices, seen=lambda: [], enabled=lambda: True,
                 clock=time.time) -> None:
        self.printer, self.voices, self.seen, self.enabled, self.clock = printer, voices, seen, enabled, clock
        self.last: dict | None = None
        self._lock = threading.Lock()

    def active(self) -> bool:
        try:
            return bool(self.enabled()) and self.printer.available()
        except Exception:
            return False

    def hear(self, audio) -> dict | None:
        if not self.active():
            return None
        whole, windows = self.printer.utterance(audio)
        del audio
        if whole is None:
            return None
        count = voices_in(windows)
        best, score = self.voices.match(whole)
        try:
            people = [label for label, _is_user in self.seen()]
        except Exception:
            log.exception("could not ask the camera who is in view")
            people = []
        known_as = people[0] if len(people) == 1 else None
        learned = False
        if known_as is not None and count == 1:
            mine = self.voices.people.get(known_as, [])
            follows = max((float(whole @ unit(p)) for p in mine), default=1.0)
            if len(mine) < SETTLED or follows >= FOLLOW_ON:
                learned = self.voices.learn(known_as, whole)
        self.voices.record(known_as, best, score)
        result = {"t": self.clock(), "who": best if best is not None and score >= MATCH else None,
                  "closest": best, "score": round(score, 3), "voices": count, "learned": learned,
                  "seen": known_as}
        with self._lock:
            self.last = result
        log.info("voice: %s (closest %s %.2f), %d voice(s)%s", result["who"] or "not known", best, score, count,
                 f", learned for {known_as}" if learned else "")
        return result

    def latest(self) -> dict | None:
        """The last utterance's result while it is fresh (it belongs to the request being answered)."""
        with self._lock:
            r = self.last
        return r if r is not None and self.clock() - r["t"] <= FRESH_S else None


def voice_note(result: dict | None) -> str | None:
    """A live note for the model when the voice says something worth knowing."""
    if not result:
        return None
    if result.get("voices", 1) > 1:
        return "I hear more than one voice in what was just said: someone else may be talking too."
    return None
