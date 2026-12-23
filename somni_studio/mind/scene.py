"""Seeing what is going on at the camera, in a sentence (the user, 2026-11-30: "im mostly interested in it being more
aware of things that it can actively see or hear").

The face and object models (faces.py, vision.py) say who is there and name 80 kinds of thing; they cannot say "the
user is eating at the desk" or "the user is looking at a phone". A small vision-language model can:
SmolVLM2-500M-Video-Instruct (Q8_0, 437 MB + 109 MB projector, data/models/vlm/smolvlm2-500m), run by llama.cpp's
server on the CPU (-ngl 0), so it never takes the graphics card from the chat model, training or a game. Measured
2026-11-30 on this PC: "The person is looking at a phone while sitting on a chair"; 3.7 s for one look with the
model loaded from disk each time, less with the server kept running.

While someone has moved in front of the camera lately, every EVERY_S seconds one frame (from the webcam's own reader,
camera.py) is sent to it in memory, as a JPEG in the request, and dropped: no picture is written anywhere. Only the
sentence is kept, and said as a percept when it differs from the last one said (or after REPEAT_S). What it means
and whether to say anything is the mind's to decide.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

EVERY_S = 90.0
REPEAT_S = 900.0               # the same scene said again after this
SAME = 0.5                     # word overlap at or above this: the same scene, said differently
PORT = 8096
MAX_TOKENS = 60
MIN_GAP_S = 30.0               # with sight: at most one look this often, however much changes
HEARTBEAT_S = 600.0            # with sight: a look this long after the last even if nothing changed
IDLE_STOP_S = 600.0            # nobody at the camera this long: the model's server is stopped (RAM, ~3 GB)
# What it is asked: what is happening, not what anyone looks like. These sentences go into the journal and can become
# memories, and the user did not ask Somni to keep notes on bodies or clothes (2026-12-03: the 4B model's first
# sentences began "A shirtless man with long hair").
PROMPT = ("In one short sentence, say what the person in this picture is doing and where (for example at the desk, "
          "eating, on the phone, talking into the microphone). Do not describe their body, hair, skin or clothes. "
          "If nobody is in it, say so and name the main things in view.")
WHO = ("The person here is {who}, recognised by face: call them \"{who}\" (not \"a man\" or \"the person\"). ")
WHO_MANY = "The people here are {who}, recognised by face: call them by those names. "
VLM = Path(__file__).resolve().parents[2] / "data" / "models" / "vlm"
# Measured 2026-12-03 on six webcam frames judged against the pictures (scripts/experiments/vlm_compare.py):
# Qwen3-VL-4B named the headphones, the gaming chair, the bowl of food and the can, about 5 s a look on 10 CPU
# threads; SmolVLM2-500M (the model before) called the RGB microphone "a pink and green mug" and "a game controller"
# and moved the user between bed, floor and couch within minutes. The first model whose files are present is used.
CHOICES = [
    ("qwen3vl-4b", "Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", 8),
    ("smolvlm2-500m", "SmolVLM2-500M-Video-Instruct-Q8_0.gguf", "mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf", 4),
]
MODELS = VLM / "smolvlm2-500m"
MODEL = "SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
PROJECTOR = "mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"


def prompt_for(who: list[str] | tuple = ()) -> str:
    names = [w for w in who if w]
    if not names:
        return PROMPT
    if len(names) == 1:
        return WHO.format(who=names[0]) + PROMPT
    return WHO_MANY.format(who=", ".join(names[:-1]) + " and " + names[-1]) + PROMPT


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2} - {"the", "and", "person", "picture"}


def same_scene(a: str, b: str) -> bool:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    return len(wa & wb) / len(wa | wb) >= SAME


class SceneModel:
    """The vision-language model behind a llama.cpp server on the CPU, started on first use."""

    def __init__(self, server_exe: Path | None, folder: Path | None = None, port: int = PORT,
                 threads: int | None = None, clock=time.time, allowed=None) -> None:
        self.exe, self.port, self.clock = server_exe, port, clock
        # May the server start now? (service.card_lent: not during a sleep or training.) Checked at the one place
        # the server starts, so every path is covered: the camera loop, camera_look, look_at_my_page (2026-12-23:
        # it came back at 07:15 in a training night, past a check that lived only in the camera loop).
        self.allowed = allowed or (lambda: True)
        choice = next((c for c in CHOICES if (VLM / c[0] / c[1]).exists() and (VLM / c[0] / c[2]).exists()),
                      CHOICES[-1])
        if folder is not None:                      # an explicit folder (tests): the small model's files in it
            choice = ("", MODEL, PROJECTOR, 4)
        self.folder = folder if folder is not None else VLM / choice[0]
        self.model, self.projector = choice[1], choice[2]
        self.threads = threads or choice[3]
        self.used_at = 0.0
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.model.removesuffix(".gguf")

    def available(self) -> bool:
        return bool(self.exe and Path(self.exe).exists() and (self.folder / self.model).exists()
                    and (self.folder / self.projector).exists())

    def stop_if_idle(self, idle_s: float = IDLE_STOP_S) -> bool:
        """Free the model's memory when it has not looked for a while (it starts again on the next look)."""
        if self._proc is not None and self._proc.poll() is None and self.clock() - self.used_at >= idle_s:
            with self._lock:
                self.stop()
            log.info("scene model stopped after %.0f min without a look", idle_s / 60)
            return True
        return False

    def _url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _ready(self) -> bool:
        try:
            with urllib.request.urlopen(self._url() + "/health", timeout=2) as r:   # noqa: S310 - local server
                return r.status == 200
        except OSError:
            return False

    def _start(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        if not self.allowed():
            return False
        cmd = [str(self.exe), "-m", str(self.folder / self.model), "--mmproj", str(self.folder / self.projector),
               "--device", "none", "-ngl", "0", "--no-mmproj-offload", "-t", str(self.threads), "-c", "2048", "--host", "127.0.0.1",
               "--port", str(self.port)]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(120):
            if self._proc.poll() is not None:
                log.warning("the scene model stopped at start (exit %s)", self._proc.returncode)
                self._proc = None
                return False
            if self._ready():
                log.info("scene model ready on port %d (CPU)", self.port)
                return True
            time.sleep(0.5)
        return False

    def __call__(self, frame, who: list[str] | tuple = ()) -> str:
        """One sentence about a BGR frame (numpy), or "" when it cannot look. `who`: people recognised by face."""
        import cv2
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        del frame
        if not ok:
            return ""
        image = "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii")
        del jpeg
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                                          {"type": "text", "text": prompt_for(who)}]}],
                "max_tokens": MAX_TOKENS, "temperature": 0}
        with self._lock:
            if not self._start():
                return ""
            self.used_at = self.clock()
            req = urllib.request.Request(self._url() + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:                    # noqa: S310 - local server
                reply = json.loads(r.read().decode("utf-8"))
        text = str(reply["choices"][0]["message"].get("content") or "").strip()
        return re.split(r"(?<=[.!?])\s", text)[0][:200]

    def look_at(self, png: bytes, question: str, max_tokens: int = 300) -> str:
        """A few sentences about a picture Somni made (a screenshot of its own page), answering `question`."""
        image = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                                          {"type": "text", "text": question}]}],
                "max_tokens": max_tokens, "temperature": 0}
        with self._lock:
            if not self._start():
                return ""
            self.used_at = self.clock()
            req = urllib.request.Request(self._url() + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:                   # noqa: S310 - local server
                reply = json.loads(r.read().decode("utf-8"))
        return str(reply["choices"][0]["message"].get("content") or "").strip()

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None


class SceneWatch:
    """Looks now and then while someone is at the camera, and says when what is going on there changes."""

    def __init__(self, describe: Callable, enabled: Callable[[], bool], clock=time.time,
                 on_percept: Callable[[str], None] | None = None,
                 who: Callable[[object], list[str]] | None = None, sight=None) -> None:
        self.describe, self.enabled, self.clock, self.on_percept = describe, enabled, clock, on_percept
        self.who = who                                # who face recognition finds in a frame (faces.names_in)
        # sight.SightWatch: when it is working, a look is due when the things in view changed (or HEARTBEAT_S
        # passed), not every EVERY_S; the slow model runs about as often as something happens.
        self.sight = sight
        self.last = ""                                # the last sentence said
        self._said_at = -1e12
        self._looked_at = -1e12
        self.now = ""                                 # the latest sentence, said or not

    def due(self, present: bool) -> bool:
        off = not self.enabled()
        if off or not present:
            # Nobody there: free the model's RAM after IDLE_STOP_S. Off, a game, or a sleep/training
            # (service.card_lent): free it now (2026-12-23: ~3 GB held all through a training night).
            stop = getattr(self.describe, "stop_if_idle", None)
            if stop is not None:
                stop(0.0) if off else stop()
            return False
        since = self.clock() - self._looked_at
        if self.sight is not None and self.sight.active() and self.sight.formed:
            changed = self.sight.changed_at > self._looked_at
            return since >= HEARTBEAT_S or (changed and since >= MIN_GAP_S)
        return since >= EVERY_S

    def names(self, frame) -> list[str]:
        if self.who is None:
            return []
        try:
            return list(self.who(frame))
        except Exception:
            log.exception("could not tell who is at the camera")
            return []

    def describe_now(self, frame) -> str:
        """One sentence for a frame, with whoever face recognition sees named (the look-now path)."""
        names = self.names(frame)
        return self.describe(frame, names) if names else self.describe(frame)

    def look(self, frame) -> str:
        """Describe a frame; returns the percept said, or ""."""
        self._looked_at = self.clock()
        try:
            text = self.describe_now(frame)
        except Exception as exc:
            log.warning("the scene model could not look: %s", exc)
            return ""
        finally:
            del frame                                 # the picture is gone; the sentence only from here
        text = (text or "").strip()
        if not text:
            return ""
        self.now = text
        now = self.clock()
        if same_scene(text, self.last) and now - self._said_at < REPEAT_S:
            return ""
        self.last, self._said_at = text, now
        percept = f"at the camera: {text[0].lower()}{text[1:]}"
        if self.on_percept is not None:
            self.on_percept(percept)
        return percept


def server_exe(somni_repo: Path) -> Path | None:
    from ..engine.llama import tools_dir
    exe = tools_dir(somni_repo) / "llama.cpp-bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    return exe if exe.exists() else None
