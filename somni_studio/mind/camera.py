"""The PC's webcam as a presence sensor (the user's request, 2026-11-22: "use the webcam to learn when to
talk to me").

Every EVERY_S seconds a short burst of tiny grayscale frames (96x72, 4 frames in one second) is read
through ffmpeg (DirectShow), compared, and thrown away. What is kept is numbers only: how much of the
picture changed (movement), how bright it is (too dark to see), and when movement was last seen.
  * No picture is ever written to disk, shown, sent anywhere or kept in memory after the check.
  * Nobody is recognised: this tells "something moved in front of the PC", not who.
  * The camera is opened for about three seconds at a time, so other programs can still use it; when
    another program holds it, the check backs off for a few minutes.
Movement counts as "seen" for the moment (presence.py), and someone appearing is a journal happening.
Off unless mind.webcam names a camera (the device name Windows shows, e.g. "onn USB 2.0 webcam").
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

EVERY_S = 30.0
BUSY_BACKOFF_S = 300.0
WIDTH, HEIGHT, FRAMES = 96, 72, 4
PIXEL_CHANGE = 20              # brightness levels (0-255) a pixel must change by to count
MOTION_SHARE = 0.01            # share of pixels that changed between two frames of a burst: movement
ARRIVAL_SHARE = 0.10           # share changed since the last burst: the scene changed (someone came or went)
DARK = 12                      # mean brightness below this: too dark to see anything


FAILED_AFTER = 3              # grabs in a row that gave nothing: the device is reported (another may work)


def ffmpeg_grab(device: str) -> list | None:
    """FRAMES tiny grayscale frames from the camera, as numpy arrays; None if it cannot be read."""
    import numpy as np
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"video={device}",
           "-vf", f"fps=4,scale={WIDTH}:{HEIGHT}", "-frames:v", str(FRAMES), "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    size = WIDTH * HEIGHT
    if out.returncode != 0 or len(out.stdout) < 2 * size:
        return None
    n = len(out.stdout) // size
    return list(np.frombuffer(out.stdout[: n * size], dtype=np.uint8).reshape(n, HEIGHT, WIDTH).astype(np.int16))


LOOK_W, LOOK_H = 640, 480     # a colour frame for the face processor (faces.py), only when it is on
LOOK_TRIES, LOOK_RETRY_S = 3, 1.5   # a colour grab right after the burst often finds the webcam still busy
LOOK_EVERY_S = 5.0             # how often it looks during a visit or while gathering a baseline
LOOK_IDLE_S = 300.0            # otherwise movement is looked at this often at most (the webcam light blinks)
PRESENT_S = 600.0              # movement this recent: someone is at the camera, for the scene model


def ffmpeg_look(device: str):
    """One 640x480 colour frame (BGR, numpy) for perception processors; never written anywhere."""
    import numpy as np
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"video={device}",
           "-vf", f"scale={LOOK_W}:{LOOK_H}", "-frames:v", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    size = LOOK_W * LOOK_H * 3
    if out.returncode != 0 or len(out.stdout) < size:
        return None
    return np.frombuffer(out.stdout[:size], dtype=np.uint8).reshape(LOOK_H, LOOK_W, 3).copy()


def changed(a, b) -> float:
    import numpy as np
    return float((np.abs(a - b) > PIXEL_CHANGE).mean())


class WebcamPresence:
    def __init__(self, device: Callable[[], str], clock=time.time,
                 grab: Callable[[str], list | None] = ffmpeg_grab,
                 on_arrival: Callable[[str], None] | None = None, looker=None,
                 look_grab: Callable[[str], object] = ffmpeg_look, scene=None, sight=None) -> None:
        self.device, self.clock, self.grab, self.on_arrival = device, clock, grab, on_arrival
        self.scene = scene              # scene.SceneWatch: what is going on, in a sentence (also fed from here)
        self.sight = sight              # sight.SightWatch: the things in view, each check while someone is there
        # A perception processor (faces.FaceWatch) given colour frames: this sensor owns the webcam, and
        # DirectShow serves one reader at a time, so processors get frames from here, never open it.
        self.looker, self.look_grab = looker, look_grab
        self.seen_at: float | None = None
        self.state = "off"
        self.brightness: float | None = None
        self._last = None               # the last frame of the previous burst (numbers only, replaced each time)
        self._next = 0.0
        self._looked_at = -LOOK_IDLE_S
        self._device_lock = threading.Lock()          # one reader of the webcam at a time, even from here
        self.on_failed: Callable[[], None] | None = None   # FAILED_AFTER grabs in a row gave nothing (mind/scout.py)
        self.pace: Callable[[], float] | None = None       # a multiplier on EVERY_S (workspace reflexes: alert looks sooner)
        self._failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check(self) -> str:
        """One look. Returns the state: off | busy | dark | movement | still."""
        device = self.device()
        if not device:
            self.state, self._last = "off", None
            return self.state
        with self._device_lock:
            frames = self.grab(device)
        if not frames:
            self.state, self._next = "busy", self.clock() + BUSY_BACKOFF_S
            self._failures += 1
            if self._failures >= FAILED_AFTER and self.on_failed is not None:
                self._failures = 0
                self.on_failed()
            return self.state
        self._failures = 0
        self.brightness = float(sum(f.mean() for f in frames) / len(frames))
        if self.brightness < DARK:
            self.state, self._last = "dark", None
            return self.state
        motion = max(changed(frames[i], frames[i - 1]) for i in range(1, len(frames)))
        arrival = changed(frames[0], self._last) if self._last is not None else 0.0
        self._last = frames[-1]
        del frames
        if motion >= MOTION_SHARE or arrival >= ARRIVAL_SHARE:
            was_recent = self.seen_at is not None and self.clock() - self.seen_at < 600
            self.seen_at = self.clock()
            self.state = "movement"
            if not was_recent and self.on_arrival is not None:
                self.on_arrival(f'movement seen by the camera "{device}"')
        else:
            self.state = "still"
        # One colour frame per check, shared by whoever needs it (faces, sight, scene): one webcam open, not three.
        held: dict = {}

        def frame():
            if "f" not in held:
                held["f"] = self._grab_colour(device)
            return held["f"]
        self._look(device, frame)
        self._sight_look(frame)
        self._scene_look(device, frame)
        held.clear()
        return self.state

    def _present(self) -> bool:
        return self.seen_at is not None and self.clock() - self.seen_at < PRESENT_S

    def _sight_look(self, frame: Callable[[], object]) -> None:
        """The detector (sight.SightWatch), each check while someone has moved in front of the camera lately."""
        if self.sight is None or not self.sight.active():
            return
        if not self._present():
            if self.sight.formed:
                self.sight.reset()
            return
        try:
            f = frame()
            if f is not None:
                self.sight.look(f)
        except Exception:
            log.exception("sight failed on a frame")

    def _scene_look(self, device: str, frame: Callable[[], object] | None = None) -> None:
        """The scene model (scene.SceneWatch), while someone has moved in front of the camera lately."""
        if self.scene is None:
            return
        if not self.scene.due(self._present()):
            return
        try:
            f = frame() if frame is not None else self._grab_colour(device)
            if f is not None:
                self.scene.look(f)
        except Exception:
            log.exception("the scene model failed on a frame")

    def _look(self, device: str, frame: Callable[[], object] | None = None) -> None:
        if self.looker is None or not self.looker.enabled():
            return
        wants = self.looker.wants_looks()
        if not wants and (self.state != "movement" or self.clock() - self._looked_at < LOOK_IDLE_S):
            return
        try:
            f = frame() if frame is not None else self._grab_colour(device)
            if f is None:
                return                   # not counted as a look: the next check tries again (measured below)
            self._looked_at = self.clock()
            self.looker.look(f)
        except Exception:
            log.exception("a perception processor failed on a frame")

    def _grab_colour(self, device: str):
        """The colour frame, retried: opened right after the grey burst, the webcam is often still busy
        (measured 2026-11-23: 2 of 3 grabs failed; the first live look got no frame, so nobody was seen)."""
        for attempt in range(LOOK_TRIES):
            with self._device_lock:
                frame = self.look_grab(device)
            if frame is not None:
                return frame
            if attempt + 1 < LOOK_TRIES:
                self._stop.wait(LOOK_RETRY_S)
        return None

    def frame_now(self):
        """A colour frame on request (the mind's camera_look), from this sensor, the webcam's one owner."""
        device = self.device()
        if not device:
            return None
        return self._grab_colour(device)

    def next_in(self) -> float:
        """Seconds to the next check: sooner during a visit or a baseline."""
        if self.looker is not None and self.looker.wants_looks():
            return LOOK_EVERY_S
        if self.pace is not None:
            try:
                return max(10.0, min(60.0, EVERY_S * float(self.pace())))
            except Exception:
                pass
        return EVERY_S

    def describe(self) -> str:
        if self.state == "movement" or (self.seen_at and self.clock() - self.seen_at < 600):
            return f"movement {int(self.clock() - self.seen_at)} s ago"
        return self.state

    # ------------------------------------------------------------ background
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="somni-webcam", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(5.0):
            if self.clock() < self._next:
                continue
            self._next = self.clock() + EVERY_S
            try:
                self.check()
                self._next = self.clock() + self.next_in()
            except Exception:
                log.exception("the webcam check failed")
                self._next = self.clock() + BUSY_BACKOFF_S
