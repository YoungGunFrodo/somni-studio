"""Somni's eyes and ears, whatever port or name they come under (2026-12-03; the user: "if the camera got plugged in
to a different port, that should not be enough for somni to lose its sight ... it wants to see the world").

Until now the mind used one camera and one microphone by their Windows names (mind.webcam, mind.microphone). The
webcam moved to another USB port, Windows renamed it ("onn USB 2.0 webcam" -> "Sonix Technology Co., Ltd.", the
chip maker), and Somni was blind and deaf for a day and a half without a word.

The scout looks at what the PC has every CHECK_S seconds (DirectShow's list, as ffmpeg sees it) and keeps a
camera and a microphone in use:
- a device is known by its hardware id (USB vendor:product) where it has one, so a new port or name is the same
  device; the user's settings are the first choice, then a device seen working before, then any real one that
  works when tried (virtual cameras from OBS or Twitch are not the world and are left alone);
- a device that stops working (listed but giving nothing, or gone) is noticed, another is tried, and the mind is
  told in plain words (a journal happening worth a thought), as is a new device found or the sense coming back;
- what was seen is kept in <home>/mind/devices.json, so it is remembered across restarts.
mind.seek_devices (on by default) lets it take any working device when the preferred one is missing; off, it keeps
to the settings' names.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

CHECK_S = 60
RETRY_BAD_S = 600              # a device that failed is tried again after this
KINDS = ("video", "audio")
WORDS = {"video": "camera", "audio": "microphone"}
HW = re.compile(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})", re.I)
LINE = re.compile(r'"(?P<name>[^"]+)" \((?P<kind>video|audio|none)\)')
ALT = re.compile(r'Alternative name "(?P<path>[^"]+)"')


@dataclass
class Found:
    name: str
    kind: str                   # video | audio
    path: str = ""              # DirectShow's device path (the "alternative name")
    hw: str = ""                # "0c45:636d" for a USB device

    @property
    def virtual(self) -> bool:
        """Software devices (OBS, Twitch, Steam's streaming microphone): not the world."""
        return self.path.startswith("@device_sw_") or "streaming" in self.name.lower() or \
            "virtual" in self.name.lower()

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.hw}" if self.hw else f"{self.kind}:name:{self.name.lower()}"


def parse(text: str) -> list[Found]:
    out: list[Found] = []
    for line in text.splitlines():
        m = LINE.search(line)
        if m:
            kind = m.group("kind")
            out.append(Found(m.group("name"), kind if kind != "none" else "video"))
            continue
        a = ALT.search(line)
        if a and out:
            out[-1].path = a.group("path")
            h = HW.search(out[-1].path)
            out[-1].hw = f"{h.group(1).lower()}:{h.group(2).lower()}" if h else ""
    return out


def ffmpeg_devices() -> list[Found]:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return []
    try:
        r = subprocess.run([exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                           capture_output=True, text=True, timeout=20, errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return parse(r.stderr + r.stdout)


def ffmpeg_hears(name: str) -> bool:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return False
    try:
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-i", f"audio={name}",
                            "-t", "0.5", "-f", "null", "-"], capture_output=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


class DeviceScout:
    def __init__(self, store: Path, preferred: Callable[[], dict], tries: dict[str, Callable[[str], bool]],
                 tell: Callable[[str, float], None] | None = None, seek: Callable[[], bool] = lambda: True,
                 devices: Callable[[], list[Found]] = ffmpeg_devices, clock=time.time) -> None:
        self.store, self.preferred, self.tries, self.devices = store, preferred, tries, devices
        self.tell, self.seek, self.clock = tell or (lambda text, attention: None), seek, clock
        self.known: dict[str, dict] = {}
        self.using: dict[str, str] = {k: "" for k in KINDS}       # kind -> device name in use
        self._bad: dict[str, float] = {}                         # device key -> when it last failed
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._load()

    # ------------------------------------------------------------ what the senses ask
    def camera(self) -> str:
        return self.using["video"]

    def microphone(self) -> str:
        return self.using["audio"]

    def failed(self, kind: str) -> None:
        """A sense reports its device gave nothing: try another at once."""
        with self._lock:
            name = self.using[kind]
            if not name:
                return
            self._bad[self._key_of(kind, name)] = self.clock()
        self.check()

    # ------------------------------------------------------------ the look around
    def check(self) -> dict:
        found = [d for d in self.devices() if d.kind in KINDS]
        with self._lock:
            first_look = not self.known                         # everything is new once: not news
            fresh = set()
            for d in found:
                if d.key not in self.known:
                    fresh.add(d.key)
                row = self.known.setdefault(d.key, {"kind": d.kind, "names": [], "worked": False,
                                                     "virtual": d.virtual, "first_seen": self.clock()})
                if d.name not in row["names"]:
                    row["names"].append(d.name)
                row["last_seen"] = self.clock()
            for kind in KINDS:
                self._choose(kind, [d for d in found if d.kind == kind], set() if first_look else fresh)
            self._save()
            return dict(self.using)

    def _choose(self, kind: str, found: list[Found], fresh: set[str]) -> None:
        before = self.using[kind]
        names = {d.name: d for d in found}
        current = names.get(before)
        if current is not None and not self._is_bad(current):
            for d in (d for d in found if d.key in fresh and not d.virtual and d.name != before):
                self.tell(f"a new {WORDS[kind]} appeared: \"{d.name}\"", 0.4)
            return                                            # still there and not failing: keep it
        want = str(self.preferred().get(kind) or "")
        wanted_key = next((k for k, row in self.known.items() if want and want in row["names"]), None)
        real = [d for d in found if not d.virtual and not self._is_bad(d)]
        order = ([d for d in real if d.name == want] + [d for d in real if wanted_key and d.key == wanted_key and
                                                          d.name != want])
        if self.seek():
            order += sorted((d for d in real if d not in order), key=lambda d: not self.known[d.key]["worked"])
        chosen = ""
        for d in order:
            if self.tries[kind](d.name):
                chosen = d.name
                self.known[d.key]["worked"] = True
                break
            self._bad[d.key] = self.clock()
        self.using[kind] = chosen
        word = WORDS[kind]
        if chosen and not before:
            same = wanted_key and self._key_of(kind, chosen) == wanted_key and chosen != want
            self.tell(f"I can {'see' if kind == 'video' else 'hear'} again: the {word} "
                      f"{'(the same one, under a new name) ' if same else ''}\"{chosen}\" works", 0.6)
        elif chosen and chosen != before and self._key_of(kind, chosen) == self._key_of(kind, before):
            self.tell(f"my {word} is the same one under a new name now: \"{chosen}\" (it was \"{before}\")", 0.3)
        elif chosen and chosen != before:
            self.tell(f"I switched {word}s: \"{before}\" stopped working, \"{chosen}\" works", 0.6)
        elif before and not chosen:
            self.tell(f"I lost my {word}: \"{before}\" stopped working (unplugged, or another program has it), "
                      f"and no other {word} works", 0.9)
        for d in (d for d in found if d.key in fresh and not d.virtual and d.name != chosen):
            self.tell(f"a new {word} appeared: \"{d.name}\"", 0.4)

    def _key_of(self, kind: str, name: str) -> str:
        for key, row in self.known.items():
            if row["kind"] == kind and name in row["names"]:
                return key
        return f"{kind}:name:{name.lower()}"

    def _is_bad(self, d: Found) -> bool:
        at = self._bad.get(d.key)
        return at is not None and self.clock() - at < RETRY_BAD_S

    # ------------------------------------------------------------ memory
    def _load(self) -> None:
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
            self.known = data.get("known", {})
            self.using.update({k: str(v) for k, v in (data.get("using") or {}).items() if k in KINDS})
        except (OSError, ValueError):
            self.known = {}

    def _save(self) -> None:
        try:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            self.store.write_text(json.dumps({"known": self.known, "using": self.using}, indent=1), encoding="utf-8")
        except OSError:
            log.warning("could not keep the devices seen in %s", self.store)

    # ------------------------------------------------------------ background
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="somni-scout", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:
                log.exception("looking for devices failed")
            if self._stop.wait(CHECK_S):
                return
