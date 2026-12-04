"""Is the user around, and is now a good moment to talk? (the user's request, 2026-11-22)

Signals, all read on this PC, nothing sent anywhere:
  * using the PC: seconds since the last keyboard or mouse input (Windows GetLastInputInfo);
  * gaming: the GPU guard has paused Somni for another program (never a moment to talk);
  * Studio open: a browser tab is connected to the studio (a remark can be shown in the chat);
  * seen: a presence, occupancy or motion sensor, a person, or a camera's person detection in
    Home Assistant turned on recently (works as soon as a camera with person detection is added);
  * just talked: the user finished a request a moment ago.
Each moment is summed up as a context ("just talked", "using the PC", "seen", "away") plus the part
of the day; timing.py learns which contexts get a reply.

When Studio is not open but the user is at the PC, a remark can also appear as a Windows
notification (mind.notify), so Somni can start a conversation.
"""
from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)

ACTIVE_INPUT_S = 120          # input this recent: using the PC
SEEN_S = 600                  # a presence sensor this recent: seen
JUST_TALKED_S = 180
PRESENCE_WORDS = ("presence", "occupancy", "motion", "person", "people", "someone")


class _LastInput(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def input_idle_s() -> float | None:
    """Seconds since the last keyboard or mouse input in this Windows session (None elsewhere)."""
    if sys.platform != "win32":
        return None
    try:
        info = _LastInput()
        info.cbSize = ctypes.sizeof(info)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return max(0.0, (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000.0)
    except (AttributeError, OSError):
        return None


def daypart(hour: int) -> str:
    if hour < 5 or hour >= 23:                     # 0-4 fell through to "afternoon" before (found 00:20)
        return "night"
    return "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"


@dataclass
class Moment:
    idle_s: float | None = None
    gaming: bool = False
    studio_open: bool = False
    seen_s: float | None = None       # seconds since a presence sensor last turned on
    talked_s: float | None = None     # seconds since the user last finished a request
    hour: int = 12
    camera: str = ""                  # what the webcam check says (camera.py), for the UI

    @property
    def using_pc(self) -> bool:
        return self.idle_s is not None and self.idle_s < ACTIVE_INPUT_S

    @property
    def context(self) -> str:
        """The kind of moment: what timing.py learns about."""
        if self.gaming:
            return "gaming"
        if self.talked_s is not None and self.talked_s < JUST_TALKED_S:
            return "just talked"
        if self.using_pc:
            return "using the PC"
        if self.seen_s is not None and self.seen_s < SEEN_S:
            return "seen"
        return "away"

    @property
    def key(self) -> str:
        return f"{self.context}|{daypart(self.hour)}"

    @property
    def reachable(self) -> bool:
        """The user is there (at the PC, seen, or just talked) and not gaming. An open Studio tab alone is
        not enough: measured 2026-11-22, a remark went to a browser tab left open on an empty desk.
        Whether it shows in the chat or as a notification depends on studio_open."""
        if self.gaming:
            return False
        present = self.using_pc or (self.seen_s is not None and self.seen_s < SEEN_S) or \
            (self.talked_s is not None and self.talked_s < JUST_TALKED_S)
        return present and (self.studio_open or self.using_pc)

    def to_wire(self) -> dict:
        return {"context": self.context, "daypart": daypart(self.hour), "using_pc": self.using_pc,
                "idle_s": None if self.idle_s is None else round(self.idle_s), "gaming": self.gaming,
                "studio_open": self.studio_open, "seen_s": None if self.seen_s is None else round(self.seen_s),
                "talked_s": None if self.talked_s is None else round(self.talked_s), "camera": self.camera}


def presence_entities(rows: list[dict]) -> list[dict]:
    """Home Assistant entities that say someone is there: person.*, and binary sensors (or camera
    detections) named for presence, occupancy, motion or people."""
    out = []
    for r in rows:
        entity = str(r.get("entity_id", ""))
        domain = entity.split(".", 1)[0]
        name = f"{entity} {r.get('name', '')}".lower()
        if domain == "person" or (domain in ("binary_sensor", "sensor", "event")
                                  and any(w in name for w in PRESENCE_WORDS)):
            out.append(r)
    return out


def someone_there(row: dict) -> bool:
    state = str(row.get("state", "")).lower()
    if str(row.get("entity_id", "")).startswith("person."):
        return state == "home"
    if state in ("on", "detected", "home", "occupied"):
        return True
    try:
        return float(state) > 0                  # a person count
    except ValueError:
        return False


def notify(title: str, text: str) -> bool:
    """A Windows notification (toast) on this PC. Returns False where it cannot be shown."""
    if sys.platform != "win32":
        return False
    safe = lambda s: str(s).replace("'", "''").replace("\n", " ")[:240]  # noqa: E731 - PowerShell single quotes
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, "
        "ContentType=WindowsRuntime] | Out-Null;"
        "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
        "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        f"$x = $t.GetElementsByTagName('text'); $x.Item(0).InnerText = '{safe(title)}';"
        f"$x.Item(1).InnerText = '{safe(text)}';"
        "$n = [Windows.UI.Notifications.ToastNotification]::new($t);"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
        "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show($n)")
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], timeout=15,
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("could not show a notification: %s", exc)
        return False


def now_hour(clock=time.time) -> int:
    return time.localtime(clock()).tm_hour
