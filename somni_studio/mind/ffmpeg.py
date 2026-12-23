"""Where ffmpeg is: the one setup.ps1 put in tools/ffmpeg/bin, else one on PATH. The camera, hearing and the device
scout all read the senses through it; without it Somni has no senses (and says so in the Mind tab)."""
from __future__ import annotations

import shutil
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[2] / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"


def exe() -> str | None:
    return str(LOCAL) if LOCAL.exists() else shutil.which("ffmpeg")
