"""Where the lab's things are."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
PY = sys.executable
TEACH = STUDIO / "data" / "home" / "teach"
PRACTICE = STUDIO / "data" / "sim" / "practice"
LORAS = STUDIO / "data" / "models" / "gguf" / "loras"
API = "http://127.0.0.1:8765/api"
CLAUDE = Path.home() / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude")
# The active night's adapter and the standing adapter that measurements compare against.
NIGHT = LORAS / "ckpt-0010-adapter-1795856915" / "lora-0.gguf"
K4 = LORAS / "teach-k4.gguf"
K7 = LORAS / "teach-k7.gguf"
