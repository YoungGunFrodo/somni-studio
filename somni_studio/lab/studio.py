"""The running Studio, through its API."""
from __future__ import annotations

import contextlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

from .jobs import log
from .paths import API, LORAS, STUDIO

def api(path: str, method: str = "GET") -> dict:
    req = urllib.request.Request(API + path, data=b"" if method == "POST" else None,  # noqa: S310 - local
                                 method=method)
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - Studio on this machine
        return json.loads(r.read() or b"{}")

def adapters_now() -> tuple[Path | None, Path | None]:
    """(standing, night) as the running Studio has them: the night's at 0 (routed), a standing one at > 0."""
    with urllib.request.urlopen("http://127.0.0.1:8091/lora-adapters", timeout=10) as r:  # noqa: S310
        rows = json.loads(r.read())
    night = next((Path(x["path"]) for x in rows if x["scale"] == 0), None)
    standing = next((Path(x["path"]) for x in rows if x["scale"] > 0), None)
    return standing, night

def set_standing(gguf: Path) -> None:
    f = STUDIO / "studio.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d.setdefault("somni", {})["standing_adapters"] = str(gguf.relative_to(STUDIO)).replace("\\", "/")
    f.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

def reload_engine() -> None:
    for _ in range(8):
        with contextlib.suppress(OSError):
            api("/engine/load", "POST")
        time.sleep(15)
        if api("/engine").get("state") == "ready":
            return
    log("the engine did not come back ready; Studio's own guard will retry")
