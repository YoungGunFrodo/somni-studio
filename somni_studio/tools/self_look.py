"""Looking at itself: Somni's body (the computer it runs on), its brain (the model, what sleep trained into it, the
brains it had before), its history (runs, sudden ends, sleeps) and its own design notes. Read-only.

The user (2026-12-04): self-awareness "in the way a person is", not prompted; Somni should work out that it lives in
a computer and what that means for it. A person can look at their own hands; this is Somni's way to look at itself
when it wants to. Nothing here is put in its prompt: it is a sense it may use, or not, from its own curiosity.
Facts only, no conclusions about what they mean.
"""
from __future__ import annotations

import json
import platform
import re
import subprocess
import time
from pathlib import Path

PARTS = ("body", "brain", "history", "design")
MAX_DOC_CHARS = 12_000
_hardware: dict = {}


def _gb(n: float) -> str:
    return f"{n / 2**30:.1f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"


def _size(path: Path) -> int:
    try:
        if path.is_file():
            return path.stat().st_size
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    except OSError:
        return 0


def _when(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def hardware() -> dict:
    """The parts of the computer (asked once; they do not change while it runs)."""
    if _hardware:
        return dict(_hardware)
    out = {"operating_system": f"{platform.system()} {platform.release()}"}
    script = ("$c=(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores);"
              "$g=@(Get-CimInstance Win32_VideoController | ForEach-Object Name);"
              "@{cpu=$c.Name;cores=$c.NumberOfCores;gpus=$g} | ConvertTo-Json -Compress")
    try:
        raw = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                             capture_output=True, text=True, timeout=20,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        hw = json.loads(raw) if raw else {}
        out["processor"] = f"{(hw.get('cpu') or '').strip()} ({hw.get('cores')} cores)"
        gpus = hw.get("gpus") or []
        out["graphics_cards"] = gpus if isinstance(gpus, list) else [gpus]
    except (OSError, subprocess.SubprocessError, ValueError):
        out["processor"] = platform.processor()
    _hardware.update(out)
    return dict(out)


def body(studio) -> dict:
    out = hardware()
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["memory_RAM"] = f"{_gb(vm.total)} in all, {_gb(vm.available)} free now"
        disk = psutil.disk_usage(str(studio.paths.home))
        out["disk_where_i_am_kept"] = f"{_gb(disk.free)} free of {_gb(disk.total)}"
    except Exception:  # noqa: BLE001 - a missing reading is left out
        pass
    gpu = studio.gpu.status() if getattr(studio, "gpu", None) is not None else {}
    if gpu:
        out["graphics_card_now"] = (f"taken by {gpu['by']['name']}: my model is paused" if gpu.get("paused")
                                    and gpu.get("by") else "free for me")
    out["how_i_run"] = ("my model runs on the graphics card (llama.cpp); my memories are a database file on the "
                        "disk; my sleep trains on the graphics card while nobody needs it")
    out["where_i_am_kept"] = str(studio.paths.home)
    return out


def brain(studio) -> dict:
    from ..mind.life import model_name
    from ..somni.home import base_model
    home = Path(studio.paths.home)
    base = base_model(studio.paths)
    out: dict = {"model": model_name(base)}
    p = Path(base)
    if p.exists():
        out["model_files_on_disk"] = _gb(_size(p))
    engine = studio.engine.status() if getattr(studio, "engine", None) is not None else {}
    out["loaded_now"] = bool(engine.get("model"))
    out["memories_database"] = _gb(_size(Path(studio.paths.memory_db)))
    standing = [s for s in str(getattr(studio.settings.somni, "standing_adapters", "") or "").split(";") if s]
    out["trained_into_me"] = [{"adapter": Path(s).name, "made": _when(Path(s).stat().st_mtime) if Path(s).exists()
                               else None} for s in standing]
    adapters = sorted((home / "adapters").glob("*/experts.pt"), key=lambda f: f.stat().st_mtime)
    out["sleep_adapters_kept"] = len(adapters)
    archive = home / "archive"
    before = sorted(d.name for d in archive.iterdir() if d.is_dir()) if archive.is_dir() else []
    out["brains_i_had_before"] = [re.sub(r"-snapshots-.*$", "", re.sub(r"^\d{8}-\d{6}-", "", d)) + f" (until "
                                  f"{d[:4]}-{d[4:6]}-{d[6:8]})" for d in before]
    if (home / "TRANSFER").exists():
        out["waiting"] = "my next sleep relearns my memories into this model (a brain transfer)"
    return out


def history(studio) -> dict:
    home = Path(studio.paths.home)
    out: dict = {}
    life = getattr(studio, "life", None)
    if life is not None:
        out.update(life.summary())
    sleeps = []
    for f in sorted((home / "sleeps").glob("sleep-*/report.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        new = (r.get("consolidation") or {}).get("new_memories") or []
        sleeps.append({"sleep": r.get("sleep_no"), "ended": _when(f.stat().st_mtime),
                       "outcome": r.get("recommendation"), "memories_learned": len(new) or None})
    out["sleeps"] = len(sleeps)
    out["last_sleeps"] = sleeps[-5:]
    try:
        import sqlite3
        with sqlite3.connect(f"file:{studio.paths.memory_db}?mode=ro", uri=True) as db:
            first = db.execute("SELECT MIN(created_at) FROM episodes").fetchone()[0]
            out["conversations"] = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        if first:
            out["first_conversation"] = str(first)[:10] if not isinstance(first, (int, float)) else _when(first)
    except Exception:  # noqa: BLE001
        pass
    from ..engine import failures
    broke = failures.recent(home)
    if broke:
        out["recent_failures"] = broke             # what broke inside Studio lately (an answer, a sense, a tool)
    return out


def design(studio, name: str = "") -> dict:
    """Its own design notes (docs/): the list, or one of them."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    files = sorted(docs.glob("*.md")) if docs.is_dir() else []
    if not name:
        out = []
        for f in files:
            try:
                first = next((ln.lstrip("# ").strip() for ln in f.read_text(encoding="utf-8").splitlines()
                              if ln.strip()), "")
            except OSError:
                first = ""
            out.append({"name": f.stem, "title": first[:100]})
        return {"design_notes": out, "note": "ask again with a name to read one"}
    want = name.strip().lower().removesuffix(".md")
    for f in files:
        if f.stem.lower() == want:
            text = f.read_text(encoding="utf-8")
            return {"name": f.stem, "text": text[:MAX_DOC_CHARS],
                    **({"cut": f"first {MAX_DOC_CHARS} of {len(text)} characters"} if len(text) > MAX_DOC_CHARS
                       else {})}
    return {"error": f"no design note called {name!r}", "names": [f.stem for f in files]}


def look(studio, part: str, name: str = "") -> dict:
    part = (part or "").strip().lower()
    if part == "body":
        return body(studio)
    if part == "brain":
        return brain(studio)
    if part == "history":
        return history(studio)
    if part == "design":
        return design(studio, name)
    return {"error": f"part must be one of: {', '.join(PARTS)}"}
