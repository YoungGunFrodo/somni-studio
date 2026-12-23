"""Running what Somni makes, and looking at it (2026-12-23, the user: "i want somni to be able to start up and run
things it makes so that way it can look at the screen to see what it looks like or to show me").

  run_my_program   a Python program in its folder, in a window on the user's screen. The first run of each version
                   of a program waits for the user's OK (Tools tab), since a program can do anything on the PC; with
                   full access (full_access.py) it starts at once. Either way it runs under the guard that keeps the
                   user's four blocks (teacher/runner.lock_full).
  stop_my_program  closes what it started.
  play_my_page     one of its pages in a browser with no window, played: clicks and key presses, a picture at each
                   look, described by its eyes (the scene model). Pages run in the browser's own sandbox, so no OK.
  look_at_screen   a picture of the whole screen, or only the window of the program it started, described by its
                   eyes (the user: "it can look at the screen or just the window, depends what it wants to look at").
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

from .base import ToolContext, ToolFailed

log = logging.getLogger(__name__)

FILE = "programs.json"
LAUNCHER = Path(__file__).resolve().parents[1] / "teacher" / "launch.py"
MAX_LOOKS = 3                          # pictures described per play (the eyes take ~10-30 s each on the CPU)
MAX_STEPS = 40
PLAY_SIZE = (1024, 768)
SCREEN_WIDTH = 1600                    # a screen picture is shrunk to this before the eyes see it


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class Programs:
    """<home>/programs.json: {"approved": {digest: {...}}, "waiting": {digest: {...}}} and the programs running."""

    def __init__(self, home: Path, full_access=None, clock=time.time) -> None:
        self.path = Path(home) / FILE
        self.full_access = full_access or (lambda: False)
        self.clock = clock
        self._lock = threading.Lock()
        self.running: dict[str, subprocess.Popen] = {}     # relative path -> process
        self.last: str | None = None                       # the program it started last (look_at_screen's window)

    def _load(self) -> dict:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return {"approved": dict(d.get("approved") or {}), "waiting": dict(d.get("waiting") or {})}
        except (OSError, ValueError, AttributeError):
            return {"approved": {}, "waiting": {}}

    def _save(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(d, indent=1), encoding="utf-8")

    def state(self) -> dict:
        d = self._load()
        return {"waiting": [{"id": k, **v} for k, v in d["waiting"].items()],
                "approved": [{"id": k, **v} for k, v in d["approved"].items()],
                "running": sorted(n for n, p in self.running.items() if p.poll() is None)}

    def judge(self, key: str, approve: bool) -> dict:
        with self._lock:
            d = self._load()
            item = d["waiting"].pop(key, None)
            if item is None:
                raise ValueError("no program waits with that id")
            if approve:
                d["approved"][key] = {**item, "approved": self.clock()}
            self._save(d)
        return {"id": key, "approved": approve, "path": item["path"]}

    def start(self, root: Path, rel: str) -> dict:
        target = (root / rel).resolve()
        key = digest(target)
        with self._lock:
            d = self._load()
            if key not in d["approved"] and not self.full_access():
                d["waiting"][key] = {"path": rel, "asked": self.clock(), "size": target.stat().st_size}
                self._save(d)
                return {"started": False, "waiting_for_ok": True,
                        "note": "a program can do anything on this PC, so its first run (and each changed version) "
                                "waits for the user's OK in the Tools tab; tell the user it is waiting"}
        old = self.running.get(rel)
        if old is not None and old.poll() is None:
            old.terminate()
        proc = subprocess.Popen([sys.executable, str(LAUNCHER), str(root), str(target)], cwd=str(target.parent))
        self.running[rel], self.last = proc, rel
        time.sleep(2.0)
        if proc.poll() is not None:
            return {"started": False, "exited": proc.returncode,
                    "note": "it stopped at once: run it with code_run first to see the error, or check its output"}
        return {"started": True, "program": rel, "on": "the user's screen, in its own window"}

    def stop(self, rel: str = "") -> dict:
        names = [rel] if rel else list(self.running)
        stopped = []
        for n in names:
            p = self.running.pop(n, None)
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                stopped.append(n)
        return {"stopped": stopped or "nothing was running"}

    def window_of_last(self) -> int | None:
        p = self.running.get(self.last or "")
        return _window_of(p.pid) if p is not None and p.poll() is None else None


# ---------------------------------------------------------------- the tools
def _run_my_program(args: dict, ctx: ToolContext) -> dict:
    from .workspace import _inside, _workspace
    if ctx.programs is None:
        raise ToolFailed("I cannot start programs here")
    target = _inside(ctx, args.get("path", ""))
    if not target.is_file() or target.suffix.lower() != ".py":
        raise ToolFailed("give one of my Python programs (.py) in my folder; for a page use play_my_page or show_user")
    root = _workspace(ctx)
    return ctx.programs.start(root, target.relative_to(root).as_posix())


def _stop_my_program(args: dict, ctx: ToolContext) -> dict:
    if ctx.programs is None:
        raise ToolFailed("I cannot start or stop programs here")
    return ctx.programs.stop(str(args.get("path") or "").strip().lstrip("/\\"))


def _look_at_screen(args: dict, ctx: ToolContext) -> dict:
    if ctx.view_picture is None:
        raise ToolFailed("I have no eyes for pictures here (the scene model is not set up)")
    what = str(args.get("what") or "screen").lower()
    if what == "window":
        hwnd = ctx.programs.window_of_last() if ctx.programs is not None else None
        if not hwnd:
            raise ToolFailed("no window of mine is open (start one with run_my_program), or look at the screen")
        png = _grab_window(hwnd)
    else:
        png = _grab_screen()
    question = str(args.get("question") or "").strip() or (
        "Describe what is on this screen in detail: the windows, text you can read, layout, and anything that "
        "looks broken, empty or out of place.")
    seen = ctx.view_picture(png, question)
    if not seen:
        raise ToolFailed("my eyes could not look just now (they are off while a sleep or training has the PC)")
    return {"looked_at": "my program's window" if what == "window" else "the whole screen", "what_i_see": seen}


def _play_my_page(args: dict, ctx: ToolContext) -> dict:
    from .workspace import BROWSERS, _inside
    if ctx.view_picture is None:
        raise ToolFailed("I have no eyes for pictures here (the scene model is not set up)")
    target = _inside(ctx, args.get("path", ""))
    if not target.is_file() or target.suffix.lower() not in (".html", ".htm"):
        raise ToolFailed("give one of my pages (.html) in my folder")
    steps = list(args.get("steps") or [])[:MAX_STEPS]
    if not any(isinstance(s, dict) and s.get("look") for s in steps):
        steps.append({"look": True})
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        raise ToolFailed("there is no Edge or Chrome on this PC to play pages in")
    question = str(args.get("question") or "").strip() or (
        "Describe this game or page now: what is on it, any score or text, and anything that looks broken.")
    pictures, errors = play(exe, target, steps)
    seen = []
    for label, png in pictures[:MAX_LOOKS]:
        words = ctx.view_picture(png, question)
        seen.append({"after": label, "what_i_see": words or "(my eyes could not look just now)"})
    out = {"page": target.name, "looks": seen}
    if errors:
        out["page_errors"] = errors[:5]                    # what the page's own console said went wrong
    return out


# ---------------------------------------------------------------- the browser, driven (Chrome DevTools Protocol)
KEYS = {"ArrowUp": 38, "ArrowDown": 40, "ArrowLeft": 37, "ArrowRight": 39, "Enter": 13, " ": 32, "Space": 32,
        "Escape": 27, "Tab": 9, "Backspace": 8}


def play(exe: str, page: Path, steps: list[dict]) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Open `page` headless, do `steps` ({"click": [x, y]}, {"key": "ArrowLeft"}, {"type": "text"},
    {"wait": ms}, {"look": true}); the pictures taken at each look, and the page's console errors."""
    import socket
    import tempfile
    import urllib.request

    from websockets.sync.client import connect
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                                 f"--remote-debugging-port={port}", f"--user-data-dir={Path(tmp) / 'profile'}",
                                 f"--window-size={PLAY_SIZE[0]},{PLAY_SIZE[1]}", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            ws_url = None
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:  # noqa: S310
                        pages = [t for t in json.loads(r.read()) if t.get("type") == "page"]
                    if pages:
                        ws_url = pages[0]["webSocketDebuggerUrl"]
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            if ws_url is None:
                raise ToolFailed("the browser did not start")
            with connect(ws_url, max_size=50_000_000, open_timeout=10) as ws:
                return _drive(ws, page, steps)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def _drive(ws, page: Path, steps: list[dict]) -> tuple[list[tuple[str, bytes]], list[str]]:
    seq = {"n": 0}
    errors: list[str] = []

    def send(method: str, **params):
        seq["n"] += 1
        me = seq["n"]
        ws.send(json.dumps({"id": me, "method": method, "params": params}))
        while True:
            msg = json.loads(ws.recv(timeout=30))
            if msg.get("method") == "Runtime.exceptionThrown":
                errors.append(str(msg["params"]["exceptionDetails"].get("exception", {}).get("description")
                                  or msg["params"]["exceptionDetails"].get("text"))[:200])
            if msg.get("id") == me:
                return msg.get("result", {})

    send("Runtime.enable")
    send("Page.enable")
    send("Emulation.setDeviceMetricsOverride", width=PLAY_SIZE[0], height=PLAY_SIZE[1], deviceScaleFactor=1,
         mobile=False)
    send("Page.navigate", url=page.as_uri())
    time.sleep(1.5)
    pictures, done = [], []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "click" in step:
            x, y = (list(step["click"]) + [0, 0])[:2]
            for kind in ("mousePressed", "mouseReleased"):
                send("Input.dispatchMouseEvent", type=kind, x=float(x), y=float(y), button="left", clickCount=1)
            done.append(f"click {x},{y}")
        elif "key" in step:
            key = str(step["key"])
            code = KEYS.get(key, ord(key.upper()[0]) if key else 0)
            for kind in ("keyDown", "keyUp"):
                send("Input.dispatchKeyEvent", type=kind, key=key, code=key if len(key) > 1 else f"Key{key.upper()}",
                     windowsVirtualKeyCode=code, nativeVirtualKeyCode=code)
            done.append(f"key {key}")
        elif "type" in step:
            send("Input.insertText", text=str(step["type"])[:200])
            done.append("typed")
        elif "wait" in step:
            time.sleep(min(max(float(step["wait"]), 0), 5000) / 1000)
            done.append(f"waited {step['wait']} ms")
        if step.get("look"):
            shot = send("Page.captureScreenshot", format="png")
            pictures.append(("start" if not done else ", ".join(done[-3:]), base64.b64decode(shot["data"])))
        time.sleep(0.15)
    return pictures, errors


# ---------------------------------------------------------------- the screen (Windows)
def _png(img) -> bytes:
    import io
    if img.width > SCREEN_WIDTH:
        img = img.resize((SCREEN_WIDTH, round(img.height * SCREEN_WIDTH / img.width)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _grab_screen() -> bytes:
    from PIL import ImageGrab
    return _png(ImageGrab.grab(all_screens=True))


def _window_of(pid: int) -> int | None:
    """The visible top-level window of a process (or of its children: Python GUI programs open their own)."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found: list[int] = []
    want = {pid} | _children(pid)

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _l):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value in want and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd) >= 0:
            r = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(r))
            if r.right - r.left > 50 and r.bottom - r.top > 50:
                found.append(hwnd)
        return True
    user32.EnumWindows(each, 0)
    return found[0] if found else None


def _children(pid: int) -> set[int]:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={int(pid)}').ProcessId"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {int(x) for x in out.stdout.split() if x.strip().isdigit()}
    except (OSError, subprocess.TimeoutExpired):
        return set()


def _grab_window(hwnd: int) -> bytes:
    """The window's own picture (PrintWindow), even when other windows cover it."""
    import ctypes
    from ctypes import wintypes

    from PIL import Image
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    w, h = r.right - r.left, r.bottom - r.top
    if w <= 0 or h <= 0:
        raise ToolFailed("that window has no size (minimised?)")
    hdc = user32.GetWindowDC(hwnd)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mem, bmp)
    try:
        user32.PrintWindow(hwnd, mem, 2)                    # PW_RENDERFULLCONTENT
        info = (ctypes.c_uint32 * 10)(40, w, (-h) & 0xFFFFFFFF, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(info), 0)
        img = Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1)
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(hwnd, hdc)
    return _png(img)
