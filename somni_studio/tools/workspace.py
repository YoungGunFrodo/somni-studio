"""Somni's core tools: files in its own workspace, running its own code, and keeping the tools it writes (2026-12-03;
the user: Somni should "rely on the same core tools [as Claude Code] and if it needs to do something that it doesn't
have a tool for then it writes the tool (or asks the teacher to write it) and runs it and if the tool completes the job
then it saves it for future use").

- file_read / file_write / file_list: inside <home>/workspace only (paths are resolved and checked; nothing outside).
- code_run: a piece of Python run once in its own process, only if it reads as read-only (teacher/plugins.py's rules
  and the runner's lock: it computes and reads, it cannot write, run programs or send anything).
- tool_make: a tool in the plugin form (teacher/plugins.py), kept when its tests pass: live at once if it only reads,
  else waiting for the user's OK. The teacher's tools go the same way (teacher/workshop.py).
"""
from __future__ import annotations

import json

from pathlib import Path

from .base import ToolContext, ToolFailed

MAX_FILE_CHARS = 200_000
MAX_LIST = 200


def _workspace(ctx: ToolContext) -> Path:
    if ctx.workspace is None:
        raise ToolFailed("I have no workspace here")
    root = Path(ctx.workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _inside(ctx: ToolContext, path: str) -> Path:
    root = _workspace(ctx)
    target = (root / str(path or "").strip().lstrip("/\\")).resolve()
    if target != root and root not in target.parents:
        raise ToolFailed("that is outside my workspace; I can only read and write my own files")
    return target


SHOWABLE = {".html", ".htm", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".txt", ".md", ".pdf"}
VIEWABLE = {".html", ".htm", ".svg"}
VIEW_SIZE = (1280, 800)
VIEW_WAIT_MS = 2500              # let animations and scripts run before the picture is taken
BROWSERS = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _show_user(args: dict, ctx: ToolContext) -> dict:
    """Open one of its own files on the user's screen, in the program Windows uses for it (a page in the browser).
    2026-12-06, the user: "let it open the file itself so it can show me"."""
    target = _inside(ctx, args.get("path", ""))
    if not target.is_file():
        raise ToolFailed(f"there is no file {args.get('path')!r} in my workspace")
    if target.suffix.lower() not in SHOWABLE:
        raise ToolFailed(f"I only open pages, pictures and text this way ({', '.join(sorted(SHOWABLE))})")
    if ctx.show is None:
        raise ToolFailed("I cannot open things on the user's screen from here")
    ctx.show(target)
    return {"opened": str(target.relative_to(_workspace(ctx))), "on": "the user's screen"}


def _look_at_my_page(args: dict, ctx: ToolContext) -> dict:
    """See one of its own pages the way the user would: rendered by a browser with no window (headless), the picture
    described by its vision model. Nothing appears on the user's screen. 2026-12-06, the user: "what if it wants to
    open something it makes to see how it looks"."""
    target = _inside(ctx, args.get("path", ""))
    if not target.is_file():
        raise ToolFailed(f"there is no file {args.get('path')!r} in my workspace")
    if target.suffix.lower() not in VIEWABLE | {".png", ".jpg", ".jpeg"}:
        raise ToolFailed("I can look at my pages (.html, .svg) and pictures (.png, .jpg)")
    if ctx.view_picture is None:
        raise ToolFailed("I have no eyes for pictures here (the scene model is not set up)")
    png = target.read_bytes() if target.suffix.lower() in (".png", ".jpg", ".jpeg") else render_page(target)
    question = str(args.get("question") or "").strip() or (
        "Describe this picture in detail: the layout, colours, text you can read, shapes and anything that looks "
        "broken, cut off, empty or out of place.")
    seen = ctx.view_picture(png, question)
    if not seen:
        raise ToolFailed("my vision model could not look just now")
    return {"path": str(target.relative_to(_workspace(ctx))), "what_it_looks_like": seen,
            "note": f"one picture after {VIEW_WAIT_MS / 1000:g} s at {VIEW_SIZE[0]}x{VIEW_SIZE[1]}: movement is not seen"}


def render_page(target: Path) -> bytes:
    """A screenshot of a local page from a headless browser (no window), as PNG bytes."""
    import subprocess
    import tempfile
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        raise ToolFailed("there is no Edge or Chrome on this PC to look at pages with")
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "page.png"
        cmd = [exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
               f"--user-data-dir={Path(tmp) / 'profile'}", f"--window-size={VIEW_SIZE[0]},{VIEW_SIZE[1]}",
               f"--virtual-time-budget={VIEW_WAIT_MS}", f"--screenshot={shot}", target.as_uri()]
        try:
            subprocess.run(cmd, capture_output=True, timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            raise ToolFailed("the page took too long to show (over 60 s)") from None
        if not shot.exists():
            raise ToolFailed("the browser made no picture of that page")
        return shot.read_bytes()


def _file_read(args: dict, ctx: ToolContext) -> dict:
    target = _inside(ctx, args.get("path", ""))
    if not target.is_file():
        raise ToolFailed(f"there is no file {args.get('path')!r} in my workspace")
    text = target.read_text(encoding="utf-8", errors="replace")
    return {"path": str(target.relative_to(_workspace(ctx))), "text": text[:MAX_FILE_CHARS],
            "cut": len(text) > MAX_FILE_CHARS}


def _file_write(args: dict, ctx: ToolContext) -> dict:
    text = str(args.get("text", ""))
    if len(text) > MAX_FILE_CHARS:
        raise ToolFailed(f"that is more than {MAX_FILE_CHARS} characters")
    target = _inside(ctx, args.get("path", ""))
    if target == _workspace(ctx):
        raise ToolFailed("give the file a name")
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    if args.get("append"):
        with target.open("a", encoding="utf-8") as f:
            f.write(text)
    else:
        target.write_text(text, encoding="utf-8")
    rel = str(target.relative_to(_workspace(ctx))).replace("\\", "/")
    out = {"path": rel, "written": len(text),
           "was": "appended to" if args.get("append") and existed else "replaced" if existed else "created"}
    key = _remember_file(ctx, rel, target)
    if key:
        out["remembered"] = key
    return out


FILE_MEMORIES = ".file-memories.json"   # in the workspace: path -> the key of the memory that points to it


def _remember_file(ctx: ToolContext, rel: str, target: Path) -> str | None:
    """Saving a file also leaves a memory of what was saved where, as a person remembers writing something down
    (2026-12-14, the user's design: Somni looked in its memories first, found nothing and gave up on notes it had
    written itself). The memory is a lead: it names the file and its first line, never the whole text, and the file
    is still read for the answer. One memory per file, replaced when the file changes. Nothing is saved where
    there is no mind (lessons, exams) or for hidden files."""
    if ctx.remember is None or rel.startswith("."):
        return None
    index_path = _workspace(ctx) / FILE_MEMORIES
    try:
        index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    except (OSError, ValueError):
        index = {}
    head = next((ln.strip(" #-*\t") for ln in target.read_text(encoding="utf-8", errors="replace").splitlines()
                 if ln.strip(" #-*\t")), "")[:80]
    fact = f"I keep a file {rel} in my workspace" + (f"; it starts: {head}" if head else "")
    try:
        key = ctx.remember(fact, about="my files", replaces=index.get(rel, ""))
    except Exception:          # noqa: BLE001 - the file is saved either way; the memory is a help, not the save
        return None
    if key:
        index[rel] = key
        try:
            index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
        except OSError:
            pass
    return key


def _file_list(args: dict, ctx: ToolContext) -> dict:
    folder = _inside(ctx, args.get("folder", ""))
    if not folder.is_dir():
        raise ToolFailed(f"there is no folder {args.get('folder')!r} in my workspace")
    root = _workspace(ctx)
    rows = [{"path": str(p.relative_to(root)), "kind": "folder" if p.is_dir() else "file",
             **({"size": p.stat().st_size} if p.is_file() else {})}
            for p in sorted(folder.iterdir()) if not p.name.startswith(".")][:MAX_LIST]   # Somni's own bookkeeping
    return {"folder": str(folder.relative_to(root)) or ".", "items": rows}


def _code_run(args: dict, ctx: ToolContext) -> dict:
    from ..teacher import plugins
    code = str(args.get("code", ""))
    if not code.strip():
        raise ToolFailed("give the code to run")
    if ctx.full_access is not None and ctx.full_access():
        out = plugins.run_full(code, _workspace(ctx))      # the user's danger switch: any Python, four blocks kept
    elif args.get("in_my_folder"):
        out = plugins.run_in_folder(code, _workspace(ctx))
    else:
        out = plugins.run_snippet(code, _workspace(ctx) / ".runs")
    if not out.get("ok"):
        raise ToolFailed(str(out.get("error", "it failed"))[:500])
    return out["result"]


def _tool_make(args: dict, ctx: ToolContext) -> dict:
    """Somni's own tool, kept when it works (teacher/plugins.keep)."""
    import time

    from ..teacher import plugins
    from .catalog import BY_NAME
    if ctx.tools_dir is None:
        raise ToolFailed("I cannot keep tools here")
    code = str(args.get("code", ""))
    problems, manifest, found = plugins.keep(code, Path(ctx.tools_dir), set(BY_NAME),
                                             {"made_by": "somni", "need": str(args.get("need", ""))[:300]}, time.time)
    if problems:
        said = "not kept: " + "; ".join(problems)[:800]
        if any(p.startswith("it does not parse") or p.endswith("is missing") for p in problems):
            import re
            if re.search(r"^(NAME|TITLE|DESCRIPTION|PARAMETERS|ACTS|TAGS|TESTS)\s*:", code, re.M):
                said += '. Write the parts as Python assignments (NAME = "word_count"), not NAME: ...'
            said += ". The file must look like this:\n" + plugins.TOOL_FORM
        raise ToolFailed(said)
    if found.read_only:
        return {"kept": manifest["name"], "live": True, "tests": manifest["tests"]["total"],
                "note": "it only reads, so it can be used now (find_tools finds it from now on)"}
    return {"kept": manifest["name"], "live": False, "tests": manifest["tests"]["total"],
            "note": f"it {'; '.join(found.acting)}, so it waits for the user's OK before it can be used"}


def _practice_later(args: dict, ctx: ToolContext) -> dict:
    """Something it wants to try, practised tonight in a copy of the house (somni/wishes.py), never the real one."""
    from ..somni import wishes
    if ctx.workspace is None:
        raise ToolFailed("there is no practice list here")
    try:
        w = wishes.add(Path(ctx.workspace).parent, args.get("request", ""), args.get("why", ""))
    except ValueError as exc:
        raise ToolFailed(str(exc)) from None
    return {"kept": w["request"], "when": "tonight, before the sleep, in a copy of the house (nothing real changes)",
            "waiting": len(wishes.pending(Path(ctx.workspace).parent))}
