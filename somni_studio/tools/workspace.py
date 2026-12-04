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
    return {"path": str(target.relative_to(_workspace(ctx))), "written": len(text),
            "was": "appended to" if args.get("append") and existed else "replaced" if existed else "created"}


def _file_list(args: dict, ctx: ToolContext) -> dict:
    folder = _inside(ctx, args.get("folder", ""))
    if not folder.is_dir():
        raise ToolFailed(f"there is no folder {args.get('folder')!r} in my workspace")
    root = _workspace(ctx)
    rows = [{"path": str(p.relative_to(root)), "kind": "folder" if p.is_dir() else "file",
             **({"size": p.stat().st_size} if p.is_file() else {})}
            for p in sorted(folder.iterdir())][:MAX_LIST]
    return {"folder": str(folder.relative_to(root)) or ".", "items": rows}


def _code_run(args: dict, ctx: ToolContext) -> dict:
    from ..teacher import plugins
    code = str(args.get("code", ""))
    if not code.strip():
        raise ToolFailed("give the code to run")
    if args.get("in_my_folder"):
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
        raise ToolFailed("not kept: " + "; ".join(problems)[:800])
    if found.read_only:
        return {"kept": manifest["name"], "live": True, "tests": manifest["tests"]["total"],
                "note": "it only reads, so it can be used now (find_tools finds it from now on)"}
    return {"kept": manifest["name"], "live": False, "tests": manifest["tests"]["total"],
            "note": f"it {'; '.join(found.acting)}, so it waits for the user's OK before it can be used"}
