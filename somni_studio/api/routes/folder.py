"""Somni's own folder (2026-12-04): what it made in its free time, for the user to browse.

Read-only. Files are served with a sandbox Content-Security-Policy, so a page or picture Somni wrote opens as an
inert document of its own origin: no scripts, no access to Studio or its routes."""
from __future__ import annotations

import asyncio
import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from ..state import Studio, get_studio

router = APIRouter(prefix="/api", tags=["folder"])
MAX_FILES = 500
SAFE_TYPES = {".txt", ".md", ".json", ".csv", ".py", ".log", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp",
              ".html", ".htm", ".wav", ".mp3", ".ogg"}


def _root(studio: Studio) -> Path:
    return studio.paths.home / "workspace"


def _listing(root: Path) -> list[dict]:
    if not root.is_dir():
        return []
    out = []
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            out.append({"path": p.relative_to(root).as_posix(), "bytes": st.st_size, "modified": st.st_mtime})
    out.sort(key=lambda f: f["modified"], reverse=True)
    return out[:MAX_FILES]


@router.get("/folder")
async def folder(studio: Studio = Depends(get_studio)):
    files = await asyncio.to_thread(_listing, _root(studio))
    return {"files": files, "total_bytes": sum(f["bytes"] for f in files)}


@router.get("/folder/file")
async def folder_file(path: str, studio: Studio = Depends(get_studio)):
    root = _root(studio).resolve()
    target = (root / path).resolve()
    if root not in target.parents or not target.is_file() or (root / path).is_symlink():
        raise HTTPException(404, "not in Somni's folder")
    suffix = target.suffix.lower()
    media = (mimetypes.guess_type(target.name)[0] if suffix in SAFE_TYPES else None) or "text/plain"
    if suffix in (".py", ".log", ".md", ".csv", ".json"):
        media = "text/plain; charset=utf-8"
    return FileResponse(target, media_type=media, headers={
        "Content-Security-Policy": "sandbox; default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; media-src 'self'",
        "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})
