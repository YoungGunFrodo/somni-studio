"""The global workspace for the UI (docs/sentient-design.md): every center's state, the stage, recent broadcasts."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from ..state import Studio, get_studio

router = APIRouter(prefix="/api", tags=["workspace"])


@router.get("/workspace")
async def workspace_state(limit: int = 50, studio: Studio = Depends(get_studio)):
    ws = getattr(studio, "workspace", None)
    enabled = studio.settings.workspace.enabled
    if ws is None:
        return {"enabled": enabled, "running": False}
    snap = await asyncio.to_thread(ws.snapshot, max(1, min(limit, 200)))
    running = ws._thread is not None and ws._thread.is_alive()
    thinking = getattr(ws, "thinking", None)
    stream = thinking.snapshot() if thinking is not None else []
    calibration = ws.calibration.snapshot() if getattr(ws, "calibration", None) is not None else None
    extra = {}
    if getattr(ws, "concepts", None) is not None:
        extra["concepts"] = ws.concepts.snapshot()
        current = ws.concepts.current(ws.affect.levels)
        extra["concepts"]["current"] = current
    if getattr(ws, "tone", None) is not None:
        extra["tone"] = ws.tone.snapshot()
    return {"enabled": enabled, "running": running, "stream": stream, "calibration": calibration, **extra, **snap}
