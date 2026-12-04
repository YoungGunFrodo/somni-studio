"""The teacher's work: what Somni asked for, and the tools it wrote, to approve or reject (teacher/workshop.py)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ...teacher import plugins
from ..state import Studio, get_studio, require_writable

router = APIRouter(prefix="/api", tags=["teacher"])


@router.get("/teacher")
async def teacher_work(studio: Studio = Depends(get_studio)):
    shop = studio.teacher
    tools = []
    for folder in sorted(shop.tools_dir.glob("*/")) if shop.tools_dir.exists() else []:
        m = plugins.manifest_of(folder)
        if m:
            tools.append({k: m.get(k) for k in ("name", "title", "description", "acts", "acting", "status", "tests", "lessons",
                                                "need")} | {"code": str(folder / "tool.py")})
    return {"requests": await asyncio.to_thread(shop.requests), "tools": tools}


@router.post("/teacher/tools/{name}/{verdict}")
async def judge_tool(name: str, verdict: str, studio: Studio = Depends(get_studio)):
    require_writable(studio, "approving tools")
    if verdict not in ("approve", "reject"):
        raise HTTPException(404, "approve or reject")
    try:
        m = await asyncio.to_thread(studio.teacher.approve if verdict == "approve" else studio.teacher.reject, name)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"name": m["name"], "status": m["status"]}
