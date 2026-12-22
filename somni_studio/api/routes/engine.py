"""Loading the model and asking questions."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ...engine.worker import MAX_QUESTION_CHARS, EngineBusy
from ..state import Studio, get_studio, require_gpu

router = APIRouter(prefix="/api", tags=["engine"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def _not_while_sleeping(studio: Studio) -> None:
    if studio.sleep.running:
        raise HTTPException(409, "the assistant is asleep; wake it first")


@router.get("/engine")
async def engine_status(studio: Studio = Depends(get_studio)):
    return studio.engine.status()


@router.post("/engine/load", status_code=202)
async def engine_load(studio: Studio = Depends(get_studio)):
    _not_while_sleeping(studio)
    require_gpu(studio)
    studio.engine.load()
    return studio.engine.status()


@router.post("/shutdown", status_code=202)
async def shutdown(request: Request):
    """Stop Studio cleanly (its life record marks a clean shutdown). Only from this PC. Restarts by hand or by a
    script used to kill the process, and each one was journalled as Somni ending suddenly ("I crashed and was off
    for 6 minutes", 2026-12-06): Somni then concluded the user's edits were crashing it."""
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(403, "only from this PC")
    import signal

    async def stop_soon() -> None:
        await asyncio.sleep(0.5)                      # let this answer go out first
        signal.raise_signal(signal.SIGINT)            # uvicorn's own clean shutdown: the lifespan's finally runs
    asyncio.get_running_loop().create_task(stop_soon())
    return {"stopping": True}


@router.post("/engine/unload", status_code=202)
async def engine_unload(studio: Studio = Depends(get_studio)):
    studio.engine.unload(hold=True)
    return studio.engine.status()


@router.get("/conversation")
async def conversation(limit: int = 40, studio: Studio = Depends(get_studio)):
    """Recent exchanges, so the chat survives a page reload (they live in the episode log), with what Somni
    brought up on its own in between (the mind's queue): a reload used to lose its questions."""
    limit = max(1, min(200, limit))
    messages = await asyncio.to_thread(studio.reader.conversations, limit)
    try:
        from ...engine.lessons import tools_used
        used = await asyncio.to_thread(tools_used, studio.reader.db_path.parent)
        for m in reversed(messages):                       # each answer gets the latest turn with its words
            for i in range(len(used) - 1, -1, -1):
                if used[i][0].strip() == str(m.get("question", "")).strip():
                    if used[i][1]:
                        m["tools"] = used[i][1]
                    del used[i]
                    break
    except Exception:
        pass                                               # history without tools is still history
    mind = getattr(studio, "mind", None)
    if mind is not None:
        remarks = [{"remark": True, "id": q.id, "remark_kind": q.kind, "text": q.text, "status": q.status,
                    "memory": bool(q.memory_id), "done": q.kind == "tell" and bool(q.request), "at": q.said_at}
                   for q in await asyncio.to_thread(mind.queue.all) if q.said_at]
        messages = sorted(messages + remarks, key=lambda m: m.get("at") or 0)[-limit:]
    return {"messages": messages}


@router.post("/chat", status_code=202)
async def chat(body: ChatRequest, studio: Studio = Depends(get_studio)):
    _not_while_sleeping(studio)
    if studio.settings.provider.kind == "somni":        # a server provider does not need this GPU
        require_gpu(studio)
    try:
        return {"request_id": studio.engine.ask(body.question)}
    except EngineBusy as exc:
        raise HTTPException(429, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
