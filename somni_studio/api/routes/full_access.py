"""The user's danger switch (somni_studio/full_access.py): see it, turn it on for a while, turn it off.

Turning it on is the user's act in Studio's own page: a request from any other site is refused (its Origin is not
this host, or it is not JSON, which a page elsewhere cannot send here without the browser asking first)."""
from __future__ import annotations

from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ..state import Studio, get_studio, require_writable

router = APIRouter(prefix="/api", tags=["full-access"])


class TurnOn(BaseModel):
    minutes: int = 60


def _from_studio(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin or urlparse(origin).netloc != (request.headers.get("host") or ""):
        raise HTTPException(403, "only Studio's own page can change full access")
    if not (request.headers.get("content-type") or "").startswith("application/json"):
        raise HTTPException(415, "send JSON")


@router.get("/full-access")
async def full_access_status(studio: Studio = Depends(get_studio)):
    return studio.full_access.status()


@router.post("/full-access")
async def full_access_on(body: TurnOn, request: Request, studio: Studio = Depends(get_studio)):
    _from_studio(request)
    require_writable(studio, "full access")
    try:
        return studio.full_access.turn_on(body.minutes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.delete("/full-access")
async def full_access_off(studio: Studio = Depends(get_studio)):
    return studio.full_access.turn_off()               # turning it off is always allowed, from anywhere


# ---------------------------------------------------------------- its programs (tools/programs.py)
@router.get("/programs")
async def programs_state(studio: Studio = Depends(get_studio)):
    return studio.programs.state()


@router.post("/programs/{key}/{verdict}")
async def programs_judge(key: str, verdict: str, request: Request, studio: Studio = Depends(get_studio)):
    """The user's OK (or no) for the first run of one version of a program Somni wrote."""
    if verdict not in ("approve", "reject"):
        raise HTTPException(404, "approve or reject")
    origin = request.headers.get("origin")
    if not origin or urlparse(origin).netloc != (request.headers.get("host") or ""):
        raise HTTPException(403, "only Studio's own page can approve programs")
    require_writable(studio, "approving programs")
    try:
        return studio.programs.judge(key, verdict == "approve")
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from None


@router.post("/programs/stop")
async def programs_stop(studio: Studio = Depends(get_studio)):
    return studio.programs.stop()
