"""The mind (docs/mind-design.md): what Somni thinks, wants and does on its own, and the user's say over it.

Switching it on or off is an ordinary setting (mind.enabled, PUT /api/settings). Everything here
that changes the mind's freedom (autonomy levels, audits) or its scoring (ratings, replies) is a
user action: the mind itself has no route to these."""
from __future__ import annotations

import asyncio
import random

from fastapi import APIRouter, Body, Depends, HTTPException

from ...mind.books import Goal
from ...mind.governance import CLASSES, LEVELS
from ...mind.journal import RATINGS
from ..state import Studio, get_studio

router = APIRouter(prefix="/api", tags=["mind"])


def _mind(studio: Studio):
    if studio.mind is None:
        raise HTTPException(503, "the mind is not running")
    return studio.mind


@router.get("/mind")
async def mind_status(limit: int = 50, status: str | None = None, studio: Studio = Depends(get_studio)):
    mind = _mind(studio)
    reason = await asyncio.to_thread(mind.why_not)
    journal = mind.journal
    thoughts = await asyncio.to_thread(journal.thoughts, max(1, min(limit, 200)), status)
    return {"enabled": studio.settings.mind.enabled, "state": reason or mind.state,
            **_daydream_wire(mind.daydreaming()),
            "ratings": await asyncio.to_thread(journal.ratings), "rating_choices": list(RATINGS),
            "thoughts": [t.to_wire() for t in thoughts]}


@router.get("/senses/devices")
async def senses_devices(studio: Studio = Depends(get_studio)):
    """The cameras and microphones Somni could use (mind.webcam, mind.microphone), for the welcome and the Mind tab.
    Software devices (OBS, streaming microphones) are left out; nothing is opened, only listed."""
    from ...mind import ffmpeg, scout
    found = await asyncio.to_thread(scout.ffmpeg_devices)
    real = [f for f in found if not f.virtual]
    return {"ffmpeg": ffmpeg.exe() is not None,
            "cameras": sorted({f.name for f in real if f.kind == "video"}),
            "microphones": sorted({f.name for f in real if f.kind == "audio"}),
            "webcam": studio.settings.mind.webcam, "microphone": studio.settings.mind.microphone}


@router.get("/mind/overview")
async def mind_overview(studio: Studio = Depends(get_studio)):
    """Drives, goals, what is waiting to be said, skills, strategies, handoffs, predictions, the
    self-model, the autonomy ladder and the value ledger."""
    out = await asyncio.to_thread(_mind(studio).overview)
    out["levels"] = LEVELS
    stream = getattr(getattr(_mind(studio), "presence", None), "stream", None)
    # Home Assistant's pushed changes (integrations/ha_events.py): connected, and how many it passed on.
    out["house_stream"] = {"connected": stream.connected, "events": stream.events} if stream is not None else None
    return out


@router.get("/mind/events")
async def mind_events(limit: int = 50, studio: Studio = Depends(get_studio)):
    events = await asyncio.to_thread(_mind(studio).journal.recent_events, max(1, min(limit, 500)))
    return {"events": [e.to_wire() for e in events]}


@router.get("/mind/events/{event_id}")
async def mind_event(event_id: int, studio: Studio = Depends(get_studio)):
    event = await asyncio.to_thread(_mind(studio).journal.event, event_id)
    if event is None:
        raise HTTPException(404, "no such event")
    return event.to_wire()


@router.put("/mind/thoughts/{thought_id}/rating")
async def rate_thought(thought_id: int, rating: str | None = Body(None, embed=True),
                       studio: Studio = Depends(get_studio)):
    """The user rates a thought useful, interesting, meh or wrong (null clears)."""
    try:
        found = await asyncio.to_thread(_mind(studio).rate, thought_id, rating)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if not found:
        raise HTTPException(404, "no such thought")
    return {"id": thought_id, "rating": rating}


@router.delete("/mind/thoughts/{thought_id}")
async def delete_thought(thought_id: int, studio: Studio = Depends(get_studio)):
    if not await asyncio.to_thread(_mind(studio).journal.delete_thought, thought_id):
        raise HTTPException(404, "no such thought")
    return {"deleted": thought_id}


@router.post("/mind/think")
async def think_now(studio: Studio = Depends(get_studio)):
    """One thought now, without waiting for you to be away (it still steps aside for games and sleep)."""
    mind = _mind(studio)
    thought = await asyncio.to_thread(mind.tick, True)
    if thought is None:
        return {"thought": None, "state": mind.state}
    return {"thought": thought.to_wire(), "state": mind.state}


@router.post("/mind/daydream")
async def daydream(body: dict | None = Body(None), studio: Studio = Depends(get_studio)):
    """Let Somni think for itself now, without waiting for you to be away, until you stop it: {} (or
    {"minutes": 45} for a set time), {"minutes": 0} to stop. It still steps aside for games, sleep and your
    messages."""
    mind = _mind(studio)
    minutes = (body or {}).get("minutes")
    left = mind.daydream() if minutes is None else mind.daydream(max(0.0, float(minutes)) * 60)
    reason = await asyncio.to_thread(mind.why_not)
    return {**_daydream_wire(left), "state": reason or mind.state}


def _daydream_wire(left: float) -> dict:
    """daydream_on, and daydream_s: seconds left, or None when it runs until stopped."""
    return {"daydream_on": left > 0, "daydream_s": None if left == float("inf") else round(left)}


@router.post("/mind/look")
async def look_now(studio: Studio = Depends(get_studio)):
    """One look through the camera, as the camera_look tool does (who and what is in view; the frame is dropped).
    For nightly practice on the real office: a script never opens the webcam itself, Studio holds it."""
    from ...mind.service import camera_look
    ok, seen = await asyncio.to_thread(camera_look, studio)
    return {"ok": bool(ok), "seen": seen}


@router.get("/mind/checkin")
async def checkin(studio: Studio = Depends(get_studio)):
    """The weekly check-in: five recent notes nobody has rated yet."""
    kept = await asyncio.to_thread(_mind(studio).journal.thoughts, 200, "kept")
    unrated = [t for t in kept if not t.rating]
    picked = random.sample(unrated, min(5, len(unrated)))
    return {"thoughts": [t.to_wire() for t in picked]}


# ---------------------------------------------------------------- the replay set (docs/plan.md, Phase 0)
def _replay(studio: Studio):
    runner = getattr(studio, "replay", None)
    if runner is None:
        from ...mind.replay import Runner
        runner = studio.replay = Runner(studio.engine.think, studio.paths.home.parent / "replay")
    return runner


@router.post("/mind/replay")
async def replay_start(ids: list[str] | None = Body(None, embed=True), label: str = Body("", embed=True),  # noqa: B008
                       reload: bool = Body(False, embed=True), studio: Studio = Depends(get_studio)):
    """Play the replay set (or the cases or categories named in `ids`) through a sandboxed mind with the loaded
    model. Nothing real is touched. Progress and results: GET /api/mind/replay."""
    _mind(studio)
    state = await asyncio.to_thread(_replay(studio).start, ids, label, reload)
    return {k: v for k, v in state.items() if k != "results"}


@router.get("/mind/replay")
async def replay_state(studio: Studio = Depends(get_studio)):
    return _replay(studio).state


# ---------------------------------------------------------------- what it brings up
@router.post("/mind/queue/{item_id}")
async def respond(item_id: str, response: str = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    """Your answer to a remark (liked | disliked), a suggestion (accept | decline), a question about
    something it noticed (accept | decline), or an action it took (revert); or snooze: not now, nothing
    on this topic for a day."""
    try:
        item = await asyncio.to_thread(_mind(studio).respond, item_id, response)
    except KeyError:
        raise HTTPException(404, "no such item") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"id": item.id, "status": item.status}


@router.delete("/mind/queue/{item_id}")
async def drop_item(item_id: str, studio: Studio = Depends(get_studio)):
    if not await asyncio.to_thread(_mind(studio).queue.remove, item_id):
        raise HTTPException(404, "no such item")
    return {"deleted": item_id}


# ---------------------------------------------------------------- goals
@router.post("/mind/goals")
async def add_goal(text: str = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    """A goal you give it: it outranks its own goals."""
    text = text.strip()
    if not 3 <= len(text) <= 300:
        raise HTTPException(400, "a goal is a short sentence")
    goal: Goal = await asyncio.to_thread(_mind(studio).goals.create, text, "user", [], ["user"], 1.0)
    return goal.__dict__


@router.put("/mind/goals/{goal_id}")
async def change_goal(goal_id: str, status: str | None = Body(None), pinned: bool | None = Body(None),
                      studio: Studio = Depends(get_studio)):
    """Veto, park, reactivate or pin a goal."""
    changes = {}
    if status is not None:
        if status not in ("active", "parked", "vetoed", "done"):
            raise HTTPException(400, "status is active, parked, vetoed or done")
        changes["status"] = status
    if pinned is not None:
        changes["pinned"] = bool(pinned)
    goal = await asyncio.to_thread(_mind(studio).goals.update, goal_id, **changes)
    if goal is None:
        raise HTTPException(404, "no such goal")
    return goal.__dict__


# ---------------------------------------------------------------- skills, handoffs
@router.delete("/mind/skills/{skill_id}")
async def retire_skill(skill_id: str, studio: Studio = Depends(get_studio)):
    if await asyncio.to_thread(_mind(studio).skills.update, skill_id, status="retired") is None:
        raise HTTPException(404, "no such skill")
    return {"retired": skill_id}


@router.delete("/mind/handoffs/{handoff_id}")
async def cancel_handoff(handoff_id: str, studio: Studio = Depends(get_studio)):
    if await asyncio.to_thread(_mind(studio).handoffs.update, handoff_id, status="cancelled") is None:
        raise HTTPException(404, "no such handoff")
    return {"cancelled": handoff_id}


# ---------------------------------------------------------------- autonomy ladder (user only)
def _ladder(studio: Studio, action_class: str):
    ladder = _mind(studio).env.ladder
    if ladder is None:
        raise HTTPException(503, "no autonomy ladder")
    if action_class not in CLASSES:
        raise HTTPException(404, f"no action class {action_class}")
    return ladder


@router.put("/mind/ladder/{action_class}")
async def set_level(action_class: str, level: int = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    try:
        rec = await asyncio.to_thread(_ladder(studio, action_class).set_level, action_class, level)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return rec.__dict__


@router.get("/mind/ladder/{action_class}/audit")
async def audit_sample(action_class: str, studio: Studio = Depends(get_studio)):
    """Five past actions of this kind, picked at random, for you to check."""
    sample = await asyncio.to_thread(_ladder(studio, action_class).audit_sample, action_class)
    return {"actions": [{"at": h[0], "what": h[1], "request": h[2]} for h in sample]}


@router.post("/mind/ladder/{action_class}/audit")
async def audit(action_class: str, all_right: bool = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    rec = await asyncio.to_thread(_ladder(studio, action_class).audit, action_class, all_right)
    return rec.__dict__


# ---------------------------------------------------------------- people (user only; docs/senses-design.md §6)
def _presence(studio: Studio):
    presence = getattr(_mind(studio), "presence", None)
    if presence is None:
        raise HTTPException(503, "no senses")
    return presence


@router.get("/people")
async def people(studio: Studio = Depends(get_studio)):
    """Everyone Somni keeps fingerprints of (never pictures), named or not."""
    presence = _presence(studio)
    rows = await asyncio.to_thread(presence.people.all)
    return {"faces_on": bool(studio.settings.mind.faces), "people": [p.to_wire() for p in rows]}


@router.put("/people/{person_id}")
async def name_someone(person_id: str, name: str = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    """You say who this is: they are named, and Somni gathers a few fingerprints of them silently."""
    from ...mind.service import name_person
    presence = _presence(studio)
    p = await asyncio.to_thread(presence.people.get, person_id)
    if p is None:
        raise HTTPException(404, "no such person")
    if not name.strip():
        raise HTTPException(400, "a name is needed")
    return {"result": await asyncio.to_thread(name_person, presence, p.label, name.strip())}


@router.post("/people/{person_id}/merge")
async def merge_people(person_id: str, into: str = Body(..., embed=True), studio: Studio = Depends(get_studio)):
    """Two entries that are one person."""
    keep = await asyncio.to_thread(_presence(studio).people.merge, into, person_id)
    if keep is None:
        raise HTTPException(404, "no such people, or the same one")
    return keep.to_wire()


@router.delete("/people/{person_id}")
async def forget_person(person_id: str, studio: Studio = Depends(get_studio)):
    """Forget someone: every fingerprint of them is deleted."""
    if not await asyncio.to_thread(_presence(studio).people.delete, person_id):
        raise HTTPException(404, "no such person")
    return {"deleted": person_id}
