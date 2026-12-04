"""The web, the weather, this computer and the camera."""
from __future__ import annotations

import datetime as dt

from .services import HERE, WEB
from .base import ToolContext, ToolFailed


def _web_search(args: dict, ctx: ToolContext) -> dict:
    return WEB.search(ctx.integration_config(WEB.id), args["query"], 5)


def _weather(args: dict, ctx: ToolContext) -> dict:
    place = (args.get("place") or "").strip()
    if place.lower() in HERE:
        raise ToolFailed("weather needs a town. Work out where the user is (their memories, then computer_info) "
                         "and call weather again with it")
    return WEB.weather(place)


def _camera_look(_args: dict, ctx: ToolContext) -> dict:
    """The same look the mind takes on purpose (mind/service.camera_look): faces compared with the people it
    knows, and the things in view. Nothing is kept: words only."""
    ok, seen = ctx.look() if ctx.look else (False, "no camera is set up")
    if not ok:
        raise ToolFailed(seen)
    return {"in_view_now": seen}


def _computer_info(_args: dict, ctx: ToolContext) -> dict:
    from ..location import computer_place
    now = dt.datetime.now().astimezone()
    info = {"date": now.strftime("%A %d %B %Y"), "time": now.strftime("%H:%M"), "time_zone": now.tzname() or ""}
    place = computer_place()
    info["location"] = place or "unknown (this computer's location service is off)"
    if place and ctx.learn_place:
        ctx.learn_place(place)
    return info


def _web_read(args: dict, ctx: ToolContext) -> dict:
    return WEB.read(args["url"].strip())
