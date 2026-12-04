"""What the tools share: the integrations (Home Assistant, email, the web, the user's own API), the smart home's
device list and how device names are matched."""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from ..integrations.custom_api import CustomApi
from ..integrations.email_imap import EmailImap
from ..integrations.home_assistant import HomeAssistant
from ..integrations.web import WebLookup

if TYPE_CHECKING:
    from .base import ToolContext

log = logging.getLogger(__name__)


GENERIC_NAME_WORDS = {"the", "a", "my", "light", "lights", "lamp", "bulb", "plug", "switch", "display", "speaker",
                      "hub", "stick", "streaming", "tv", "mini", "google", "nest", "smart", "room"}


def _distinct_words(name: str) -> set[str]:
    """'Kitchen speaker 2' -> {'kitchen'}; 'Roku Streaming Stick' -> {'roku'}."""
    words = {w for w in re.findall(r"[a-z0-9]+", name.lower()) if not w.isdigit()}
    return (words - GENERIC_NAME_WORDS) or words


# ---------------------------------------------------------------- smart home
HOME = HomeAssistant()


EMAIL = EmailImap()


DEVICE_LIST_TTL_S = 60


MAX_DEVICE_NAMES = 60


_device_cache: dict = {"key": None, "at": 0.0, "names": []}


def _device_names(config: dict) -> list[str]:
    import time
    key = (config.get("url"), config.get("token"))
    now = time.monotonic()
    if _device_cache["key"] == key and now - _device_cache["at"] < DEVICE_LIST_TTL_S:
        return _device_cache["names"]
    try:
        rows = HOME.states(config, limit=1000)
    except Exception as exc:                 # no device list is better than no answer
        log.warning("could not list devices: %s", exc)
        return []
    useful = [r for r in rows if r["entity_id"].split(".", 1)[0] not in ("sun", "zone", "person", "update")]
    names = [f"{r['name']} ({r['entity_id']}" + (f", {r['room']})" if r.get("room") else ")")
             for r in useful[:MAX_DEVICE_NAMES]]
    _device_cache.update(key=key, at=now, names=names)
    return names


def _has_direct_speakers(ctx: ToolContext) -> bool:
    return ctx.devices is not None and any(link["driver"] == "cast" for link in ctx.devices.links)


# ---------------------------------------------------------------- the web
WEB = WebLookup()


HERE = ("", "here", "home", "my location", "current location", "local", "my city", "my town", "my area")


# ---------------------------------------------------------------- the user's own API
API = CustomApi()
