"""Know-how: how Somni gets common jobs done, as ordinary memories recalled only when relevant.

Identity memories are in every context; these are not. Each is a "how-to" memory worded with the
everyday words for its job ("new bulb", "add a light", "put it in the office"), so recall's word
match brings it up for a request about that job and leaves it out of everything else (engine/recall.py:
a memory must share a quarter of the question's words). Short on purpose: every recalled line is
read by the model on every step.

They are studio memories (source studio:how-to): kept current when the studio changes them, never
overwriting one the user edited. Like any memory they show in the graph and can be rejected.
"""
from __future__ import annotations

from .home import HomePaths

HOWTO_TAG = "how-to"
SOURCE = "studio:how-to"
TAGS = (HOWTO_TAG,)     # not "somni": the map files a shared tag under one branch only

NOTES: list[tuple[str, str]] = [
    ("somni/how-to/new-device",
     "How to add a new device (smart bulb, light, lamp, plug, speaker) and name it or put it in a room: "
     "devices_find to see what is new on the network, then home_organize with the new device, its name and "
     "room (it adds a new bulb to Home Assistant itself), then check with home_states."),
    ("somni/how-to/room-lights",
     "How to turn on, turn off, dim or change the color of all the lights in a room (office lights, kitchen "
     "lights): home_assist with the request in plain words, or home_control on every light in that room. "
     "Then check that each light changed with home_states."),
    ("somni/how-to/later",
     "How to do something later, at a time, every day, on weekdays or as a reminder: the schedule tool, with "
     "'do' written in full naming the devices or room (never 'it' or 'them'), and when."),
    ("somni/how-to/routine",
     "How to make a routine or automation that runs by itself at sunrise, sunset or when a device changes: "
     "home_routine with what to do in plain words and when."),
    ("somni/how-to/briefing",
     "How to give a briefing or morning update with the news and weather: the briefing tool, with the town "
     "the user lives in and the topics they care about from memory."),
    ("somni/how-to/music",
     "How to play music or the radio on a speaker or display: play_music with the genre or station and the "
     "speaker; pause or stop it with home_control."),
    ("somni/how-to/stuck",
     "How to finish a task with several steps: do one step at a time with tools, check each result, try "
     "another way when a step fails, and say plainly what could not be done instead of claiming it worked."),
]


def ensure_howto(paths: HomePaths) -> int:
    """Add missing know-how memories and refresh the studio's own. Returns how many changed."""
    from sleepai.memory.store import Memory, MemoryStore
    store = MemoryStore(paths.memory_db)
    changed = 0
    try:
        for key, summary in NOTES:
            existing = store.active_by_key(key)
            memory = Memory(key=key, type="fact", summary=summary, value=summary, strength="verified",
                            sources=[SOURCE], tags=list(TAGS))
            if existing is None:
                store.insert(memory)
            elif SOURCE in existing.sources and existing.summary != summary:
                store.supersede(existing.id, memory)
            elif SOURCE in existing.sources and list(existing.tags) != list(TAGS):
                store.set_tags(existing.id, list(TAGS))   # older notes were tagged "how-to, somni"
            else:
                continue                         # current, or the user's own version
            changed += 1
    finally:
        store.db.close()
    return changed
