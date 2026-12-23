"""Wiring the mind into the studio: its journal, the engine's thought call, and what it can reach.

What the mind reaches, and how it is limited:
  * tools: read-only ones only (loop.READ_ONLY_TOOLS), in a tool context that cannot control a
    device (no allowed domains), save a memory, schedule, sleep or speak, and whose lookups do not
    count as the user's news interests;
  * actions: an approved (or, at a high enough autonomy level, its own) request runs through
    Somni's normal chat path, exactly like a scheduled job, so every guard of that path applies and
    the user sees it in the chat;
  * memories: only conclusions, saved as `inferred` under somni/noticed/ (never trained until the
    user says yes), through the framework's memory checks;
  * scoring: the value ledger and the autonomy ladder live in Studio's data folder, outside the
    home's mind folder, and only user actions and Studio's scoring code write them.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path

from ..events import EventType
from ..settings import STUDIO_ROOT
from . import attention
from .backfill import backfill
from .camera import WebcamPresence
from .faces import FaceEngine, FaceWatch, People
from .governance import Ladder
from .journal import Event, Journal
from .ledger import Ledger
from .loop import READ_ONLY_TOOLS, Mind, MindEnv
from .rules import MAKE_TOOLS
from .presence import Moment, input_idle_s, notify, presence_entities, someone_there
from .senses import Senses
from .speakers import Speakers

log = logging.getLogger(__name__)

CHECKING = "(Somni is checking something on its own; the user did not ask)"


def journal_path(studio, data_dir: Path) -> Path:
    """<home>/mind/journal.db; a read-only home (someone else's Somni run) is never written to."""
    if studio.settings.somni.read_only:
        return Path(data_dir) / "mind" / "journal.db"
    return studio.paths.home / "mind" / "journal.db"


# Another program on the GPU above this share: a game or similar. The GPU guard only unloads the chat
# model above gpu.busy_percent (40%); the mind is stricter (measured 2026-11-22: a game at 28.5% did
# not pause the guard), so it neither loads the model nor talks to the user during a game.
MIND_GPU_PERCENT = 10.0
DAYDREAM_GPU_PERCENT = 40.0          # pressed Daydream: a browser showing Studio (13%, measured 2026-12-05) is no game


def gpu_taken(studio) -> str:
    """The name of another program using the GPU now, or ""."""
    gpu = studio.gpu
    if gpu is None:
        return ""
    if gpu.paused:
        return "another program"
    mind = getattr(studio, "mind", None)
    # Free time (a daydream, or the user away) takes a browser showing Studio (13%) for what it is, not a game;
    # a game is still stopped for by the GPU guard (gpu.paused) and by the higher limit.
    free = mind is not None and getattr(mind, "free_time", lambda: False)()
    limit = DAYDREAM_GPU_PERCENT if free else MIND_GPU_PERCENT
    busy = [u for u in getattr(gpu, "last_others", None) or [] if u.percent >= limit]
    return busy[0].name if busy else ""


def card_lent(studio) -> bool:
    """A sleep has the machine, or the model was unloaded on purpose (training, a test): the senses' CPU models stop
    too (2026-12-23: the scene model held ~3 GB of RAM all through a skills training night, leaving 1.7 GB free)."""
    if studio.sleep.running:
        return True
    status = studio.engine.status()
    return bool(status.get("held")) and status.get("state") == "unloaded"


def may_think(studio) -> str:
    """"" when the machine is free for a thought; otherwise why not, in words for the UI."""
    taken = gpu_taken(studio)
    if taken:
        return f"paused: {taken} is using the graphics card"
    if studio.sleep.running:
        return "asleep"
    if studio.engine.busy:
        return "waiting: answering you"
    status = studio.engine.status()
    if status.get("state") in ("loading", "error"):
        return f"waiting: the model is {status.get('state')}"
    if status.get("held") and status.get("state") == "unloaded":
        # Unloaded on purpose: a thought would come back empty at once and be tried again every tick
        # (measured: 1,469 empty "thoughts" on one event overnight 2026-12-04).
        return "waiting: the model is unloaded"
    return ""


def _store(studio, writable: bool = False):
    from ..engine.recall import open_read_only_store
    from ..somni.runtime import ensure_sleepai
    ensure_sleepai(studio.settings.somni.framework_path)
    if writable:
        from sleepai.memory.store import MemoryStore
        return MemoryStore(studio.paths.memory_db)
    return open_read_only_store(studio.paths.memory_db)


def recall(studio, text: str, k: int = 4, show: bool = False) -> list[tuple[str, str]]:
    """Memories related to a thought, from a READ-ONLY connection: musing never counts as using a
    memory (no touch(), so salience and the forgetting tiers stay the user's; review A2). `show`: the memories
    light up in the brain view, as they do when an answer recalls them."""
    if not text.strip() or not studio.paths.memory_db.exists():
        return []
    store = _store(studio)
    try:
        found = store.search(text, k=k)
    finally:
        store.db.close()
    if show and found:
        try:
            from ..engine.recall import classify
            studio.bus.publish(EventType.RECALL, request_id="mind", by_mind=True,
                               items=[i.to_wire() for i in classify(found, set())])
        except Exception:
            log.exception("could not show what the mind recalled")
    return [(m.key, m.summary) for m in found]


def watched_tool(studio, name: str, args: dict) -> tuple[bool, str]:
    """The mind's own read-only check, shown in the brain view like a tool an answer uses (marked by_mind,
    so the journal does not take it for a new happening)."""
    studio.bus.publish(EventType.TOOL_CALL, request_id="mind", by_mind=True, call_id=f"mind-{name}", name=name,
                       arguments=args)
    ok, summary = run_tool(studio, name, args)
    studio.bus.publish(EventType.TOOL_RESULT, request_id="mind", by_mind=True, call_id=f"mind-{name}", name=name,
                       ok=ok, summary=str(summary)[:200])
    return ok, summary


def run_tool(studio, name: str, args: dict) -> tuple[bool, str]:
    """A read-only tool, in a context that cannot change anything; or one of its own things made in its own folder
    (MAKE_TOOLS: files there, code run there and held to it)."""
    if name not in READ_ONLY_TOOLS and name not in MAKE_TOOLS:
        return False, f"{name} is not a tool the mind may use"
    if studio.settings.somni.read_only and name in MAKE_TOOLS:
        return False, "this home is read-only"
    if name == "code_run":
        args = {**args, "in_my_folder": True}          # never the read-and-compute runner with other rules
    if name == "camera_look":
        return camera_look(studio)
    from ..tools.catalog import ToolContext, ready_checker
    from ..tools.catalog import run_tool as run
    env = studio.engine._tool_env
    connections = env.connections if env is not None else studio.connections
    ctx = ToolContext(
        integration_config=connections.config, integration_ready=ready_checker(connections),
        integration_details=connections.details, allowed_domains=frozenset(), question=CHECKING,
        search_memory=lambda q: [{"key": k, "summary": s} for k, s in recall(studio, q, 6)],
        devices=getattr(env, "devices", None), system_info=getattr(env, "system_info", None),
        relocate=getattr(connections, "relocate", None),
        workspace=studio.paths.home / "workspace", look_at_self=getattr(env, "look_at_self", None),
        view_picture=getattr(env, "view_picture", None),   # its own pages, seen; show_user is chat only (no window
                                                           # pops up over a game while it is on its own)
        machine=getattr(env, "machine", None),        # diagnose reads; fix_part is not a mind tool
        log_problem=getattr(env, "log_problem", None))  # its own problem log: something to look into later
    record = run(name, args, ctx)
    # What the model would see from the tool, not the UI's one-line label ("6 devices" told the mind nothing).
    return record.ok, record.for_model()[:1500] if record.ok else (record.error or "failed")


def camera_look(studio) -> tuple[bool, str]:
    """Looking closer at the camera on purpose, for the mind and for chat (tools camera_look): who is in view
    (faces.FaceWatch.glance) and the things in view (vision.objects). The frame is dropped after the look."""
    mind = studio.mind
    presence = getattr(mind, "presence", None) if mind is not None else None
    if presence is None or not studio.settings.mind.webcam:
        return False, "no camera is set up"
    frame = presence.camera.frame_now()
    if frame is None:
        return False, "the camera gave no picture (busy or unplugged)"
    things = []
    vision = getattr(getattr(presence.faces, "engine", None), "vision", None)
    sight = getattr(presence, "sight", None)
    if sight is not None and sight.active():
        try:                                      # the room-wide detector (sight.py), 365 kinds
            things = [kind for kind, _conf, _box in vision.things(frame) if kind != "person"]
        except Exception:
            log.exception("could not name the things in view")
    elif vision is not None:
        try:
            things = sorted({kind for kind, _conf, _box in vision.objects(frame) if kind != "person"})
        except Exception:
            log.exception("could not name the things in view")
    if presence.faces.enabled():
        who = presence.faces.glance(frame)
    else:
        who = "faces are not checked (recognising faces is off: the user's setting mind.faces)"
    scene = ""
    if presence.scene.enabled():
        try:                                      # what is going on, in a sentence (scene.py)
            scene = presence.scene.describe_now(frame)
        except Exception:
            log.exception("the scene model could not look")
    del frame
    heard = presence.hearing.describe() if getattr(studio.settings.mind, "microphone", "") else ""
    return True, who + (f"; things in view: {', '.join(things)}" if things else "") + (
        f"; what is going on: {scene}" if scene else "") + (f"; sound near the PC: {heard}" if heard else "")


NEW_FACE_ATTENTION = 0.9           # meeting someone, or someone known arriving: always worth a thought
NOW_ATTENTION = 0.8                # the picture of what is going on changed (now.py): one thought about it
BACKGROUND = 0.25                  # a percept that is only part of the picture: kept, not thought about alone
BACKGROUND_MAX = 0.2               # under loop.MIN_PRIORITY
SAFETY_TEXT = re.compile(r"safety matter|at night|a face not seen before|unnamed person", re.I)
PERSON = re.compile(r"\bunnamed person \d+\b", re.I)
SENSE_WORDS = (("camera", "camera"), ("door", "door"), ("motion", "motion"), ("light", "lights"), ("speaker", "media"),
               ("temperature", "climate"), ("thermostat", "climate"))


def observation_tags(studio, text: str) -> list[str]:
    """Where an observation goes in the memory tree (and the 3D view): under "people" and the person when it is
    about someone the camera knows, otherwise under "observed" and the kind of sense."""
    names = [m.group(0).lower() for m in PERSON.finditer(text)]
    mind = getattr(studio, "mind", None)
    presence = getattr(mind, "presence", None) if mind is not None else None
    if presence is not None:
        low = text.lower()
        names += [p.label.lower() for p in presence.people.all() if p.name and p.name.lower() in low
                  and p.name.lower() != "the user"]
    if names:
        return ["people", *dict.fromkeys(names), "observed"]
    low = text.lower()
    kinds = [kind for word, kind in SENSE_WORDS if word in low]
    return ["observed", *dict.fromkeys(kinds)] if kinds else ["observed"]


def remember(studio, text: str, sources: list, observed: bool = False) -> str | None:
    """A conclusion as an inferred memory (never trained until confirmed, or strengthened by being seen again):
    somni/noticed/ for its thoughts, somni/observed/ for what its senses showed, tagged so people and observations
    are their own branches of the memory tree."""
    if studio.settings.somni.read_only:
        return None
    from sleepai.memory.lint import lint_memory
    from sleepai.memory.store import Memory

    from ..somni.store_reader import somni_today
    store = _store(studio, writable=True)
    try:
        row = store.db.execute("SELECT MAX(COALESCE((SELECT MAX(day) FROM episodes), 0), "
                               "COALESCE((SELECT MAX(created_day) FROM memories), 0))").fetchone()
        day = somni_today(int(row[0] or 0))
        slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "note"
        tags = observation_tags(studio, text) if observed else ["noticed"]
        memory = Memory(key=f"somni/{'observed' if observed else 'noticed'}/{slug}", type="fact", summary=text,
                        value=text, strength="inferred", sources=[*sources, "inferred"], tags=tags, created_day=day,
                        last_verified_day=day)
        problems = lint_memory(memory)
        if problems:
            log.info("the mind's conclusion was not saved: %s", "; ".join(problems))
            return None
        if store.active_by_key(memory.key) is not None:
            return None
        return store.insert(memory).id
    finally:
        store.db.close()


def remember_doing(studio, key: str, text: str, sources: list) -> bool:
    """Something Somni did (mind/doings.py), as a memory of its own: a fact the journal and its folder show, so
    "verified"; replaced when it changes (a goal finished, a file changed again)."""
    if studio.settings.somni.read_only:
        return False
    from sleepai.memory.store import Memory

    from ..somni.store_reader import somni_today
    store = _store(studio, writable=True)
    try:
        row = store.db.execute("SELECT MAX(COALESCE((SELECT MAX(day) FROM episodes), 0), "
                               "COALESCE((SELECT MAX(created_day) FROM memories), 0))").fetchone()
        day = somni_today(int(row[0] or 0))
        memory = Memory(key=key, type="fact", summary=text, value=text, strength="verified", sources=list(sources),
                        tags=["did"], created_day=day, last_verified_day=day)
        old = store.active_by_key(key)
        if old is None:
            store.insert(memory)
        elif old.value != text:
            store.supersede(old.id, memory)
        else:
            return False
        return True
    finally:
        store.db.close()


def strengthen(studio, memory_id: str, days: int) -> None:
    """Seen again on enough different days: trusted like a checked fact ("verified": a tool showed it, again and
    again), while its key and sources still say Somni observed it; the user never said it."""
    if studio.settings.somni.read_only:
        return
    store = _store(studio, writable=True)
    try:
        m = store.get(memory_id)
        if m is not None and m.strength == "inferred":
            store.update_fields(memory_id, strength="verified", sources=[*m.sources, f"mind:seen-on-{days}-days"])
    finally:
        store.db.close()


def person_tags(tags: list, old_label: str, new_label: str) -> list:
    """Notes about a person stay under "people", renamed to who they are. Linking them to other subjects (for
    the user, "about-user") is the memory system's own tagging, not done here (the user, 2026-11-23)."""
    return list(dict.fromkeys(new_label.lower() if t == old_label.lower() else t for t in tags))


def renamed(text: str, old_label: str, new_label: str) -> str:
    out = re.sub(re.escape(old_label), new_label, text, flags=re.I)
    return out[:1].upper() + out[1:] if out else out


def remember_naming(studio, old_label: str, name: str) -> str | None:
    """Being told who someone is, as a memory of its own: the user said it, so it is user-confirmed."""
    if studio.settings.somni.read_only:
        return None
    from sleepai.memory.store import Memory

    from ..somni.store_reader import somni_today
    who = "the user" if name.lower() == "the user" else name
    when = time.strftime("%A %d %B %Y", time.localtime())
    text = f"The person the camera first knew as {old_label} is {who} (the user said so on {when})."
    tags = ["people", who.lower(), "observed"]
    store = _store(studio, writable=True)
    try:
        row = store.db.execute("SELECT MAX(created_day) FROM memories").fetchone()
        day = somni_today(int(row[0] or 0))
        slug = re.sub(r"[^a-z0-9]+", "-", f"{old_label} is {who}".lower()).strip("-")[:48]
        m = Memory(key=f"somni/observed/{slug}", type="fact", summary=text, value=text, strength="user-confirmed",
                   sources=["mind:named-by-the-user", "user-confirmed"], tags=tags, created_day=day,
                   last_verified_day=day)
        if store.active_by_key(m.key) is not None:
            return None
        return store.insert(m).id
    finally:
        store.db.close()


def retag_person(studio, old_label: str, new_label: str) -> int:
    """Someone was named: memories filed under their old label follow them (tags and wording)."""
    if studio.settings.somni.read_only or old_label.lower() == new_label.lower():
        return 0
    store = _store(studio, writable=True)
    moved = 0
    try:
        rows = store.db.execute("SELECT memory_id FROM memory_tags WHERE tag = ?", (old_label.lower(),)).fetchall()
        for (mid,) in rows:
            m = store.get(mid)
            if m is None:
                continue
            store.set_tags(mid, person_tags(m.tags or [], old_label, new_label))
            store.update_fields(mid, summary=renamed(m.summary, old_label, new_label),
                                value=renamed(m.value, old_label, new_label))
            moved += 1
    finally:
        store.db.close()
    return moved


def confirm_memory(studio, memory_id: str, yes: bool) -> None:
    """The user said yes (now user-confirmed: sleep may learn it) or no (disputed, kept as a record)."""
    store = _store(studio, writable=True)
    try:
        if yes:
            store.update_fields(memory_id, strength="user-confirmed")
        else:
            store.update_fields(memory_id, status="disputed", rejection_reason="the user said it is not right")
    finally:
        store.db.close()


class PresenceWatch:
    """The current moment (presence.Moment): input at this PC, gaming, Studio open, and Home
    Assistant's presence sensors (a camera's person detection once there is one), polled at most once
    a minute. Someone appearing is also a happening in the journal. Home Assistant also pushes its changes
    (integrations/ha_events.py): a change worth seeing at once brings the next read forward, at most one read
    every PUSH_GAP_S."""
    POLL_S = 60.0
    PUSH_GAP_S = 5.0

    def __init__(self, studio, clock=time.time, people_dir: Path | None = None, engine=None) -> None:
        self.studio, self.clock = studio, clock
        self.mind = None
        self._polled = 0.0
        self._seen_at: float | None = None
        self._there = False
        self.senses = Senses(clock)
        self.people = People(people_dir or studio.paths.home / "mind" / "people", clock)
        engine = engine or FaceEngine(STUDIO_ROOT / "data" / "models" / "faces")
        vision = getattr(engine, "vision", None)
        if vision is not None and getattr(vision, "doubts_path", "") is None:
            vision.doubts_path = self.people.path.parent / "sight_doubts.json"
        self.faces = FaceWatch(engine, self.people, lambda: bool(studio.settings.mind.faces) and engine.available(),
                               clock, on_percept=self._camera_saw, on_greet=self._greet)
        from .hearing import HearingWatch
        from .scene import SceneModel, SceneWatch, server_exe
        repo = getattr(getattr(studio.settings, "somni", None), "repo_path", None)
        self.scene_model = SceneModel(server_exe(Path(repo)) if repo else None, allowed=lambda: not card_lent(studio))
        # Not while a game has the card: the user is busy, and the CPU is the game's too (2026-11-30, the user, of a
        # CPU job during a game: "why is my cpu at 100%").
        from .sight import SightWatch
        self.sight = SightWatch(vision, lambda: bool(getattr(studio.settings.mind, "sight", True)), clock)
        self.scene = SceneWatch(self.scene_model, lambda: bool(getattr(studio.settings.mind, "scene", False))
                                and self.scene_model.available() and not (getattr(studio, "gpu", None) and gpu_taken(studio))
                                and not card_lent(studio),
                                clock, on_percept=self._camera_saw,
                                who=self.faces.names_in, sight=self.sight)
        from .camera import ffmpeg_grab
        from .scout import DeviceScout, ffmpeg_hears
        # Which camera and microphone: the scout keeps working ones in use whatever port or name they come
        # under (mind/scout.py); the settings are its first choice.
        self.scout = DeviceScout(
            self.people.path.parent.parent / "devices.json",   # <home>/mind/devices.json, beside people/
            lambda: {"video": studio.settings.mind.webcam, "audio": getattr(studio.settings.mind, "microphone", "")},
            {"video": lambda name: self._camera_works(name, ffmpeg_grab), "audio": ffmpeg_hears},
            tell=self._devices_changed, seek=lambda: bool(getattr(studio.settings.mind, "seek_devices", True)))
        self.camera = WebcamPresence(self.scout.camera, clock, on_arrival=self._camera_saw,
                                     looker=self.faces, scene=self.scene, sight=self.sight)
        from .now import Now
        self.now = Now(clock, moment=self.moment)
        self.hearing = HearingWatch(self.scout.microphone, clock=clock, on_percept=self._heard,
                                    on_change=lambda state: self.now.observe("microphone", "microphone", state, ""))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._poll_lock = threading.Lock()
        self.stream = None
        self.camera.on_failed = lambda: self.scout.failed("video")
        self.hearing.on_failed = lambda: self.scout.failed("audio")

    def _camera_saw(self, what: str) -> None:
        percept = self.senses.camera_percept(self.studio.settings.mind.webcam, what)
        if percept is not None:
            self._perceive([percept])
        m = re.search(r"kept as (unnamed person \d+)", what)
        if m:
            # Someone new: filed away at once, the way a person remembers meeting someone (the user, 2026-11-23).
            when = time.strftime("%A %d %B %Y at %H:%M", time.localtime(self.clock()))
            label = m.group(1)
            try:
                p = self.people.find(label)
                looks = {k: v for k, v in (p.looks if p is not None else {}).items() if k in ("hair", "top")}
                from .faces import looks_phrase
                remember(self.studio, f"{label[0].upper()}{label[1:]} was first seen at the camera "
                         f"\"{self.studio.settings.mind.webcam}\" on {when}{looks_phrase(looks)}.", ["mind:camera"],
                         observed=True)
            except Exception:
                log.exception("could not file a first sighting")

    def _heard(self, what: str, state: str) -> None:
        percept = self.senses.pc_percept("microphone", getattr(self.studio.settings.mind, "microphone", ""), state, what)
        if percept is not None:
            self._perceive([percept])

    def _greet(self, person, seen: dict, reason: str) -> None:
        """Someone known arrived: the arrival is a live, high-attention happening, so the mind thinks about it at once
        and greets them in its own words, or not at all. There is no coded greeting any more (2026-11-30, the user:
        "somni just said good morning ... even though the model is not loaded. so that means its a premade greeting");
        with the model busy or away, nothing is said."""
        return

    def _perceive(self, percepts) -> None:
        """Changes the senses noticed, as journal happenings (what the source reported: tool provenance)."""
        if self.mind is None:
            return
        journal = self.mind.journal
        for sense, text in percepts:
            boundary = self.now.observe(sense.kind, sense.name, sense.state, text)
            if boundary is not None:
                # The picture changed: its episode and its thought, even when the percept itself is a repeat in
                # the journal (until 2026-11-30 a repeat dropped them, after the picture had already moved on).
                if boundary.episode:
                    journal.add_event(Event("sense", "now.episode", boundary.episode, "tool", attention=0.05))
                if boundary.think and " arrived at the camera" not in text:
                    journal.add_event(Event("sense", "now", f"{boundary.change[0].upper()}{boundary.change[1:]}. "
                                            f"{self.now.line()}", "tool", attention=NOW_ATTENTION))
            event = Event("sense", sense.id, text, "tool")
            if journal.similar_recent(event.kind, event.subject, event.text, attention.COLLAPSE_S):
                continue
            event.attention = round(min(1.0, attention.score(journal, event) * self.senses.weight(sense, text)), 3)
            if text.startswith("a face not seen before") or " arrived at the camera" in text:
                # Meeting someone new is news however busy the camera was (measured 2026-11-23: scored 0.08 after
                # a morning of movement reports, so the mind never asked who it was).
                event.attention = max(event.attention, NEW_FACE_ATTENTION)
            elif not SAFETY_TEXT.search(text):
                # The record, not a thought of its own: what it means is thought about with the whole picture
                # (now.py), when the picture changes.
                event.attention = min(event.attention * BACKGROUND, BACKGROUND_MAX)
            journal.add_event(event)

    def on_bus(self, kind, payload: dict) -> None:
        """Somni's own device commands, so the change they cause is not taken for news."""
        if kind is EventType.TOOL_RESULT and payload.get("ok"):
            self.senses.note_command(str(payload.get("name", "")), str(payload.get("summary", "")))

    # A sensor like the webcam: the mind starts and stops it. Home Assistant is read every POLL_S.
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="somni-senses", daemon=True)
            self._thread.start()
        self.scout.start()
        if self.stream is None:
            from ..integrations.ha_events import StateStream
            from .senses import worth_pushing
            self.stream = StateStream(self._home_config, self._pushed, wants=worth_pushing)
            self.stream.start()

    def _camera_works(self, name: str, grab) -> bool:
        """One try of a camera, through the webcam's own lock (DirectShow serves one reader at a time)."""
        with self.camera._device_lock:
            return bool(grab(name))

    def _devices_changed(self, text: str, attention_score: float) -> None:
        """What the scout noticed (a camera lost, found, renamed): a happening in the journal, worth a thought when it
        matters (losing a sense is told to the user; a new device may be worth asking about)."""
        if self.mind is None:
            return
        self.mind.journal.add_event(Event("sense", "senses.devices", text, "tool", attention=attention_score))

    def _home_config(self) -> dict | None:
        from ..integrations.base import State
        from ..tools.catalog import HOME
        conns = self.studio.connections
        return conns.config(HOME.id) if conns.status_of(HOME).state is State.CONNECTED else None

    def _pushed(self, _entity: str, _state: dict) -> None:
        """A change Home Assistant pushed: the senses thread reads within its next tick (5 s)."""
        self._polled = min(self._polled, self.clock() - self.POLL_S + self.PUSH_GAP_S)

    def stop(self) -> None:
        self._stop.set()
        if self.stream is not None:
            self.stream.stop()
        self.scout.stop()
        self.scene_model.stop()                    # its server runs only while the mind does

    def _run(self) -> None:
        while not self._stop.wait(5.0):
            try:
                if not self.scene_model.allowed():         # a sleep or training has the machine: free its RAM now,
                    self.scene_model.stop_if_idle(0.0)     # whether or not the camera loop reaches its scene step
            except Exception:
                log.exception("stopping the scene model failed")
            try:
                self._poll()
            except Exception:
                log.exception("reading the senses failed")

    def _poll(self) -> None:
        # Called by the senses thread and by moment(): one reads at a time, the other skips.
        if self.clock() - self._polled < self.POLL_S or not self._poll_lock.acquire(blocking=False):
            return
        try:
            self._polled = self.clock()
            self._read()
        finally:
            self._poll_lock.release()

    def _read(self) -> None:
        from ..integrations.base import State
        from ..tools.catalog import HOME
        self.senses.update_pc(self.studio.settings.mind.webcam, self.camera.describe())
        conns = self.studio.connections
        try:
            if conns.status_of(HOME).state is not State.CONNECTED:
                return
            all_rows = HOME.states(conns.config(HOME.id), limit=1000)
        except Exception as exc:                          # sensing must never break the mind
            log.debug("presence poll failed: %s", exc)
            return
        self._perceive(self.senses.update_ha(all_rows))
        rows = presence_entities(all_rows)
        there = [r for r in rows if someone_there(r)]
        if there:
            self._seen_at = self.clock()
        self._there = bool(there)                          # the change itself is a sense percept (senses.py)

    def moment(self) -> Moment:
        self._poll()
        seen = [t for t in (self._seen_at, self.camera.seen_at) if t is not None]
        return Moment(idle_s=input_idle_s(), gaming=bool(gpu_taken(self.studio)),
                      studio_open=self.studio.bus.client_count > 0,
                      seen_s=self.clock() - max(seen) if seen else None,
                      hour=time.localtime(self.clock()).tm_hour, camera=self.camera.describe())


def name_person(presence: PresenceWatch, label: str, name: str) -> str:
    """Who someone is, from the user's words (the mind checked that). Someone already known by that name is
    the same person: the groups merge. Either way Somni then gathers a baseline of fingerprints silently."""
    people = presence.people
    p = people.find(label)
    if p is None:
        return f"no one is called {label!r}"
    same = people.find(name)
    if same is not None and same.id != p.id:
        people.merge(same.id, p.id)
        presence.faces.confirm(same.id, same.name or name)
        return f"{label} is {same.label}: merged, gathering more fingerprints"
    presence.faces.confirm(p.id, name)
    studio = getattr(presence, "studio", None)
    if studio is not None:
        try:
            retag_person(studio, label, name)
            remember_naming(studio, label, name)
        except Exception:
            log.exception("could not move memories to the new name")
    return f"{label} is now {name}; gathering a few fingerprints"


def publish_remark(studio, remark: dict) -> None:
    """Show the remark in the chat and say it aloud, through the same speech pipeline as an answer (the browser
    used to ask for it separately, and a remark at 12:11 on 2026-11-23 was never heard)."""
    studio.bus.publish(EventType.MIND_REMARK, **remark)
    env = getattr(studio.engine, "_tool_env", None)
    if env is not None and getattr(env, "conversation", None) is not None:
        try:
            env.conversation.remark(str(remark.get("text", "")))
        except Exception:
            log.exception("could not add a remark to the conversation")
    speech = getattr(studio, "speech", None)
    if speech is None:
        return
    try:
        session = speech.session(f"remark-{remark.get('id', '')}")
        if session is not None:
            session.finish(str(remark.get("text", "")))
    except Exception:                                     # a voice problem must not lose the remark
        log.exception("could not speak a remark")


def describe_person(presence, label: str) -> str:
    p = presence.people.find(label)
    if p is None:
        return ""
    webcam = presence.studio.settings.mind.webcam
    return presence.people.describe(p.id, f'the camera "{webcam}"' if webcam else "the camera")


def correct_looks(presence, label: str, fixes: dict) -> None:
    """The user's words about how someone looks replace the camera's measurement, in their looks and in the
    memories about them (the words the camera put there, e.g. "grey hair" -> "brown hair")."""
    p = presence.people.find(label)
    if p is None:
        return
    old = dict(p.looks)
    presence.people.set_looks(p.id, fixes, by_user=True)
    studio = presence.studio
    if studio.settings.somni.read_only:
        return
    store = _store(studio, writable=True)
    try:
        rows = store.db.execute("SELECT memory_id FROM memory_tags WHERE tag = ?", (p.label.lower(),)).fetchall()
        for (mid,) in rows:
            m = store.get(mid)
            if m is None:
                continue
            text = m.summary
            for key, word in (("hair", "hair"), ("top", "top")):
                if fixes.get(key) and old.get(key):
                    text = text.replace(f"{old[key]} {word}", f"{fixes[key]} {word}")
            if text != m.summary:
                store.update_fields(mid, summary=text, value=text)
    finally:
        store.db.close()


def preferred_name(studio) -> str:
    """What the user asked to be called (their memory "user/preferred-name"), or ""."""
    if not studio.paths.memory_db.exists():
        return ""
    store = _store(studio)
    try:
        m = store.active_by_key("user/preferred-name")
    finally:
        store.db.close()
    found = re.search(r"preferred name is ([A-Za-z][A-Za-z .'-]{0,30}?)\.?$", m.value if m else "")
    return found.group(1).strip() if found else ""


def person_looks(presence, label: str) -> dict:
    p = presence.people.find(label)
    return presence.people.looks_now(p.id) if p is not None else {}


IS_NAME = """Someone began a message to a home assistant with:
"{words}"
Is "{name}" the name of the person speaking, telling the assistant who they are? Answer YES or NO."""


def is_name(studio, name: str, words: str):
    """A Future: True/False, or None when the model gave no answer (a question came first). It runs as one of
    the mind's thoughts, after any answer waiting (mind/speakers.py)."""
    from concurrent.futures import Future
    out: Future = Future()
    try:
        thought = studio.engine.think([{"role": "user", "content": IS_NAME.format(words=words[:200], name=name)}], 3)
    except Exception:
        out.set_result(None)
        return out

    def done(f):
        try:
            text = (f.result() or "").strip().upper()
        except Exception:
            text = ""
        out.set_result(True if text.startswith("YES") else False if text.startswith("NO") else None)
    thought.add_done_callback(done)
    return out


def build_mind(studio, data_dir: Path) -> Mind:
    from ..somni.awake_formation import form_awake
    from .doings import digest as doings_digest
    journal = Journal(journal_path(studio, data_dir))
    presence = PresenceWatch(studio, people_dir=journal_path(studio, data_dir).parent / "people")
    env = MindEnv(
        step=getattr(studio.engine, "step", None),
        show_thought=lambda thought, focus: studio.bus.publish(EventType.MIND_THOUGHT,
                                                               **{**thought.to_wire(), "situation": focus}),
        run_tool=lambda name, args: watched_tool(studio, name, args),
        ask=lambda request, label: studio.engine.ask(request, scheduled=label),
        remember=lambda text, sources, observed=False: remember(studio, text, sources, observed),
        strengthen=lambda memory_id, days: strengthen(studio, memory_id, days),
        confirm_memory=lambda memory_id, yes: confirm_memory(studio, memory_id, yes),
        publish=lambda remark: publish_remark(studio, remark),
        ledger=Ledger(Path(data_dir) / "mind" / "ledger.db"),
        ladder=Ladder(Path(data_dir) / "mind" / "ladder.json"),
        full_access=lambda: bool(getattr(studio, "full_access", None) and studio.full_access.on()),
        moment=presence.moment, notify=notify, sensors=(presence.camera, presence.hearing, presence),
        senses=presence.senses.block, name_person=lambda label, name: name_person(presence, label, name),
        describe_person=lambda label: describe_person(presence, label),
        person_looks=lambda label: person_looks(presence, label),
        correct_looks=lambda label, fixes: correct_looks(presence, label, fixes),
        doubt_sight=lambda words: presence.faces.engine.vision.doubt(words),
        backfill=lambda: backfill(journal, studio.paths.memory_db, studio.paths.home / "tool_lessons.jsonl"),
        form_awake=lambda: form_awake(studio),
        doings=lambda goals: doings_digest(journal, goals, studio.paths.home / "workspace",
                                           studio.paths.home / "mind" / "doings.json",
                                           lambda key, text, sources: remember_doing(studio, key, text, sources)))
    mind = Mind(journal, studio.engine.think, lambda: studio.settings.mind, lambda: may_think(studio),
                recall=lambda text: recall(studio, text, show=True), env=env)
    presence.mind = mind
    mind.presence = presence                      # /api/people: the user's view of who Somni knows
    studio.bus.listen(mind.on_event)
    studio.bus.listen(presence.on_bus)
    # Who is talking: their words, the conversation so far, or the one person the camera matched.
    from ..speech.voices import VoicePrint, Voices, VoiceWatch
    voices = VoiceWatch(VoicePrint(STUDIO_ROOT / "data" / "models" / "audio"),
                        Voices(presence.people.path.parent / "voices.json"),
                        # Who is at the camera as they speak: faces in one fresh frame (in_view's looks are
                        # only taken on movement, so it is usually empty while someone sits and talks).
                        seen=lambda: [(n, False) for n in presence.faces.names_in(presence.camera.frame_now())],
                        enabled=lambda: bool(getattr(studio.settings.mind, "voices", True))
                        and not studio.settings.somni.read_only)
    studio.voices = voices                        # api/routes/listen.py hears each utterance with it
    speakers = Speakers(None if studio.settings.somni.read_only else studio.paths.home / "speakers.json",
                        in_view=presence.faces.in_view, check_name=lambda name, words: is_name(studio, name, words),
                        voice=voices.latest)
    studio.bus.listen(speakers.on_bus)
    mind.speakers = speakers
    tool_env = getattr(studio.engine, "_tool_env", None)
    if tool_env is not None:
        tool_env.speaker = speakers.current
        from ..speech.voices import voice_note
        tool_env.voice_note = lambda: voice_note(voices.latest())
    return mind
