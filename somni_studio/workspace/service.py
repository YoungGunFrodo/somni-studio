"""Wiring the workspace into the studio (docs/sentient-design.md, phase W1).

Built always (so /api/workspace can say it is off), started only when workspace.enabled is on. It reads the mind's
journal through a listener and Studio's state through small callables; it changes nothing outside its own folder
(<home>/mind/workspace/, made on first save) and publishes one bus event per broadcast for the UI.
"""
from __future__ import annotations

import logging

import time

from ..events import EventType
from ..mind import drives
from ..mind.presence import daypart
from ..mind.rules import READ_ONLY_TOOLS
from .affect import Affect
from .centers import BodyCenter, DrivesCenter, EventsCenter, JobsCenter, awareness_note
from .concepts import Concepts
from .core import Proposal, Workspace
from .feelings import AffectCenter
from .habits import Habits, HabitsCenter
from .memory import MemoryCenter, SideStore, shared_embedder
from .people import USER, PeopleCenter
from .selfmodel import Calibration, chapter
from .reactions import Reactions
from .tallies import Tallies
from .thinking import Thinking
from .tone import STRONG, Tone

PRESENT = ("just talked", "using the PC", "seen")

log = logging.getLogger(__name__)


def build_workspace(studio) -> Workspace:
    mind = studio.mind
    folder = studio.paths.home / "mind" / "workspace"
    events = EventsCenter(Tallies(folder / "tallies.json"))

    def model_state() -> str:
        try:
            return str(studio.engine.status().get("state", "?"))
        except Exception:
            return "?"

    def gpu_taken() -> str:
        try:
            return studio.engine.gpu_taken() or ""
        except Exception:
            return ""

    affect = Affect(folder / "affect.json")
    holder = {}
    reactions = Reactions(affect, folder / "marks.json",
                          learning_rate=lambda: holder["affect"].dials["learning_rate"] if "affect" in holder else 0.7)

    def moment():
        try:
            return mind.env.moment() if mind.env.moment is not None else None
        except Exception:
            return None

    def social_need() -> float:
        try:
            return float(drives.levels(mind.journal, mind.queue)["rapport"]["level"])
        except Exception:
            return 0.0

    feel = AffectCenter(affect, reactions, social_need=_cached(social_need, 300),
                        user_present=lambda: (m := moment()) is not None and m.context in PRESENT)
    holder["affect"] = feel

    def active_memories() -> list[tuple[str, str, float]]:
        import sqlite3
        db_path = studio.paths.memory_db
        if not db_path.exists():
            return []
        db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
        try:
            rows = db.execute("SELECT id, summary, created_at FROM memories WHERE status='active'").fetchall()
        finally:
            db.close()
        return [(r[0], r[1], float(r[2])) for r in rows if r[1]]

    memory = MemoryCenter(active_memories, SideStore(folder / "memory_side.db"), shared_embedder(),
                          mood=lambda: affect.levels)
    reactions.on_mark = lambda mark: memory.tag_primed(mark["valence"], affect.levels["arousal"], mark["context"])

    def memories_for(label: str) -> list[tuple[str, str]]:
        import sqlite3
        db_path = studio.paths.memory_db
        if not db_path.exists():
            return []
        db = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
        try:
            if label == USER:
                rows = db.execute(
                    "SELECT id, summary FROM memories WHERE status='active' AND (key LIKE 'user/%' OR key LIKE "
                    "'the-user/%' OR id IN (SELECT memory_id FROM memory_tags WHERE tag='about-user')) "
                    "ORDER BY created_at DESC LIMIT 20").fetchall()
            else:
                low = label.lower()
                rows = db.execute(
                    "SELECT id, summary FROM memories WHERE status='active' AND (key LIKE ? OR id IN "
                    "(SELECT memory_id FROM memory_tags WHERE tag=?)) ORDER BY created_at DESC LIMIT 20",
                    (low.replace(" ", "-") + "/%", low)).fetchall()
        except sqlite3.Error:
            rows = []
        finally:
            db.close()
        return [(r[0], r[1]) for r in rows]

    def known_people() -> list:
        presence = getattr(mind, "presence", None)
        try:
            return presence.people.all() if presence is not None else []
        except Exception:
            return []

    def user_mood() -> dict:
        now = time.time()
        recent = [r for r, _c in list(reactions.history) if now - r.ts <= 3600]
        if not recent:
            return {"reading": "no recent signal", "confidence": 0.0}
        mean = sum(r.reward * r.confidence for r in recent) / sum(r.confidence for r in recent)
        reading = "pleased" if mean > 0.3 else "annoyed" if mean < -0.3 else "neutral"
        return {"reading": reading, "confidence": round(min(1.0, 0.3 * len(recent)), 2), "mean": round(mean, 3)}

    people = PeopleCenter(known_people, memories_for, mood=lambda: affect.levels, user_mood=user_mood,
                          prime=lambda texts: memory._submit(lambda: memory.prime(texts)),
                          path=folder / "people.json")
    calibration = Calibration(folder / "calibration.json")
    habits = Habits(folder / "habits.json", read_only_tools=READ_ONLY_TOOLS)
    habits_center = HabitsCenter(habits)
    reactions.on_outcome = lambda act_id, reward: calibration.outcome(act_id, reward > 0)
    concepts = Concepts(folder / "concepts.json")
    reactions.on_trace = concepts.record
    tone = Tone(folder / "tone.json")
    centers = [
        events,
        feel,
        memory,
        people,
        habits_center,
        BodyCenter(mind.journal, gpu_taken, model_state),
        DrivesCenter(lambda: drives.levels(mind.journal, mind.queue), lambda: drives.drive_weights(mind.env.ledger),
                     drives.SETPOINT),
        JobsCenter(lambda: studio.jobs.book.jobs() if studio.jobs is not None else []),
    ]

    holder_ws = {}

    def published(b) -> None:
        studio.bus.publish(EventType.WORKSPACE, **b.to_wire())
        if "thinking" in holder_ws:
            holder_ws["thinking"].on_broadcast(b)

    ws = Workspace(centers, on_broadcast=published)

    def ticked(d: dict) -> None:
        # Only while someone is watching: the brain view animates every look, exactly as it happened.
        if studio.bus.client_count:
            s = studio.settings.workspace
            studio.bus.publish(EventType.WORKSPACE_TICK, note=s.awareness_note, priming=s.priming, **d)
    ws.on_tick = ticked
    memory.on_primed = lambda found: studio.bus.publish(EventType.WORKSPACE_PRIMED, memories=found) \
        if studio.bus.client_count else None
    # Alert: look more often (up to twice as often); calm: half as often.
    ws.interval = lambda: studio.settings.workspace.tick_s * (1.5 - feel.dials["alertness"])
    ws.active = lambda: studio.settings.workspace.enabled
    ws.events_center, ws.affect, ws.reactions, ws.feel, ws.memory = events, affect, reactions, feel, memory
    ws.people, ws.calibration, ws.habits = people, calibration, habits
    ws.concepts, ws.tone = concepts, tone

    def heard(samples, text: str) -> dict | None:
        """The listen route calls this with each utterance (workspace.tone): a reading against the user's usual."""
        s = studio.settings.workspace
        if not (s.enabled and s.tone):
            return None
        reading = tone.hear(samples, text)
        if reading is None:
            return None
        e = reading["energy"]
        if e > 0:
            affect.appraise("surprise", min(1.0, e), cause=f"the user sounds {reading['words']}")
        if abs(e) >= STRONG:
            ws.inject(Proposal("senses", "tone", f"the user sounds {reading['words']}", 0.5 + 0.4 * abs(e),
                               key="tone:user", data=reading))
        return reading
    ws.heard = heard

    def concept_words() -> str:
        if not studio.settings.workspace.concepts:
            return ""
        current = concepts.current(affect.levels)
        return current["name"] if current else ""
    ws.concept_words = concept_words

    def reflex(e) -> None:
        """Something seen by the camera skips the queue: it takes part in a tick that comes at once (W8)."""
        s = studio.settings.workspace
        if not (s.enabled and s.reflexes) or e.kind != "sense" or not str(e.subject).startswith("pc.camera."):
            return
        ws.inject(Proposal("senses", "reflex", f"seen: {e.text}"[:200], 0.95, key=f"reflex:{e.text[:60]}",
                           cites=(getattr(e, "id", None),) if getattr(e, "id", None) else (), ts=e.ts))
    ws.reflex = reflex
    story = {"since": time.time() - 86400}
    memory.stage = lambda: [w["content"] for w in ws.working_memory()]

    def chance(key: str, kind: str) -> float:
        try:
            return mind.timing.chance(key, kind)
        except Exception:
            return 0.5

    thinking = Thinking(ws, mind.journal, reactions, lambda: feel.dials, chance=chance)
    holder_ws["thinking"] = ws.thinking = thinking
    # The mind's hooks read the setting at each call: off, it is exactly the mind it was.
    mind.env.stage = lambda: thinking.stage() if ws.active() else []
    mind.env.aware = lambda: thinking.aware() if ws.active() else []
    mind.env.gate = lambda key, item: thinking.gate(key, item) if ws.active() else ""
    mind.env.on_thought = lambda thought, focus: thinking.on_thought(thought, focus) if ws.active() else None

    def moment_key(context: str = "") -> str:
        m = moment()
        if m is not None and not context:
            return m.key
        return f"{context or 'away'}|{daypart(time.localtime().tm_hour)}"

    def on_bus(kind, payload: dict) -> None:
        if not ws.active():
            return
        if kind is EventType.MIND_REMARK:
            rk = str(payload.get("remark_kind", "") or "tell")
            key = moment_key(str(payload.get("moment", "")))
            try:
                chance = mind.timing.chance(key, rk)
            except Exception:
                chance = 0.5
            reactions.acted(str(payload.get("id", "")), f"remark:{rk}", 2 * chance - 1, key,
                            ("timing", "content"), str(payload.get("text", "")))
        elif kind is EventType.RECALL:
            ids = [str(i.get("node_id", ""))[4:] for i in payload.get("items", [])
                   if str(i.get("node_id", "")).startswith("mem:")]
            if ids:
                memory._submit(lambda: memory.used(ids))
        elif kind is EventType.CHAT_START and not payload.get("scheduled"):
            r = reactions.from_words(str(payload.get("question", "")))
            if r is not None and r.reward < -0.3 and r.target in ("content", "action"):
                habits.corrected()
            habits.started(str(payload.get("question", "")))
        elif kind is EventType.CHAT_DONE and payload.get("text"):
            promoted = habits.finished()
            if promoted is not None:
                habits_center.new.append(promoted)
            act = f"answer-{time.time():.0f}"
            p = affect.confidence_for("answer")
            reactions.acted(act, "answer", 2 * p - 1, moment_key(), ("content",), str(payload.get("text", "")))
            calibration.predict(act, "answer", p)
        elif kind is EventType.TOOL_CALL and payload.get("call_id"):
            name = str(payload.get("name", ""))
            t = (getattr(mind, "self_model", {}) or {}).get("tools", {}).get(name) or {}
            uses, fails = int(t.get("uses", 0)), int(t.get("failures", 0))
            calibration.predict(f"tool-{payload['call_id']}", f"tool:{name}", (uses - fails + 4) / (uses + 5))
            habits.called(name, payload.get("arguments") or {})
        elif kind is EventType.SLEEP_STATUS and payload.get("state") == "finished":
            now = time.time()
            text = chapter(mind.journal, mind.env.ledger.summary(days=(now - story["since"]) / 86400)
                           if mind.env.ledger is not None else {}, list(reactions.marks), story["since"], now)
            story["since"] = now
            try:
                concepts.fit()
            except Exception:
                log.exception("fitting emotion concepts failed")
            if mind.env.remember is not None:
                try:
                    mind.env.remember(text, ["workspace:life-story"])
                except Exception:
                    pass
            thinking._add("chapter", text)
        if kind is EventType.TOOL_RESULT and payload.get("call_id"):
            calibration.outcome(f"tool-{payload['call_id']}", bool(payload.get("ok")))
            habits.result(bool(payload.get("ok")))
        if kind is EventType.TOOL_RESULT and payload.get("ok") and payload.get("name") not in READ_ONLY_TOOLS:
            name = str(payload.get("name", ""))
            reactions.acted(f"action-{name}-{time.time():.0f}", f"action:{name}",
                            2 * affect.confidence_for(f"action:{name}") - 1, moment_key(), ("action", "content"),
                            str(payload.get("summary", "")))

    def on_ledger(signal: str, info: dict) -> None:
        if ws.active():
            reactions.from_ledger(signal)
            if signal in ("action_reverted", "action_failed"):
                habits.corrected()

    ws.on_bus, ws.on_ledger = on_bus, on_ledger
    return ws


def _cached(fn, seconds: float):
    box = {"at": -1e18, "v": 0.0}

    def get():
        now = time.monotonic()
        if now - box["at"] >= seconds:
            box["v"], box["at"] = fn(), now
        return box["v"]
    return get


def start(studio) -> None:
    """Runs always and ticks only while workspace.enabled is on, so the setting works without a restart."""
    ws = getattr(studio, "workspace", None)
    if ws is None:
        return
    if ws.events_center.on_event not in studio.mind.journal.listeners:
        studio.mind.journal.listeners.append(ws.events_center.on_event)
        studio.mind.journal.listeners.append(ws.reflex)
        camera = getattr(studio.mind, "camera", None)
        if camera is not None:
            def pace() -> float:
                s = studio.settings.workspace
                return 1.5 - ws.feel.dials["alertness"] if s.enabled and s.reflexes else 1.0
            camera.pace = pace
        studio.bus.listen(ws.on_bus)
        ledger = getattr(studio.mind.env, "ledger", None)
        if ledger is not None:
            ledger.listeners.append(ws.on_ledger)
    from ..engine import recall as recall_module

    def primer(question: str) -> list[str]:
        s = studio.settings.workspace
        return ws.memory.fitting(question) if s.enabled and s.priming else []
    recall_module.PRIMER = primer
    from ..engine import routines as routines_module

    def routine(question: str):
        s = studio.settings.workspace
        return ws.habits.routine_for(question) if s.enabled and s.habits else None
    routines_module.ROUTINES = routine
    ws.start()


def stop(studio) -> None:
    ws = getattr(studio, "workspace", None)
    if ws is None:
        return
    ws.stop()
    for listener in (ws.events_center.on_event, ws.reflex):
        try:
            studio.mind.journal.listeners.remove(listener)
        except ValueError:
            pass
    camera = getattr(studio.mind, "camera", None)
    if camera is not None:
        camera.pace = None
    ws.concepts.save()
    ws.tone.save()
    for c in ws.centers:
        tallies = getattr(c, "tallies", None)
        if tallies is not None:
            tallies.save()
    ws.affect.save()
    ws.reactions.save()
    ws.people.save()
    ws.calibration.save()
    ws.memory.close()
    from ..engine import recall as recall_module
    from ..engine import routines as routines_module
    recall_module.PRIMER = None
    routines_module.ROUTINES = None
    ws.habits.save()


def note(studio) -> str:
    """The awareness note for a chat answer, or "" when the workspace or the note is off."""
    ws = getattr(studio, "workspace", None)
    s = studio.settings.workspace
    if ws is None or not (s.enabled and s.awareness_note):
        return ""
    try:
        return awareness_note(ws)
    except Exception:
        log.exception("awareness note failed")
        return ""
