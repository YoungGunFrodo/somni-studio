"""Somni's senses (docs/senses-design.md): every source that tells it about the world without being asked,
described one way, so a new device needs no new behaviour code.

Code builds the senses; the mind decides what they mean. A sense reports only what its source states:
its name, what it is plugged into, the room Home Assistant gives it, its current reading, and changes.
Where a sense is when nothing reports it, what it looks at, whose it is: the user says, or Somni asks,
and that is a memory (recalled with the sense by its name).

Phase 1: the registry, a PC provider (the webcam named in settings) and a Home Assistant provider
(every entity whose domain is a sense), change percepts with Somni's own commands marked, and the
"Your senses" block of the thinking prompt.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

# Home Assistant domains that are senses, and what kind of signal each one is.
HA_DOMAINS = {"light": "light", "switch": "switch", "person": "presence", "device_tracker": "presence",
              "climate": "climate", "media_player": "media", "camera": "camera", "lock": "lock", "cover": "cover",
              "fan": "fan", "binary_sensor": "sensor", "sensor": "sensor", "event": "sensor"}
# What a binary or plain sensor senses, from its device class or its name.
SENSOR_KINDS = (("motion", ("motion", "presence", "occupancy", "person", "people")),
                ("door", ("door", "window", "opening", "garage", "contact")),
                ("temperature", ("temperature", "°c", "°f")), ("humidity", ("humidity",)),
                ("light-level", ("illuminance", "lux", " lx")), ("power", ("power", "energy")),
                ("smoke", ("smoke", "gas", "carbon", "co2")), ("water", ("leak", "moisture", "water")))
NOT_A_READING = {"unavailable", "unknown", ""}
OWN_COMMAND_S = 90            # a change this soon after Somni's own command to that device is Somni's doing
CONTROL_TOOLS = {"home_control", "home_assist", "google_command"}
MAX_PERCEPTS = 8              # per poll; more are summed up in one line (a busy home must not flood the journal)
RECENT_S = 1800               # a sense that changed this recently is shown even when unrelated to the focus
SHOWN = 8                     # lines of senses in a thought; the rest are counted by kind

FLAP_WINDOW_S = 600           # a sense changing FLAP_CHANGES times in this window is worth a look
FLAP_CHANGES = 4
RULE_FLOOR_S = 86400          # a standing condition (a door open at night) is reported once a day at most
NIGHT = (23, 6)               # hours a door opening is a security matter

# The priority ladder (jarvis-aio's constitution): how much a percept of each kind matters, multiplying its
# attention. Safety > security > property > household > convenience.
PRIORITY = {"safety": 2.0, "security": 1.5, "property": 1.2, "household": 1.0, "convenience": 0.8}
KIND_PRIORITY = {"smoke": "safety", "water": "safety", "door": "security", "lock": "security", "camera": "security",
                 "motion": "household", "presence": "household", "power": "property", "temperature": "property",
                 "climate": "property", "light": "household", "switch": "household", "media": "convenience",
                 "fan": "convenience", "cover": "household", "humidity": "property", "light-level": "convenience"}

# General knowledge about each kind of sense, the way IoT-LLM gives a model domain knowledge (research,
# 2026-11-23). About the kind, never about this home: not whose desk a camera sees, nor which room it is in.
KIND_NOTES = {
    "camera": "shows only what is in its view; movement means something in view changed, not who it was; a "
              "face match is a comparison of numbers and can be wrong.",
    "motion": "reports movement in its area (people, pets, sometimes sunlight), not who.",
    "door": "reports open or closed, not who opened it.",
    "presence": "a person's phone or tracker: home or away, which can lag or be wrong when the phone is elsewhere.",
    "light": "its state is what it was set to, by a person, a schedule or Somni; it says nothing about the room "
             "being lit by daylight. \"unavailable\" means Home Assistant cannot reach it, not that it is off.",
    "switch": "on or off as last set; what it powers is not reported.",
    "media": "what a speaker or screen is doing; playing does not mean anyone is listening.",
    "climate": "the thermostat's setting and the temperature it measures where it is.",
    "temperature": "the temperature where the sensor is.",
    "power": "how much power a device or circuit draws right now.",
}


@dataclass
class Sense:
    id: str
    kind: str
    name: str
    source: str                                   # "this PC", "Home Assistant"
    reported: list = field(default_factory=list)  # facts its source states ("plugged into this PC")
    room: str = ""                                # the room its source reports, if any
    state: str = ""                               # the latest reading, in words
    since: float = 0.0                            # when the reading last changed
    privacy: str = "numbers"                      # the most it may keep: numbers | words | identity

    def where(self) -> str:
        if self.room:
            return f"room: {self.room}"
        return "room: not reported"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def _sensor_kind(entity: str, row: dict) -> str | None:
    text = f"{entity} {row.get('name', '')} {row.get('device_class', '')} {row.get('unit_of_measurement', '')}".lower()
    for kind, words in SENSOR_KINDS:
        if any(w in text for w in words):
            return kind
    return None


def ha_reading(kind: str, row: dict) -> str:
    """A Home Assistant state in plain words."""
    state = str(row.get("state", ""))
    if state in NOT_A_READING:
        return state or "unknown"
    if kind == "light" and state == "on":
        parts = ["on"]
        if row.get("scene"):
            parts.append(f"scene {row['scene']}")
        elif row.get("color"):
            parts.append(str(row["color"]))
        if isinstance(row.get("brightness"), (int, float)):
            parts.append(f"{round(row['brightness'] / 2.55)}%")
        return ", ".join(parts)
    if kind == "door":
        return {"on": "open", "off": "closed"}.get(state, state)
    if kind in ("motion", "smoke", "water"):
        return {"on": "detected", "off": "clear"}.get(state, state)
    if kind == "presence":
        return {"home": "home", "not_home": "away"}.get(state, state)
    unit = row.get("unit_of_measurement")
    out = f"{state} {unit}" if unit else state
    if row.get("media_title"):
        out += f", playing {row['media_title']}"
    if row.get("current_temperature") is not None:
        out += f", {row['current_temperature']}°"
    return out


def ha_senses(rows: list[dict]) -> list[Sense]:
    """The senses among Home Assistant's entities. A sensor named after a device ("Office light Power") is a
    detail of that device, not a sense of its own; entities of other domains ("Office light Effect speed", a
    number) are not senses at all."""
    found = []
    for r in rows:
        entity = str(r.get("entity_id", ""))
        domain = entity.split(".", 1)[0]
        kind = HA_DOMAINS.get(domain)
        if kind is None:
            continue
        if kind == "sensor":
            kind = _sensor_kind(entity, r)
            if kind is None:
                continue
        found.append((entity, kind, r))
    devices = {str(r.get("name") or "").lower() for e, k, r in found if e.split(".", 1)[0] in
               ("light", "switch", "media_player", "climate", "fan", "cover", "lock", "camera")} - {""}
    out = []
    for entity, kind, r in found:
        name = str(r.get("name") or entity)
        low = name.lower()
        # Only a sensor can be a detail of a device ("Office light 2" is a light of its own, not a detail).
        detail = any(low.startswith(d + " ") for d in devices)
        if entity.split(".", 1)[0] in ("sensor", "binary_sensor", "event") and detail:
            continue
        reported = ["in Home Assistant"]
        out.append(Sense(f"ha.{entity}", kind, name, "Home Assistant", reported, room=str(r.get("room") or ""),
                         state=ha_reading(kind, r), privacy="identity" if kind == "camera" else "numbers"))
    return out


# Kinds whose changes are events worth seeing at once (pushed by integrations/ha_events.py). Readings that drift all
# the time (power, temperature, humidity, light level) wait for the minute-by-minute read, or every few seconds of a
# power meter would become a read.
PUSHED_KINDS = {"light", "switch", "presence", "climate", "media", "camera", "lock", "cover", "fan",
                "motion", "door", "smoke", "water"}


def worth_pushing(entity: str, new: dict, old: dict | None) -> bool:
    """A Home Assistant state change the mind should read now: a pushed kind whose state changed (for lights also
    the brightness, colour or scene, which the senses read)."""
    kind = HA_DOMAINS.get(entity.split(".", 1)[0])
    attrs = new.get("attributes") or {}
    if kind == "sensor":
        kind = _sensor_kind(entity, {"name": attrs.get("friendly_name", ""),
                                     "device_class": attrs.get("device_class", ""),
                                     "unit_of_measurement": attrs.get("unit_of_measurement", "")})
    if kind not in PUSHED_KINDS:
        return False
    if old is None or old.get("state") != new.get("state"):
        return True
    if kind == "light":
        before = old.get("attributes") or {}
        return any(before.get(k) != attrs.get(k) for k in ("brightness", "effect", "rgb_color", "color_temp_kelvin"))
    return False


def change_text(sense: Sense, before: str) -> str:
    now = sense.state
    if sense.kind in ("light", "switch", "fan") and before.split(",")[0] != now.split(",")[0]:
        return f"{sense.name} turned {now.split(',')[0]}" + (f" ({now})" if "," in now else "")
    if sense.kind == "door":
        return f"{sense.name} {'opened' if now == 'open' else 'closed' if now == 'closed' else now}"
    if sense.kind == "motion" and now == "detected":
        return f"{sense.name}: motion detected"
    if sense.kind == "presence":
        return f"{sense.name} {'came home' if now == 'home' else 'left' if now == 'away' else 'is ' + now}"
    return f"{sense.name}: {now} (was {before})"


class Senses:
    """The registry. Providers update it; changes come back as percepts (sense, text) for the journal."""

    def __init__(self, clock=time.time) -> None:
        self.clock = clock
        self._senses: dict[str, Sense] = {}
        self._commands: list[tuple[float, str]] = []      # (when, what Somni's command said)
        self._ha_seen = False
        self._changed: dict[str, list[float]] = {}         # sense id -> when it changed lately
        self._flagged: dict[str, float] = {}               # rule or flap key -> when last reported
        self._lock = threading.Lock()

    # ------------------------------------------------------------ providers
    def update_pc(self, webcam: str, camera_state: str) -> None:
        """This PC: the webcam named in settings (later every camera and microphone Windows lists)."""
        with self._lock:
            for sid in [s for s in self._senses if s.startswith("pc.camera.")]:
                if not webcam or sid != f"pc.camera.{slug(webcam)}":
                    del self._senses[sid]
            if webcam:
                sid = f"pc.camera.{slug(webcam)}"
                s = self._senses.get(sid) or Sense(sid, "camera", webcam, "this PC", ["plugged into this PC"],
                                                   privacy="numbers")
                if camera_state and camera_state != s.state:
                    s.state, s.since = camera_state, self.clock()
                self._senses[sid] = s

    def camera_percept(self, webcam: str, what: str) -> tuple[Sense, str] | None:
        """A change the camera itself noticed (camera.py: movement after stillness)."""
        if not webcam:
            return None
        self.update_pc(webcam, "movement")
        with self._lock:
            return self._senses[f"pc.camera.{slug(webcam)}"], what

    def pc_percept(self, kind: str, name: str, state: str, what: str) -> tuple[Sense, str] | None:
        """Another sense on this PC (the microphone: hearing.py), its reading, and a change it noticed."""
        if not name:
            return None
        sid = f"pc.{kind}.{slug(name)}"
        with self._lock:
            s = self._senses.get(sid) or Sense(sid, kind, name, "this PC", ["plugged into this PC"], privacy="words")
            if state and state != s.state:
                s.state, s.since = state, self.clock()
            self._senses[sid] = s
            return s, what

    def update_ha(self, rows: list[dict]) -> list[tuple[Sense, str]]:
        """Home Assistant's states. The first reading is the baseline (a restart is not news)."""
        now = self.clock()
        fresh = {s.id: s for s in ha_senses(rows)}
        changes = []
        with self._lock:
            for sid in [s for s in self._senses if s.startswith("ha.") and s not in fresh]:
                del self._senses[sid]
            for sid, s in fresh.items():
                old = self._senses.get(sid)
                if old is None:
                    s.since = now
                elif old.state != s.state:
                    s.since = now
                    if self._ha_seen and s.state not in NOT_A_READING and old.state not in NOT_A_READING:
                        changes.append((s, self._mark_own(s, change_text(s, old.state))))
                        changes += self._noticed(s, now)
                else:
                    s.since = old.since
                self._senses[sid] = s
            self._ha_seen = True
        if len(changes) > MAX_PERCEPTS:
            rest = changes[MAX_PERCEPTS - 1:]
            kinds = sorted({s.kind for s, _t in rest})
            changes = changes[:MAX_PERCEPTS - 1] + [(rest[0][0], f"{len(rest)} more changes ({', '.join(kinds)})")]
        return changes

    def _noticed(self, s: Sense, now: float) -> list[tuple[Sense, str]]:
        """What code notices beyond the change itself (rules detect; the mind decides what to say):
        a sense that keeps changing, and safety or security conditions, each a standing condition reported
        at most once a day."""
        out = []
        times = [t for t in self._changed.get(s.id, []) if now - t <= FLAP_WINDOW_S] + [now]
        self._changed[s.id] = times
        if len(times) >= FLAP_CHANGES and now - self._flagged.get(f"flap:{s.id}", -1e12) > FLAP_WINDOW_S:
            self._flagged[f"flap:{s.id}"] = now
            out.append((s, f"{s.name} changed {len(times)} times in the last {FLAP_WINDOW_S // 60} minutes"))
        hour = time.localtime(now).tm_hour
        rule = None
        if s.kind in ("smoke", "water") and s.state == "detected":
            rule = f"{s.name} reports {'smoke or gas' if s.kind == 'smoke' else 'water'}: a safety matter"
        elif s.kind == "door" and s.state == "open" and (hour >= NIGHT[0] or hour < NIGHT[1]):
            rule = f"{s.name} opened at night ({time.strftime('%H:%M', time.localtime(now))})"
        if rule and now - self._flagged.get(f"rule:{s.id}:{s.state}", -1e12) > RULE_FLOOR_S:
            self._flagged[f"rule:{s.id}:{s.state}"] = now
            out.append((s, rule))
        return out

    @staticmethod
    def weight(sense: Sense, text: str) -> float:
        """The priority ladder's multiplier for a percept's attention."""
        if "safety matter" in text:
            return PRIORITY["safety"]
        if "at night" in text:
            return PRIORITY["security"]
        if "(after Somni's own command)" in text:
            return 0.3                                     # Somni's own doing: hardly news
        return PRIORITY[KIND_PRIORITY.get(sense.kind, "household")]

    def note_command(self, tool: str, summary: str) -> None:
        """Somni's own command to a device, so the change it causes is not taken for news."""
        if tool in CONTROL_TOOLS and summary:
            now = self.clock()
            with self._lock:
                self._commands = [c for c in self._commands if now - c[0] <= OWN_COMMAND_S] + [(now, summary.lower())]

    def _mark_own(self, sense: Sense, text: str) -> str:
        now = self.clock()
        name = sense.name.lower()
        if any(now - t <= OWN_COMMAND_S and name in said for t, said in self._commands):
            return text + " (after Somni's own command)"
        return text

    # ------------------------------------------------------------ for the mind
    def all(self) -> list[Sense]:
        with self._lock:
            return list(self._senses.values())

    def get(self, sense_id: str) -> Sense | None:
        with self._lock:
            return self._senses.get(sense_id)

    def block(self, focus_text: str = "") -> tuple[list[str], list[str]]:
        """The "Your senses" lines of a thought, and the sense names to recall memories by. Senses related to
        the focus come first (named in it, or in the same room), then recently changed ones and this PC's;
        the rest are counted by kind, never listed one by one (a home can have hundreds)."""
        senses = self.all()
        lines = ["Your senses (what you can perceive; you run on the user's PC):"]
        if not senses:
            return lines[:1] + ["- none connected"], []
        focus = focus_text.lower()
        named = {s.id for s in senses if s.name.lower() in focus}
        rooms = {s.room.lower() for s in senses if s.id in named and s.room} | \
                {r for r in {s.room.lower() for s in senses if s.room} if r and r in focus}
        now = self.clock()

        def rank(s: Sense) -> tuple:
            return (s.id not in named, not (s.room and s.room.lower() in rooms), s.source != "this PC",
                    now - s.since > RECENT_S, s.name.lower())
        ordered = sorted(senses, key=rank)
        shown, groups = [], {}
        for s in ordered:
            related = s.id in named or (s.room and s.room.lower() in rooms) or s.source == "this PC" \
                or now - s.since <= RECENT_S
            if not related:
                continue
            key = (s.kind, s.room, s.state, s.source)
            if key in groups:
                groups[key].append(s)
            elif len(groups) < SHOWN:
                groups[key] = [s]
                shown.append(key)
        listed = {x.id for key in shown for x in groups[key]}
        for key in shown:
            members = groups[key]
            s = members[0]
            names = ", ".join(f'"{m.name}"' if m.kind == "camera" else m.name for m in members)
            facts = "; ".join(s.reported) if s.source == "this PC" else ""
            parts = [p for p in (facts, s.where(), f"now: {s.state}" + _since(s.since, now)) if p]
            lines.append(f"- {s.kind} {names}: " + "; ".join(parts))
        rest = [s for s in senses if s.id not in listed]
        if rest:
            counts: dict[str, int] = {}
            for s in rest:
                counts[s.kind] = counts.get(s.kind, 0) + 1
            lines.append(f"- {len(rest)} more: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
        kinds = list(dict.fromkeys(groups[key][0].kind for key in shown))
        notes = [f"{k}: {KIND_NOTES[k]}" for k in kinds if k in KIND_NOTES]
        if notes:
            lines.append("What such senses report in general (not about this home): " + " ".join(notes))
        recall = [x.name for key in shown for x in groups[key]]
        return lines, recall


def _since(ts: float, now: float) -> str:
    if not ts or now - ts < 120:
        return ""
    return f" (since {time.strftime('%a %H:%M', time.localtime(ts))})"
