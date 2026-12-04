"""Faces: a perception processor for camera senses (docs/senses-design.md §6), and the people it knows.

Code does what a language model cannot: find faces (YuNet), turn each into a 128-number fingerprint
(SFace), and compare fingerprints. The mind decides everything else: whether to ask who someone is, what
to remember about them, and when to bring them up. A percept says only what the comparison found.

The user's decisions (2026-11-23):
  * Unknown people still get an identity: someone seen in several looks of one visit becomes an unnamed
    person ("unnamed person 3"), so memories can gather around them and a name can be given later.
  * Several fingerprints per person, never replaced: different light, angles, glasses. A new one is added
    only after a confirmation or on a very close match, so a wrong match cannot slowly turn someone's
    references into another person's. The set is capped and kept varied (the most redundant is dropped).
  * When it is confirmed who someone is, Somni silently gathers a baseline: a few fingerprints of that
    person as they move around in view, so the first meeting already gives it several references.
  * A name is used only after several consistent matches in one visit (Frigate does the same).
Privacy: off unless mind.faces is on; frames are never written anywhere, only fingerprints are kept, in
<home>/mind/people/, listed and deletable through /api/people.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface_2021dec.onnx"
MATCH = 0.363            # SFace cosine at or above this: the same person (OpenCV's published threshold)
CLOSE = 0.55             # a very close match: a fingerprint may be added without a confirmation
DISTINCT = 0.85          # a fingerprint this similar to one already kept adds nothing new
MAX_PRINTS = 24          # per person
LOOKS_TO_NAME = 3        # consistent matches in one visit before a name (or a new unnamed person) is used
VISIT_GAP_S = 300        # no face for this long: the visit is over
SCENE_MEMORY_S = 900     # a thing or expression gone this long is news again when it comes back
GREET_AWAY_S = 1800      # a known person away this long is greeted when they come back
GREET_GAP_S = 1800       # ... and greeted at most this often
ANNOUNCE_GAP_S = 1800    # the same person "is at the camera" at most this often (every visit was too often)
MAX_VISITS = 30          # visits kept per person (when they were seen, for telling the user who is meant)
RIGHT_NOW_S = 120        # seen this recently: "right now"
BASELINE_PRINTS = 8      # gathered silently after a confirmation
BASELINE_S = 180         # for at most this long
MIN_FACE = 0.85          # detector confidence


@dataclass
class Person:
    id: str
    number: int                                   # "unnamed person 3"
    name: str = ""                                # given by the user's own words; "" until then
    prints: list = field(default_factory=list)    # fingerprints: lists of 128 floats, unit length
    confirmed: bool = False                       # the user said who this is
    created: float = 0.0
    last_seen: float = 0.0
    merged_into: str = ""
    visits: list = field(default_factory=list)    # [[from, to], ...]: when they were at the camera (newest last)
    looks: dict = field(default_factory=dict)     # what code measured of them, in words: {"top": "blue"}

    @property
    def label(self) -> str:
        return self.name or f"unnamed person {self.number}"

    def to_wire(self) -> dict:
        return {"id": self.id, "label": self.label, "name": self.name, "prints": len(self.prints),
                "confirmed": self.confirmed, "created": self.created, "last_seen": self.last_seen}


def unit(vec) -> list[float]:
    import numpy as np
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v)) or 1.0
    return [float(x) for x in v / n]


def similarity(a, b) -> float:
    import numpy as np
    return float(np.dot(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))


class People:
    """Everyone Somni has seen enough of, named or not. One JSON file; fingerprints only, never pictures."""

    def __init__(self, folder: Path, clock=time.time) -> None:
        self.path = Path(folder) / "people.json"
        self.clock = clock
        self._lock = threading.RLock()
        self._people: dict[str, Person] = {}
        if self.path.exists():
            try:
                for row in json.loads(self.path.read_text(encoding="utf-8")):
                    p = Person(**row)
                    self._people[p.id] = p
            except (OSError, ValueError, TypeError):
                log.exception("people.json could not be read; starting empty (the file is kept)")
                self.path = self.path.with_name("people.new.json")

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(p) for p in self._people.values()]), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> list[Person]:
        with self._lock:
            return [p for p in self._people.values() if not p.merged_into]

    def get(self, person_id: str) -> Person | None:
        with self._lock:
            p = self._people.get(person_id)
            while p is not None and p.merged_into:
                p = self._people.get(p.merged_into)
            return p

    def find(self, label: str) -> Person | None:
        """By label ("unnamed person 3", "Sam"), as the mind and the user say it."""
        low = label.strip().lower()
        for p in self.all():
            if low in (p.label.lower(), f"unnamed person {p.number}", f"person {p.number}"):
                return p
        return None

    def match(self, vec) -> tuple[Person | None, float]:
        """The closest person: the best of each person's fingerprints."""
        best, score = None, -1.0
        with self._lock:
            for p in self.all():
                for q in p.prints:
                    s = similarity(vec, q)
                    if s > score:
                        best, score = p, s
        return best, score

    def new(self, prints: list) -> Person:
        with self._lock:
            number = max((p.number for p in self._people.values()), default=0) + 1
            p = Person(uuid.uuid4().hex[:10], number, created=self.clock(), last_seen=self.clock())
            self._people[p.id] = p
            for v in prints:
                self._add(p, v)
            self._save()
            return p

    def add_print(self, person_id: str, vec) -> bool:
        """Keep a new fingerprint if it adds something: not a near copy of one already kept."""
        with self._lock:
            p = self.get(person_id)
            if p is None:
                return False
            added = self._add(p, vec)
            p.last_seen = self.clock()
            self._save()
            return added

    def _add(self, p: Person, vec) -> bool:
        v = unit(vec)
        if any(similarity(v, q) >= DISTINCT for q in p.prints):
            return False
        p.prints.append(v)
        if len(p.prints) > MAX_PRINTS:
            # Drop the most redundant one (closest to another), so the set stays varied.
            worst, worst_s = 0, -1.0
            for i, a in enumerate(p.prints):
                s = max(similarity(a, b) for j, b in enumerate(p.prints) if j != i)
                if s > worst_s:
                    worst, worst_s = i, s
            p.prints.pop(worst)
        return True

    def seen(self, person_id: str) -> None:
        """A matching look: extends their current visit, or starts a new one after VISIT_GAP_S."""
        with self._lock:
            p = self.get(person_id)
            if p is not None:
                now = self.clock()
                p.last_seen = now
                if p.visits and now - p.visits[-1][1] <= VISIT_GAP_S:
                    p.visits[-1][1] = now
                else:
                    p.visits = (p.visits + [[now, now]])[-MAX_VISITS:]
                self._save()

    def note_looks(self, person_id: str, seen: dict) -> None:
        """What they are doing right now (expression, what they hold), with when; the top they wear today too.
        Hair is kept from the first meeting unless it was not seen then."""
        moment = {k: seen[k] for k in ("expression", "with", "wearing", "top") if seen.get(k)}
        with self._lock:
            p = self.get(person_id)
            if p is None:
                return
            looks = dict(p.looks)
            looks.update({"now": moment, "now_at": self.clock()})
            if seen.get("hair") and not looks.get("hair"):
                looks["hair"] = seen["hair"]
            p.looks = looks
            self._save()

    def looks_now(self, person_id: str) -> dict:
        """Their looks, with this moment's details if they were seen just now."""
        p = self.get(person_id)
        if p is None:
            return {}
        out = {k: v for k, v in p.looks.items() if k in ("top", "hair")}
        if p.looks.get("now") and self.clock() - p.looks.get("now_at", 0) <= RIGHT_NOW_S:
            out.update(p.looks["now"])
            out["right_now"] = True
        return out

    def set_looks(self, person_id: str, looks: dict, by_user: bool = False) -> None:
        with self._lock:
            p = self.get(person_id)
            if p is not None:
                new = {k: v for k, v in looks.items() if v}
                p.looks = {**p.looks, **new}
                if by_user:
                    p.looks["told"] = sorted(set(p.looks.get("told", [])) | set(new))
                self._save()

    def as_known(self, person_id: str, seen: dict) -> dict:
        """A new measurement with what the user said put back: told hair stays black, whatever the light says."""
        p = self.get(person_id)
        if p is None:
            return seen
        told = {k: p.looks[k] for k in p.looks.get("told", []) if p.looks.get(k)}
        stable = {k: p.looks[k] for k in ("hair",) if p.looks.get(k)}
        return {**seen, **stable, **told}

    def describe(self, person_id: str, where: str = "the camera") -> str:
        """When and where they were seen, so a question about them makes sense: "at the camera right now", or
        "first seen Monday 11:49, last today 12:08, on 4 visits"."""
        p = self.get(person_id)
        if p is None:
            return ""
        now = self.clock()
        wearing = looks_phrase(self.looks_now(person_id))
        if p.last_seen and now - p.last_seen <= RIGHT_NOW_S:
            return f"at {where} right now{wearing}"

        def when(ts: float) -> str:
            same_day = time.strftime("%Y-%m-%d", time.localtime(ts)) == time.strftime("%Y-%m-%d", time.localtime(now))
            return time.strftime("today at %H:%M" if same_day else "%A at %H:%M", time.localtime(ts))
        visits = len(p.visits) or 1
        first = when(p.created or p.last_seen)
        last = when(p.last_seen or p.created)
        return f"seen at {where}: first {first}, last {last}, {visits} visit{'s' if visits > 1 else ''}{wearing}"

    def name(self, person_id: str, name: str) -> Person | None:
        name = " ".join(str(name).split())[:60]
        with self._lock:
            p = self.get(person_id)
            if p is None or not name:
                return None
            p.name, p.confirmed = name, True
            self._save()
            return p

    def merge(self, keep_id: str, gone_id: str) -> Person | None:
        """Two groups that are one person: the fingerprints move over, the other entry points to it."""
        with self._lock:
            keep, gone = self.get(keep_id), self.get(gone_id)
            if keep is None or gone is None or keep.id == gone.id:
                return None
            for v in gone.prints:
                self._add(keep, v)
            keep.confirmed = keep.confirmed or gone.confirmed
            keep.name = keep.name or gone.name
            gone.prints, gone.merged_into = [], keep.id
            self._save()
            return keep

    def delete(self, person_id: str) -> bool:
        """Forget someone, with every entry merged into them (they were the same person)."""
        with self._lock:
            p = self._people.pop(person_id, None)
            gone = {person_id}
            while True:
                more = [i for i, o in self._people.items() if o.merged_into in gone]
                if not more:
                    break
                for i in more:
                    gone.add(i)
                    del self._people[i]
            self._save()
            return p is not None


def colour_word(pixels) -> str | None:
    """The main colour of an area (BGR pixels, N x 3) as a word: "blue", "dark green", "white"..."""
    import numpy as np
    px = np.asarray(pixels, dtype=np.uint8).reshape(-1, 3)
    if len(px) < 200:
        return None
    import cv2
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    h, s, v = np.median(hsv[:, 0]), np.median(hsv[:, 1]), np.median(hsv[:, 2])
    if v < 50:
        return "black"
    if s < 45:
        return "white" if v > 185 else "grey"
    for top, name in ((8, "red"), (20, "orange"), (33, "yellow"), (85, "green"), (100, "teal"), (130, "blue"),
                      (150, "purple"), (170, "pink"), (180, "red")):
        if h < top:
            return f"dark {name}" if v < 95 else name
    return None


def top_colour(frame, box) -> str | None:
    """The colour of what someone wears: the area under their face (x, y, w, h), in the same frame."""
    x, y, w, h = (int(round(float(b))) for b in box[:4])
    fh, fw = frame.shape[:2]
    y0, y1 = min(fh, y + int(1.3 * h)), min(fh, y + int(2.6 * h))
    x0, x1 = max(0, x - int(0.2 * w)), min(fw, x + int(1.2 * w))
    if y1 - y0 < 15 or x1 - x0 < 15:
        return None                              # the face fills the picture: nothing below it to see
    return colour_word(frame[y0:y1, x0:x1])


def looks_phrase(looks: dict) -> str:
    """", with brown hair, in a blue top, smiling, with a cup": what code measured, as words."""
    if not looks:
        return ""
    parts = []
    if looks.get("hair"):
        parts.append(f"with {looks['hair']} hair")
    if looks.get("top"):
        parts.append(f"in a {looks['top']} top")
    expression = {"happy": "smiling", "surprised": "looking surprised", "sad": "looking a little down",
                  "angry": "looking cross", "fearful": "looking startled", "disgusted": "frowning"}.get(
        looks.get("expression", ""))
    if expression:
        parts.append(expression)
    if looks.get("wearing"):
        parts.append("wearing " + " and ".join(looks["wearing"]))
    if looks.get("with"):
        parts.append("with " + " and ".join(looks["with"]))
    return ", " + ", ".join(parts) if parts else ""


class FaceEngine:
    """YuNet + SFace through OpenCV, on the CPU (measured: 6 ms to find faces in 640x480, 7 ms a print)."""

    def __init__(self, models: Path) -> None:
        self.models = Path(models)
        self._det = self._rec = None
        self._lock = threading.Lock()
        self.last_boxes: list = []               # where each face of the last frame was (x, y, w, h)
        self._rows: list = []
        self._crops: list = []
        from .vision import Vision
        self.vision = Vision(self.models.parent / "vision")

    def available(self) -> bool:
        try:
            import cv2  # noqa: F401
        except ImportError:
            return False
        return (self.models / DETECTOR).exists() and (self.models / RECOGNIZER).exists()

    def fingerprints(self, frame) -> list[list[float]]:
        """One fingerprint per clear face in a BGR frame (numpy, H x W x 3)."""
        import cv2
        with self._lock:
            h, w = frame.shape[:2]
            if self._det is None:
                self._det = cv2.FaceDetectorYN.create(str(self.models / DETECTOR), "", (w, h), MIN_FACE)
                self._rec = cv2.FaceRecognizerSF.create(str(self.models / RECOGNIZER), "")
            self._det.setInputSize((w, h))
            _n, faces = self._det.detect(frame)
            out, self._rows, self._crops = [], [], []
            for row in faces if faces is not None else []:
                crop = self._rec.alignCrop(frame, row)
                out.append(unit(self._rec.feature(crop)))
                self._rows.append(row)
                self._crops.append(crop)
            self.last_boxes = [list(map(float, row[:4])) for row in self._rows]
            return out

    def details(self, frame) -> list[dict]:
        """What code can tell about each face of the last fingerprints() call (vision.py), in words."""
        if not self._rows:
            return []
        try:
            mask = self.vision.person_mask(frame)
            objects = self.vision.objects(frame)
            return [self.vision.describe(frame, row, crop, mask, objects) for row, crop in zip(self._rows, self._crops,
                                                                                            strict=False)]
        except Exception:
            log.exception("seeing details failed")
            return [{} for _ in self._rows]


class FaceWatch:
    """Looks at camera frames during a visit, says what the comparison found, and gathers fingerprints."""

    def __init__(self, engine, people: People, enabled: Callable[[], bool], clock=time.time,
                 on_percept: Callable[[str], None] | None = None,
                 on_greet: Callable[[Person, dict, str], None] | None = None) -> None:
        self.engine, self.people, self.enabled, self.clock = engine, people, enabled, clock
        self.on_percept, self.on_greet = on_percept, on_greet
        self._away: dict[str, float] = {}             # person id -> how long they had been gone, this visit
        self._scene: dict[str, float] = {}            # what was in the scene lately -> when last seen there
        self._greeted_at: dict[str, float] = {}       # since Somni started (empty: the first sight is a greeting)
        self._visit_at = 0.0
        self._counts: dict[str, int] = {}             # person id -> matching looks this visit
        self._announced: set[str] = set()
        self._unknown: list[list] = []                # per face not matched yet this visit: its prints
        self._baseline: dict | None = None            # {"person": id, "until": ts, "left": n}
        self._matched_at: dict[str, float] = {}       # person id -> last matching look
        self._tops: dict[int, list] = {}              # an unknown face's group -> colours of what they wore
        self._said_at: dict[str, float] = {}          # person id -> when last said to be at the camera

    # ------------------------------------------------------------ the mind's and the user's side
    def confirm(self, person_id: str, name: str) -> Person | None:
        """Who someone is, from the user's own words: name them, and gather a baseline silently."""
        p = self.people.name(person_id, name)
        if p is not None:
            self._baseline = {"person": p.id, "until": self.clock() + BASELINE_S, "left": BASELINE_PRINTS}
        return p

    def wants_looks(self) -> bool:
        """Look again soon: while a face in this visit is not settled yet (an unknown, or a match seen fewer
        than LOOKS_TO_NAME times), or while a baseline is being gathered. Once everyone in view is settled it
        goes back to the presence check's pace, so the webcam is not opened every few seconds while the user
        sits at the PC."""
        if not self.enabled():
            return False
        if self._baseline and self.clock() < self._baseline["until"] and self._baseline["left"] > 0:
            return True
        unsettled = bool(self._unknown) or any(n < LOOKS_TO_NAME for n in self._counts.values())
        return unsettled and self.clock() - self._visit_at < 60

    def glance(self, frame) -> str:
        """The mind looking closer on purpose (camera_look): who is in view right now, as the comparison finds
        it. Nobody is created, named or given a fingerprint here; the visit's own looks do that."""
        if frame is None:
            return "the camera gave no picture (busy or unplugged)"
        prints = self.engine.fingerprints(frame)
        del frame
        if not prints:
            return "no face in view"
        parts = []
        for v in prints:
            person, score = self.people.match(v)
            if person is not None and score >= MATCH:
                parts.append(f"{person.label} (closest {score:.2f}, a match)")
            else:
                parts.append("someone not known" + (f" (closest {person.label}, {score:.2f}: not a match)"
                                                    if person is not None else ""))
        return f"{len(prints)} face{'s' if len(prints) > 1 else ''} in view: " + "; ".join(parts)

    def names_in(self, frame) -> list[str]:
        """Who in this very picture is someone it knows and has a name for (the scene model names them, so the
        sentence and the face agree on the same frame). Nothing is created, named or fingerprinted here."""
        if frame is None or not self.enabled():
            return []
        out = []
        for v in self.engine.fingerprints(frame):
            person, score = self.people.match(v)
            if person is not None and score >= MATCH and person.confirmed and person.label not in out:
                out.append(person.label)
        return out

    # ------------------------------------------------------------ one look
    def look(self, frame) -> list[str]:
        if not self.enabled() or frame is None:
            return []
        now = self.clock()
        prints = self.engine.fingerprints(frame)
        details = []
        if hasattr(self.engine, "details"):
            details = self.engine.details(frame)
        else:
            for b in list(getattr(self.engine, "last_boxes", []) or [])[:len(prints)]:
                try:
                    details.append({"top": top_colour(frame, b)})
                except Exception:
                    details.append({})
        details = [{k: v for k, v in d.items() if v} for d in details] + [{}] * (len(prints) - len(details))
        del frame                                         # the picture is gone; words and numbers only from here
        if not prints:
            if now - self._visit_at > VISIT_GAP_S:
                self._end_visit()
            return []
        if now - self._visit_at > VISIT_GAP_S:
            self._end_visit()
        self._visit_at = now
        said = []
        matched = [(v, *self.people.match(v)) for v in prints]
        base = self._baseline
        if base and (now > base["until"] or base["left"] <= 0):
            self._baseline = base = None
        greet = []
        for (v, person, score), seen in zip(matched, details, strict=False):
            if person is not None and score >= MATCH:
                if self._counts.get(person.id, 0) == 0:
                    self._away[person.id] = now - (person.last_seen or 0)
                if base and person.id == base["person"] and len(prints) == 1:
                    # The confirmed person, alone in view: each distinct angle becomes a reference, as long
                    # as it follows on from the last one taken (a very close match, or like the previous
                    # look), so someone else sitting down who loosely matches is not taken for them.
                    last = base.get("last")
                    if score >= CLOSE or (last is not None and similarity(v, last) >= MATCH) or last is None:
                        base["last"] = v
                        if self.people.add_print(person.id, v):
                            base["left"] -= 1
                elif score >= CLOSE:
                    self.people.add_print(person.id, v)       # a very close match adds a reference
                self.people.seen(person.id)
                self._counts[person.id] = self._counts.get(person.id, 0) + 1
                self._matched_at[person.id] = now
                if seen:
                    self.people.note_looks(person.id, seen)
                seen = self.people.as_known(person.id, seen)
                if self._counts[person.id] >= LOOKS_TO_NAME and person.id not in self._announced:
                    self._announced.add(person.id)
                    # Measured 2026-11-23: the same unnamed person was "at the camera" every few minutes,
                    # one visit after another. Once in a while is news; the wording stays the same, so the
                    # journal's collapse rule also catches repeats.
                    reason = self._greeting(person, now)
                    if reason:
                        self._greeted_at[person.id] = self._said_at[person.id] = now
                        # Not their looks: for someone it knows, hair and clothes are how it tells people apart,
                        # not news to them (2026-11-25: "your brown hair remains consistent", "The black suits
                        # you" twice in a day). A stranger's looks stay (_stranger): they say who it was.
                        said.append(f"{person.label} arrived at the camera ({reason})")
                        greet.append((person, seen, reason))
                    elif now - self._said_at.get(person.id, -1e12) > ANNOUNCE_GAP_S:
                        self._said_at[person.id] = now
                        said.append(f"{person.label} is at the camera")
            else:
                said += self._stranger(v, seen)
        said += self._scene_changes(matched, details, now)
        if said and self.on_percept is not None:
            for text in said:
                self.on_percept(text)
        for person, seen, reason in greet:
            if self.on_greet is not None:
                try:
                    self.on_greet(person, seen, reason)
                except Exception:
                    log.exception("could not greet someone")
        return said

    def _scene_changes(self, matched, details, now: float) -> list[str]:
        """What changed in view since a while ago, plainly: someone starts smiling, a second person is there, a
        pet or a thing comes into view. Senses report; the mind decides whether it is worth a word."""
        out = []
        names = [p.label if p is not None and s >= MATCH else "someone not known" for _v, p, s in matched]
        items: list[tuple[str, str]] = []
        if len(matched) >= 2:
            items.append((f"people:{len(matched)}", f"{len(matched)} people are at the camera: " + ", ".join(names)))
        for name, seen in zip(names, details, strict=False):
            expression = {"happy": "smiling", "surprised": "looking surprised", "sad": "looking a little down",
                          "angry": "looking cross"}.get(seen.get("expression", ""))
            if expression:
                items.append((f"{name}:{expression}", f"{name} is {expression}"))
            for thing in seen.get("with", []):
                items.append((f"thing:{thing}", f"{thing} came into view at the camera, with {name}"))
        for key, text in items:
            if now - self._scene.get(key, -1e12) > SCENE_MEMORY_S:
                out.append(text)
            self._scene[key] = now
        return out

    def _greeting(self, person: Person, now: float) -> str:
        """Why to greet a known person now, or "": back after a real absence, by when they were last seen (kept across
        restarts). Not "the first sight since Somni started" any more (2026-11-30, the user: Somni said "good morning
        and welcome back to the desk" after a restart, while they had been there all along)."""
        if not person.confirmed or now - self._greeted_at.get(person.id, -1e12) < GREET_GAP_S:
            return ""
        away = self._away.get(person.id, 0)
        if away < GREET_AWAY_S:
            return ""
        if time.localtime(now - away).tm_yday != time.localtime(now).tm_yday:
            return "first time today"
        return f"back after {int(away // 60)} minutes" if away < 5400 else f"back after {round(away / 3600)} hours"

    def _stranger(self, v, seen: dict | None = None) -> list[str]:
        """A face nobody matches. Only one seen in several looks of this visit becomes an unnamed person
        (a face passing by once is not worth an identity)."""
        group = next((g for g in self._unknown if max(similarity(v, u) for u in g) >= MATCH), None)
        if group is None:
            group = []
            self._unknown.append(group)               # each stranger in view is counted on its own
        group.append(v)
        if seen:
            self._tops.setdefault(id(group), []).append(seen)
        if len(group) < LOOKS_TO_NAME:
            return []
        self._unknown.remove(group)
        looked = self._tops.pop(id(group), [])
        p = self.people.new(group)
        if looked:
            # Stable things from the looks of this first meeting (the most common answer), the moment from the last.
            stable = {}
            for key in ("top", "hair"):
                words = [d[key] for d in looked if d.get(key)]
                if words:
                    stable[key] = max(set(words), key=words.count)
            self.people.set_looks(p.id, stable)
            self.people.note_looks(p.id, looked[-1])
        self.people.seen(p.id)
        self._counts[p.id] = LOOKS_TO_NAME
        self._announced.add(p.id)
        self._said_at[p.id] = self._matched_at[p.id] = self.clock()
        return [f"a face not seen before is at the camera, seen in {LOOKS_TO_NAME} looks; kept as {p.label}"
                f"{looks_phrase(self.people.get(p.id).looks)}"]

    def in_view(self, within: float) -> list[tuple[str, bool]]:
        """Named people settled at the camera (LOOKS_TO_NAME matching looks) in the last `within` seconds:
        [(label, is the user)], for telling who is talking (speakers.py). Unnamed people are left out: an unknown
        face at the user's PC is most likely the user, not yet named (measured: the user was "unnamed person 1"
        and would have been taken for someone else)."""
        now = self.clock()
        out = []
        for pid in self._announced:
            if now - self._matched_at.get(pid, -1e12) <= within:
                p = self.people.get(pid)
                if p is not None and p.confirmed:
                    out.append((p.label, p.name.strip().lower() == "the user"))
        return out

    def _end_visit(self) -> None:
        self._counts, self._announced, self._unknown = {}, set(), []
