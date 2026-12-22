"""The critic: every judgement the code makes about a thought the model proposed, in one place (docs/plan.md, Phase 0;
docs/review-2026-11-23.md: rules scattered through the loop were hard to see as a whole and grew forever).

The model decides what to do (mind/situations.py gives it one narrow question per situation). Code checks only two
things here, and nothing else:
  * grounding: what Somni says or keeps must rest on what it perceived or was told (it never guesses what
    someone is doing, holding or feeling, never names a thing nobody saw, never claims a habit nobody showed);
  * repeats: one question once, one remark per topic, nothing written down twice.
The form of a reply (JSON, the kind allowed, real citations, tools) is checked before this, in loop.Mind.check.

Every check is in TABLE with what it stops and the replay cases (tests/replay/cases.json) that justify it. A check
that no replay case needs any more should be deleted; a new check needs a case. Each held thought's reason starts
with "critic/<name>:", so the journal counts how often each one fires (stats()).
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .journal import words

log = logging.getLogger(__name__)

REPEAT_OVERLAP = 0.55                # word overlap with a recent thought: a repeat
REPEAT_WINDOW_S = 7 * 86400
TOPIC_OVERLAP = 0.5                  # share of cited happenings a waiting message already covers
TOPIC_MEMORY_S = 86400               # a question said or answered this recently is not asked again in other words
SAME_WORDS = 0.35                    # word overlap that makes two remarks one question
GOAL_OVERLAP = 0.6                   # share of the shorter goal's words: the same goal again
GOAL_MEANING = 0.78                  # cosine (bge-small) with a goal it has: the same aim in other words
NOTE_MEMORY_S = 3600                 # a note about the same person or sense within the hour must say something new
NOTE_NEWNESS = 0.5                   # ... at least this share of its words not in the earlier one
ROUTINE_DAYS = 2                     # a routine needs sightings on this many different days
CORROBORATE_DAYS = 5                 # an observation seen again on this many different days is trusted

ENTITY_ID = re.compile(r"\b(light|switch|sensor|binary_sensor|media_player|person|scene|script|climate)\.[a-z0-9_]+\b")
ROUTINE = re.compile(r"\b(routine|usually|regularly|pattern|habit|repeated(ly)? (visit|appear)|consistent(ly)? "
                     r"(appear|return|visit))\w*", re.I)
GUESS = re.compile(r"\b(likely|probably|perhaps|possibly|maybe|might be|must be|seem(s|ed|ing)?|appears? to be|"
                   r"suggest(s|ing)?|indicat(es|ing)|(could|may) (be|mean|indicate|suggest|have)|"
                   r"i (suspect|guess|imagine))\b", re.I)
HABIT = re.compile(r"\b(just )?(as|how) you like\b|"
                   r"(?<!if )(?<!whether )(?<!would )(?<!do )\byou (like|love|enjoy|prefer)\b|"
                   r"\byour (usual|favou?rite)\b|\bas (usual|always)\b|\byou always\b", re.I)
# ... and about what someone looked like or did before, said from one camera look (2026-11-23 replay: "a familiar
# choice", "a new style", "the blue top again"): it has no record of that unless a happening or a memory says so.
HISTORY = re.compile(r"\bfamiliar\b|\bagain\b|\blast time\b|\bas before\b|"
                     r"\b(new|fresh) (colou?r|look|style|top|choice)\b|\bnew style\b|\bsame as\b", re.I)
# Things a camera could name (COCO, mind/vision.py), and what is inside them, which no camera here can tell.
THINGS = ("bicycle", "car", "motorcycle", "bus", "train", "truck", "boat", "bench", "bird", "cat", "dog", "horse",
          "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "ball", "kite",
          "skateboard", "surfboard", "racket", "bottle", "wine glass", "cup", "mug", "fork", "knife", "spoon", "bowl",
          "banana", "apple", "sandwich", "orange", "pizza", "donut", "cake", "couch", "plant", "bed", "laptop",
          "remote", "phone", "book", "clock", "vase", "scissors", "teddy bear", "toothbrush", "coffee", "tea",
          "drink", "beer", "juice", "snack", "meal", "food", "headphones", "glasses", "hat")
THING = re.compile(r"\b(" + "|".join(re.escape(t) for t in THINGS) + r")s?\b", re.I)
COLOURS = ("black", "white", "grey", "gray", "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown",
           "blond", "blonde", "teal", "magenta", "navy", "beige", "cream")
COLOUR = re.compile(r"\b(" + "|".join(COLOURS) + r")\b", re.I)
SAID = ("tell", "ask", "propose")
DISLIKED_S = 86400                   # a topic the user pushed back on is held for a day
PERSON = re.compile(r"\b(the user|user's|user|sir|they|their|unnamed person \d+|someone|person|people)\b", re.I)
THIRD = re.compile(r"\bthe user\b|^\W*sir (is|has|was|seems|looks|appears)\b|\bsir'?s\b", re.I)
RESTATES = 0.5                       # share of a scene remark's words already in what its senses show
KNOWN_SHARE = 0.5                    # share of a question's words a memory has: it already knows the answer
PLAIN = {"sir", "you", "you're", "your", "currently", "now", "still", "just", "the", "are", "is", "a", "an", "and",
         "of", "in", "on", "at", "to", "with", "it", "it's", "i", "see", "there", "here"}
# Holds for saying what it did not perceive: the model gets one more try with the reason (loop.Mind._one).
SECOND_LOOK = tuple(f"critic/{n}:" for n in ("guessing", "unseen_things", "habits", "device_ids", "third_person"))


@dataclass
class Proposal:
    """One thought the model proposed, after the form checks."""
    kind: str
    text: str
    cites: list
    situation: str = ""
    seen: str = ""                       # everything the workspace showed it, as text (what it perceived or knows)
    live: bool = False                   # about a sense's happening of the last minutes
    sensed: bool = False                 # cites a sense's happening at all


@dataclass
class Verdict:
    status: str                          # kept | repeat | invalid
    reason: str = ""
    check: str = ""


@dataclass
class Check:
    name: str
    kinds: tuple
    status: str                          # what a hold becomes: "repeat" (said or written before) or "invalid"
    stops: str                           # what it stops, in plain words
    cases: tuple                         # replay cases that need it
    fn: Callable = field(repr=False, default=None)


# ---------------------------------------------------------------- grounding
def device_ids(mind, p: Proposal) -> str:
    return "uses device ids; say it in plain words" if ENTITY_ID.search(p.text) else ""


def guessing(mind, p: Proposal) -> str:
    """Said about what its senses show, or kept from them: no guessing (the user, 2026-11-23: "not sure why it thought
    i had a suitcase"; "you're likely looking cross, perhaps checking something on your phone"), nor about what a
    person feels or needs from what they said ("asked my name three times ... may reflect a need for reassurance").
    Reasoning about devices and itself may still say "suggests" (a failure "suggests a network problem")."""
    about_someone = bool(PERSON.search(p.text))
    if not p.sensed and not about_someone:
        return ""
    m = GUESS.search(p.text)
    if not m:
        return ""
    what = "what its senses showed" if p.sensed else "a person"
    return f"guesses ('{m.group(0)}') about {what}; say only what was perceived or said"


def unseen_things(mind, p: Proposal) -> str:
    """A thing or a colour named in a remark about the senses must be in what it was shown (a cup became coffee; the
    lights became "just as you like")."""
    if not p.sensed or not p.seen:
        return ""
    seen = p.seen.lower()
    for m in THING.finditer(p.text):
        t = m.group(1).lower()
        if t == "mug":
            t = "cup"
        if t not in seen and not (t == "phone" and "cell phone" in seen):
            return f"names '{m.group(0)}', which nothing it was shown reports"
    for m in COLOUR.finditer(p.text):
        c = m.group(1).lower()
        alts = {c, {"gray": "grey", "grey": "gray", "blonde": "blond", "blond": "blonde"}.get(c, c)}
        if not any(re.search(rf"\b{a}\b", seen) for a in alts):
            return f"says '{m.group(0)}', which nothing it was shown reports"
    return ""


def habits(mind, p: Proposal) -> str:
    """A claim about someone's tastes, habits or history ("just as you like", "a familiar choice", "again") needs a
    memory that says so, cited, or a happening that says it ("back after 40 minutes")."""
    taste, history = HABIT.search(p.text), HISTORY.search(p.text) if p.sensed else None
    m = taste or history
    if not m or (taste and any(c.startswith("M") for c in p.cites)):
        return ""
    cited = " ".join(e.text for e in _events(mind, p.cites)).lower()
    if m.group(0).lower() in cited or (m.group(0).lower() == "again" and "back after" in cited):
        return ""
    return f"claims a habit, taste or history ('{m.group(0)}') that nothing cited shows"


def restates(mind, p: Proposal) -> str:
    """A remark about the scene that only reads out what the senses show ("you're at the webcam in a blue top; the
    lights are on, pink at 30%") tells nobody anything (replay: repeat-blue-top, scene-person-left)."""
    if p.situation not in ("scene", "reach-out") or not p.seen:
        return ""
    mine = {_stem(w) for w in words(p.text) - PLAIN}
    if len(mine) < 3:
        return ""
    share = len(mine & {_stem(w) for w in words(p.seen)}) / len(mine)
    return f"only restates what its senses show ({share:.0%} of its words)" if share >= RESTATES else ""


def third_person(mind, p: Proposal) -> str:
    """What is said is said TO someone: "you", never "the user" or "Sir is smiling" (replay 2026-11-23)."""
    m = THIRD.search(p.text)
    return f"speaks about them ('{m.group(0)}') instead of to them" if m else ""


def routine(mind, p: Proposal) -> str:
    """A cup and a suitcase on one afternoon became "a routine, possibly preparing for a visit" (2026-11-23)."""
    if not ROUTINE.search(p.text):
        return ""
    days = {time.strftime("%Y-%m-%d", time.localtime(e.ts)) for e in _events(mind, p.cites)}
    if len(days) < ROUTINE_DAYS:
        return f"a routine or pattern needs sightings on {ROUTINE_DAYS} different days, not {len(days)}"
    return ""


# ---------------------------------------------------------------- repeats
def snoozed(mind, p: Proposal) -> str:
    """A topic the user snoozed, or pushed back on in the last day (2026-11-24: "you're back, smiling, and carrying
    a cup" disliked, then "you were smiling a moment ago, and a cup was seen" said again): not again for a day."""
    now = mind.clock()
    ev, mine = {c for c in p.cites if c.startswith("E")}, words(p.text)
    for q in mind.queue.all():
        snoozed_ = q.status == "snoozed" and now < q.expires
        disliked = q.status == "disliked" and q.said_at and now - q.said_at <= DISLIKED_S
        if not (snoozed_ or disliked):
            continue
        theirs, other = {c for c in q.cites if c.startswith("E")}, words(q.text)
        same_events = ev and theirs and len(ev & theirs) / min(len(ev), len(theirs)) >= TOPIC_OVERLAP
        same_words = mine and other and len(mine & other) / len(mine | other) >= \
            (REPEAT_OVERLAP if snoozed_ else SAME_WORDS)
        if same_events or same_words:
            return f"the user {'snoozed' if snoozed_ else 'did not want'} this topic ({q.id})"
    return ""


def same_topic(mind, p: Proposal) -> str:
    """The same question as one waiting, or said or answered in the last TOPIC_MEMORY_S. Many different questions
    in a row are fine (the user); one question in many wordings is not."""
    now = mind.clock()
    ev, mine, topics = {c for c in p.cites if c.startswith("E")}, words(p.text), topics_of(mind, p.text, p.cites)
    for q in mind.queue.all():
        recent = q.status == "waiting" or (q.said_at and now - q.said_at <= TOPIC_MEMORY_S)
        if not recent or q.status in ("expired",):
            continue
        theirs = {c for c in q.cites if c.startswith("E")}
        state = "still waiting to be brought up" if q.status == "waiting" else f"already {q.status}"
        if ev and theirs and len(ev & theirs) / min(len(ev), len(theirs)) >= TOPIC_OVERLAP:
            return f"same topic as {q.id} (the same happenings), {state}"
        # The same person or sense makes the same QUESTION; remarks on what a sense shows may come again
        # (the user: it should comment on what it sees, like a person would).
        if p.kind != "tell" and q.kind != "tell":
            shared = topics & topics_of(mind, q.text, q.cites)
            if shared:
                return f"same topic as {q.id} ({', '.join(sorted(shared))}), {state}"
        other = words(q.text)
        if mine and other and len(mine & other) / len(mine | other) >= SAME_WORDS:
            return f"same topic as {q.id} (mostly the same words), {state}"
    return ""


def already_known(mind, p: Proposal) -> str:
    """A question a memory already answers (the user, 2026-11-30: "if i ask someone their preference on a type of
    food then i know it after they answer and dont ask again"). The memories most like the question, by its
    words; two or more of its own words in one, and half of them at least, means it was told."""
    recall = getattr(mind, "_recall", None)
    if p.kind != "ask" or recall is None:
        return ""
    mine = {_stem(w) for w in words(p.text) - PLAIN}
    if len(mine) < 2:
        return ""
    try:
        found = recall(p.text)[:4]
    except Exception:
        return ""
    for key, summary in found:
        theirs = {_stem(w) for w in words(f"{key.replace('/', ' ').replace('-', ' ')} {summary}")}
        shared = mine & theirs
        if len(shared) >= 2 and len(shared) / len(mine) >= KNOWN_SHARE:
            return f"a memory already answers it ({key}: {summary[:80]})"
    return ""


def stale_note(mind, p: Proposal) -> str:
    """15 of 30 thoughts one afternoon were "the user consistently appears in a blue top...", each worded a little
    differently: a note about the same person or sense within the hour must say something new."""
    now = mind.clock()
    mine, topics = words(p.text), topics_of(mind, p.text, p.cites) | _people_in(p.text)
    if not topics or not mine:
        return ""
    for t in mind.journal.kept_since(now - NOTE_MEMORY_S):
        if t.intent not in ("note", "conclude"):
            continue
        shared = topics & (topics_of(mind, t.text, t.cites) | _people_in(t.text))
        if shared and len(mine - words(t.text)) / len(mine) < NOTE_NEWNESS:
            return f"nothing new about {', '.join(sorted(shared))} since thought {t.id}"
    return ""


def corroborates(mind, p: Proposal) -> str:
    """A conclusion that says again what an observation says: on a new day it strengthens it, and on CORROBORATE_DAYS
    different days it is trusted (env.strengthen). Not a new memory either way."""
    mine = words(p.text)
    data = mind._observations()
    for mid, row in data.items():
        other = words(row.get("text", ""))
        if not (mine and other and len(mine & other) / len(mine | other) >= REPEAT_OVERLAP):
            continue
        today = time.strftime("%Y-%m-%d", time.localtime(mind.clock()))
        days = row.setdefault("days", [])
        if today not in days:
            days.append(today)
            mind.observations_path.write_text(json.dumps(data), encoding="utf-8")
            if len(days) == CORROBORATE_DAYS and mind.env.strengthen is not None:
                try:
                    mind.env.strengthen(mid, len(days))
                except Exception:
                    log.exception("could not strengthen an observation")
        return f"seen again: strengthens {mid} ({len(days)} of {CORROBORATE_DAYS} days)"
    return ""


def repeats(mind, p: Proposal) -> str:
    mine = words(p.text)
    for t in mind.journal.kept_since(mind.clock() - REPEAT_WINDOW_S):
        other = words(t.text)
        if mine and other and len(mine & other) / len(mine | other) >= REPEAT_OVERLAP:
            return f"repeats thought {t.id}"
    return ""


def _meaning(texts: list[str]) -> list[list[float]] | None:
    """Unit vectors for texts (the shared bge-small on the CPU), or None when it cannot run."""
    try:
        from ..workspace.memory import shared_embedder
        emb = shared_embedder()
        return emb.embed(texts) if emb.available else None
    except Exception as exc:                  # no model or no torch: the word check stands alone
        log.debug("goal meaning check unavailable: %s", exc)
        return None


def same_goal(mind, p: Proposal) -> str:
    """A goal it already has, in other words. By meaning as well as words (2026-12-05: five camera goals were the
    same aim written five ways, "check the system logs..." / "scan the system logs...", and filled the agenda: word
    overlap passed them all, so the user's game request had no room). Measured on those: the same aim 0.72-0.93,
    different aims 0.41-0.68 (a game vs drawing, the lights vs the camera)."""
    goals = [g for g in mind.goals.all() if g.status in ("active", "parked")]
    if not goals or not p.text.strip():
        return ""
    mine = words(p.text)
    for g in goals:
        other = words(g.text)
        if mine and other and len(mine & other) / min(len(mine), len(other)) >= GOAL_OVERLAP:
            return f"same as goal {g.id}"
    vecs = _meaning([p.text] + [g.text for g in goals])
    if vecs:
        best, score = max(((g, sum(a * b for a, b in zip(vecs[0], v, strict=True)))
                           for g, v in zip(goals, vecs[1:], strict=True)), key=lambda x: x[1])
        if score >= GOAL_MEANING:
            return f"same as goal {best.id} ({best.text[:80]})"
    return ""


TABLE = (
    Check("device_ids", SAID, "invalid", "device ids (light.x) in what is said: plain words only",
          ("device-lights-unavailable", "device-command-failed"), device_ids),
    Check("third_person", SAID, "invalid", "speaking about someone to their face ('the user', 'Sir is')",
          ("scene-cross",), third_person),
    Check("guessing", SAID + ("note", "conclude"), "invalid",
          "guesses about what its senses showed or a person feels", ("scene-cross", "scene-suitcase", "chat-name-asked",
                                                                               "lookback-night-movement"), guessing),
    Check("unseen_things", SAID + ("note", "conclude"), "invalid",
          "a thing or colour nobody perceived (coffee, a phone, pink lights)", ("arrive-with-cup", "scene-cross"),
          unseen_things),
    Check("habits", SAID, "invalid", "a habit or taste no memory shows ('just as you like')",
          ("arrive-first", "arrive-evening"), habits),
    Check("restates", ("tell",), "repeat", "a scene remark that only reads out what the senses show",
          ("repeat-blue-top", "scene-person-left"), restates),
    Check("routine", ("note", "conclude"), "repeat", "a routine or pattern seen on one day only",
          ("lookback-afternoon", "repeat-blue-top"), routine),
    Check("snoozed", SAID + ("conclude",), "repeat", "a topic the user snoozed or pushed back on in the last day",
          (), snoozed),
    Check("same_topic", ("tell", "ask", "conclude"), "repeat", "the same question again in other words",
          ("repeat-lights-question", "repeat-camera-question", "stranger-asked-already", "arrive-already-greeted"),
          same_topic),
    Check("stale_note", ("note", "conclude"), "repeat", "a note about the same person or sense with nothing new",
          ("repeat-blue-top", "scene-repeat-cup"), stale_note),
    Check("corroborates", ("conclude",), "repeat", "a conclusion already filed (strengthens it instead)", (),
          corroborates),
    Check("repeats", ("note", "conclude", "tell", "ask", "goal"), "repeat", "nearly the same words as a recent thought",
          ("repeat-sir-tell",), repeats),
    Check("same_goal", ("goal",), "repeat", "a goal it already has", (), same_goal),
    Check("already_known", ("ask",), "repeat", "a question a memory already answers (told once, never asked again)",
          (), already_known),
)


def review(mind, p: Proposal) -> Verdict:
    for c in TABLE:
        if p.kind in c.kinds:
            why = c.fn(mind, p)
            if why:
                return Verdict(c.status, f"critic/{c.name}: {why}", c.name)
    return Verdict("kept")


def stats(journal, since: float = 0.0) -> dict:
    """How often each check held a thought, and how often the model then corrected itself on the second try
    ("<check> corrected"), from the journal's reasons."""
    out = {c.name: 0 for c in TABLE}
    with journal._lock:
        rows = journal.db.execute("SELECT reason FROM thoughts WHERE ts >= ? AND reason LIKE '%critic/%'",
                                  (since,)).fetchall()
    for (reason,) in rows:
        found = re.search(r"critic/(\w+):", reason)
        if not found:
            continue
        name = found.group(1) if reason.startswith("critic/") else f"{found.group(1)} corrected"
        out[name] = out.get(name, 0) + 1
    return out


def table() -> list[dict]:
    return [{"name": c.name, "kinds": list(c.kinds), "stops": c.stops, "cases": list(c.cases)} for c in TABLE]


# ---------------------------------------------------------------- helpers
def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _events(mind, cites):
    for c in cites:
        if c.startswith("E") and c[1:].isdigit():
            e = mind.journal.event(int(c[1:]))
            if e is not None:
                yield e


def _people_in(text: str) -> set[str]:
    low = text.lower()
    return {"the user"} if re.search(r"\bthe user\b|\buser\b", low) and "camera" in low else set()


def topics_of(mind, text: str, cites) -> set[str]:
    """What a remark is about, beyond its words: the people it names and the senses whose happenings it cites
    (three questions about whoever was at the PC cited different happenings and words, all one camera)."""
    out = {m.group(0).lower() for m in re.finditer(r"\bunnamed person \d+\b", text, re.I)}
    for e in _events(mind, cites):
        if e.kind == "sense" and e.subject:
            out.add(e.subject)
    return out
