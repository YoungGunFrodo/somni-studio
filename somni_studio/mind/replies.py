"""Reading the user's replies to what Somni said or asked: was it an answer, a correction of what it saw, a name for
someone, and what follows from it. A mixin of Mind (mind/loop.py)."""
from __future__ import annotations

import json
import logging
import re

from .books import QueueItem
from .journal import Event
from .rules import IGNORED_AFTER_S, SCENE_WINDOW_S, THINK_TIMEOUT_S

log = logging.getLogger('somni_studio.mind.loop')


# A question nobody reacted to within 10 minutes, and the user has not spoken since, was probably missed (the
# first one went out as a notification at 07:04 while the user was barely at the PC): it waits to be brought
# up again at the next good moment instead of the goal writing it anew, at most ASK_TRIES times in all.
ANSWER_S = 1800                  # a message this soon after Somni asked something is the answer to it
READ_REPLY_TOKENS = 120
READ_REPLY_PROMPT = """Somni, a home assistant, said this to the user:
"{said}"
{seen}The user replied:
"{reply}"

What does the reply mean? Answer with JSON only:
{{"answer": "yes" if the reply says what Somni asked is right, "no" if it says it is wrong, otherwise "",
 "who": who the person Somni asked about is, if the user says: "me" for the user themselves, or the name they give; \
otherwise "",
 "looks": {{"hair": "<colour, only if the user says>", "top": "<colour, only if the user says>"}},
 "misread": the thing the camera reported that the user says it was not, otherwise "",
 "actually": what the user says it really was, otherwise ""}}"""


# Whether it was wanted is its own question, one word from three: inside the JSON, as "wanted" the model said false
# to "yeah thats me", and as "stop" it never said true, even to "stop talking" (2026-11-27, the live model). Asked
# alone, with the alternatives named, it read 15 of 16 sample replies right.
REPLY_KIND_TOKENS = 4
REPLY_KIND_PROMPT = """Somni, a home assistant, said this to the user:
"{said}"
The user replied:
"{reply}"

Which one is the reply?
ANSWER - it answers, confirms or corrects what Somni said (a yes, a no, a name, the right thing)
WELCOME - it thanks Somni or carries on the conversation
UNWANTED - it tells Somni to stop, wait, be quiet, not now, later, or that it is annoying
Answer with one word."""


class Replies:
    """Part of Mind (mind/loop.py): reading the user's replies to what Somni said or asked: was it an answer, a
    correction of what it saw, a name for someone, and what follows from it."""

    def _read_replies(self) -> None:
        """Replies the user typed after Somni said something, read now that the engine is free (it was answering the
        same message when it arrived, and a thought always yields to a question)."""
        waiting, self._unread = self._unread, []
        for at, text in waiting:
            if self.clock() - at <= ANSWER_S:
                self._typed_answer(text, at)

    def _typed_answer(self, text: str, at: float | None = None) -> None:
        """The user typed something soon after Somni asked a question or made a remark: that is the reply to it (the
        user, 2026-11-23: the buttons only say useful or not). The model reads it once, beside what Somni said: was
        it wanted, is it a yes or a no, who is the person asked about, what do they look like, what did the camera
        misread. Code only keeps it to what the user's words and the camera's reports hold (2026-11-26 review: word
        lists decided all of this, "not now" and "that's Sam" alike)."""
        at = self.clock() if at is None else at
        recent = [q for q in self.queue.all() if q.kind in ("ask", "tell") and q.status == "said"
                  and 0 <= at - q.said_at <= ANSWER_S]
        if not recent or not text.strip():
            return
        q = max(recent, key=lambda i: i.said_at)
        reported = self._camera_reported(q)
        read = self._read_reply(q, text, reported)
        self._sight_corrected(read, reported)
        if read.get("stop") is True:
            # "not now", "stop", "that's annoying": it was not worth saying (no buttons; the user's response says it).
            # Asked the other way round ("wanted": false if not wanted), the model answered false to "yeah thats me"
            # and "that's Sam" (2026-11-27 mind replay), and both went unnamed.
            self.respond(q.id, "disliked") if not q.memory_id else self.respond(q.id, "decline")
            return
        if q.goal_id:
            self.goals.update(q.goal_id, status="done", updated=self.clock())   # the user answered what it was for
        if q.kind == "tell":
            self.respond(q.id, "liked")                # a reply to a remark: it was worth saying
            self.queue.update(q.id, status="answered")
            return
        self._named_in_answer(q, text, read)
        answer = str(read.get("answer", "")).strip().lower()
        if q.memory_id and answer == "yes":
            self.respond(q.id, "accept")
        elif q.memory_id and answer == "no":
            self.respond(q.id, "decline")
        else:
            self.respond(q.id, "liked")                # answering is engaging: the question was worth asking
            self.queue.update(q.id, status="answered")

    def _read_reply(self, q: QueueItem, text: str, reported: list[str]) -> dict:
        """What the user's reply means, from the model ({} if it cannot be read: then it only counts as a reply)."""
        seen = f"The camera had just reported: {', '.join(reported)}.\n" if reported else ""
        try:
            kind = self._think([{"role": "user", "content": REPLY_KIND_PROMPT.format(
                said=q.text[:400], reply=text[:400])}], REPLY_KIND_TOKENS, lambda: False).result(
                timeout=THINK_TIMEOUT_S)
            raw = self._think([{"role": "user", "content": READ_REPLY_PROMPT.format(
                said=q.text[:400], seen=seen, reply=text[:400])}], READ_REPLY_TOKENS, lambda: False).result(
                timeout=THINK_TIMEOUT_S)
        except Exception:
            log.exception("could not read the user's reply")
            return {}
        m = re.search(r"\{.*\}", raw or "", re.S)
        try:
            read = json.loads(m.group(0)) if m else {}
        except ValueError:
            read = {}
        read = read if isinstance(read, dict) else {}
        read["stop"] = "unwanted" in (kind or "").lower()
        return read

    def _named_in_answer(self, q: QueueItem, text: str, read: dict) -> None:
        """A question about an unnamed person, answered "that's me" or "that's Sam": the user's own words say who
        it is, so they are named (and Somni gathers their baseline). Measured 2026-11-23: "yeah that's me"
        confirmed the observation but left the user as "unnamed person 1"."""
        person = re.search(r"\bunnamed person \d+\b", q.text, re.I)
        label = q.about or (person.group(0).lower() if person else "")
        if not label or self.env.name_person is None:
            return
        self._looks_corrected(label, read.get("looks"), text)
        who = str(read.get("who", "")).strip()
        if who.lower() in ("me", "the user", "myself", "i"):
            name = "the user"
            self._its_me_at = self.clock()
        elif (who and re.search(rf"\b{re.escape(who)}\b", text, re.I)
              and re.fullmatch(r"[A-Za-z][A-Za-z' -]{0,30}", who)):
            name = who[:1].upper() + who[1:]           # a name only from the user's own words
        else:
            return
        try:
            result = self.env.name_person(label, name)
            self.journal.add_event(Event("mind-tool", "name", f"{label}: {result}", "user"))
        except Exception:
            log.exception("could not name someone from the user's answer")

    def _camera_reported(self, q: QueueItem) -> list[str]:
        """What the camera said it saw just before (its own report format), so a correction can only be about that."""
        events = " ".join(e.text for e in self.journal.recent_events(limit=40, since=self.clock() - SCENE_WINDOW_S)
                          if e.kind == "sense")
        found = re.findall(r"\b(?:a|an) ([a-z]+(?: [a-z]+)?) came into view", events)
        found += re.findall(r"\b(?:a|an) ([a-z]+) in hand", q.text.lower())
        return list(dict.fromkeys(found))

    def _sight_corrected(self, read: dict, reported: list[str]) -> None:
        """The user corrects what the camera reported ("no that was my phone", "that's not a suitcase"): the
        reports of the last minutes that named the wrong thing are marked as misread (so no theory is built on
        them), and the right thing is noted as what the user said it was."""
        misread = str(read.get("misread", "")).strip().lower()
        wrong = [w for w in reported if misread and (w == misread or w in misread.split() or misread in w)]
        if not wrong:
            return
        actual = re.sub(r"^(?:my|a|an|the)\s+", "", str(read.get("actually", "")).strip().lower())[:40]
        for e in self.journal.recent_events(limit=40, since=self.clock() - SCENE_WINDOW_S):
            if e.kind == "sense" and any(f"{w} came into view" in e.text for w in wrong):
                note = f" (misread: the user said it was {actual})" if actual else " (misread, the user said)"
                self.journal.set_text(e.id, e.text + note)
        what = f"; it was {actual}" if actual else ""
        if self.env.doubt_sight is not None:
            try:
                self.env.doubt_sight(wrong)            # the camera is slower to report that kind again
            except Exception:
                log.exception("could not tell the camera what it misread")
        self.journal.add_event(Event("corrected", "sight", f"the camera misread {', '.join(wrong)}{what} (the user "
                                     "said so)", "user"))

    def _looks_corrected(self, label: str, looks, text: str = "") -> None:
        """The user said what someone looks like ("my hair is black", "his top is blue"): their words replace
        what the camera measured (the user knows; colours under a webcam's light are guesses). Only colours in the
        user's own words (2026-11-27: read beside "with the grey hair", "yeah thats me" came back as hair: grey)."""
        if self.env.correct_looks is None or not isinstance(looks, dict):
            return
        fixes = {k: str(looks[k]).strip().lower()[:20] for k in ("hair", "top")
                 if isinstance(looks.get(k), str) and re.fullmatch(r"[a-zA-Z][a-zA-Z -]*", looks[k].strip())
                 and re.search(rf"\b{re.escape(looks[k].strip())}\b", text, re.I)}
        if fixes:
            try:
                self.env.correct_looks(label, fixes)
            except Exception:
                log.exception("could not correct how someone looks")

    def _awaiting_answer(self) -> set[str]:
        """Goals whose question is waiting to be brought up, or was brought up and the user has not said
        anything since (a first real run asked the question at 07:04, then asked it again half an hour
        later, unanswered). A missed question is brought up again as it is (_bring_up_missed); after its last
        try, a day without an answer marks it ignored and the goal may go on."""
        now = self.clock()
        out = {q.goal_id for q in self.queue.waiting() if q.goal_id}
        said = [q for q in self.queue.all() if q.goal_id and q.status == "said" and now - q.said_at <= IGNORED_AFTER_S]
        if said:
            first = min(q.said_at for q in said)
            replies = [e.ts for e in self.journal.recent_events(limit=50, since=first) if e.kind == "request"]
            out |= {q.goal_id for q in said if not any(ts > q.said_at for ts in replies)}
        return out
