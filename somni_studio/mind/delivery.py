"""Bringing things up: when a waiting remark is said, the user's response to it, and the ratings that teach the
strategies. A mixin of Mind (mind/loop.py)."""
from __future__ import annotations

import time

from . import strategies
from .books import QueueItem
from .presence import Moment
import logging

from .rules import QUIET_HOURS, THINK_TIMEOUT_S


# A remark written before the user last spoke was written without hearing them. Measured 2026-12-04 (live, the 9B):
# the user said "im just taking a break, ill be back later", and 4 s after the answer Somni asked a question it had
# queued earlier: "are you still working on something, or just taking a break?". The model reads the waiting remark
# beside the user's latest words and says whether it still makes sense to say (no word lists: the model judges).
STILL_FITS_TOKENS = 4
STILL_FITS_PROMPT = """Somni, a home assistant, wrote this to say to the user a little while ago:
"{remark}"
Since then the user said:
"{heard}"

Does it still make sense to say it now, or did the user's words already answer it or make it pointless?
Answer with one word: SAY or DROP."""

log = logging.getLogger("somni_studio.mind.loop")

BETWEEN_REMARKS_S = 0            # the user: many questions back to back are fine (the same one twice is not)
SNOOZE_S = 86400                 # a topic the user snoozed is not brought up again for a day (HGA's snooze)


class Delivery:
    """Part of Mind (mind/loop.py): bringing things up: when a waiting remark is said, the user's response to it, and
    the ratings that teach the strategies."""

    def deliver(self, started_by_somni: bool = False, reached: bool = False) -> dict | None:
        """Say the best waiting item, within today's budget (urgent items always), never while a game
        has the GPU, never at night.
          * after the user finished a request (started_by_somni False): a natural moment;
          * on its own initiative (every tick, and right after a reach-out thought): only when the user
            can be reached (Studio open, or at the PC: a Windows notification) and timing.py judges the
            moment good for this user. `reached`: the reach-out just checked the moment."""
        s = self._settings()
        if not s.enabled or self.env.publish is None or self._may_think().startswith("paused"):
            return None
        moment = self.env.moment() if self.env.moment is not None else Moment(studio_open=True)
        if self._moment:
            moment.talked_s = self.clock() - self._moment
        if moment.gaming:
            return None
        if not started_by_somni:
            moment.talked_s = 0.0
        hour = time.localtime(self.clock()).tm_hour
        night = hour >= QUIET_HOURS[0] or hour < QUIET_HOURS[1]
        last_said = max((i.said_at for i in self.queue.all() if not i.urgent), default=0.0)
        for item in self.queue.waiting():
            if BETWEEN_REMARKS_S and not item.urgent and self.clock() - last_said < BETWEEN_REMARKS_S:
                return None                     # measured: two remarks a minute apart, one right after an answer
            if not item.urgent and (night or self.queue.said_today() >= s.remarks_per_day or item.value < 0.3):
                continue
            if not item.urgent and not self.still_fits(item):
                self.queue.update(item.id, status="expired")
                continue
            if started_by_somni and not item.urgent:
                if not moment.reachable:
                    return None
                if not reached and not self.timing.good_moment(moment.key, item.value, kind=item.kind):
                    return None
                if self.env.gate is not None:
                    # The workspace's go / no-go: patience and how moments like this went before (W4).
                    try:
                        held = self.env.gate(moment.key, item)
                    except Exception:
                        held = ""
                    if held:
                        return None
            self.queue.update(item.id, status="said", said_at=self.clock(), tries=item.tries + 1)
            remark = {"id": item.id, "remark_kind": item.kind, "text": item.text, "request": item.request,
                      "action_class": item.action_class, "cites": item.cites, "memory": bool(item.memory_id),
                      "done": item.kind == "tell" and bool(item.request), "started_by_somni": started_by_somni,
                      "moment": moment.context}
            self.env.publish(remark)
            if not moment.studio_open and moment.using_pc and s.notify and self.env.notify is not None:
                self.env.notify("Somni", item.text)
            self.timing.said(item.id, moment.key, started_by_somni, kind=item.kind)
            return remark
        return None

    def respond(self, item_id: str, response: str) -> QueueItem:
        """The user's answer to something the mind brought up: liked | disliked | accept | decline | revert."""
        item = self.queue.get(item_id)
        if item is None:
            raise KeyError(item_id)
        from .timing import UNWELCOME                    # an answer: the moment worked, unless "not wanted (now)"
        self.timing.engaged(item_id, welcome=response not in UNWELCOME)
        goal = self.goals.get(item.goal_id) if item.goal_id else None
        thought = self._thought(item.thought_id)
        strategy = thought.strategy if thought else None
        drive = goal.drive if goal else None
        if response == "snooze":
            # Not now, not wrong: no reward either way, and nothing on this topic for a day.
            return self.queue.update(item_id, status="snoozed", expires=self.clock() + SNOOZE_S)
        if response == "revert":
            if self.env.ladder is not None and item.action_class:
                self.env.ladder.record(item.action_class, "reverted", item.request)
            self._signal("action_reverted", item.thought_id, drive, strategy, item.kind)
            return self.queue.update(item_id, status="reverted")
        if item.kind == "propose":
            if response not in ("accept", "decline"):
                raise ValueError("a proposal is accepted or declined")
            if self.env.ladder is not None and item.action_class:
                self.env.ladder.record(item.action_class, "approved" if response == "accept" else "declined",
                                       item.request)
            if response == "accept" and self.env.ask is not None and item.request:
                self.env.ask(item.request, "Somni, you said yes")
            self._signal("proposal_accepted" if response == "accept" else "proposal_declined", item.thought_id,
                         drive, strategy, "propose", won=response == "accept")
            return self.queue.update(item_id, status="accepted" if response == "accept" else "declined")
        if item.memory_id:
            yes = response in ("accept", "liked")
            if self.env.confirm_memory is not None:
                self.env.confirm_memory(item.memory_id, yes)
            self._signal("conclusion_confirmed" if yes else "conclusion_rejected", item.thought_id, drive, strategy,
                         "conclude", won=yes)
            return self.queue.update(item_id, status="accepted" if yes else "declined")
        if response not in ("liked", "disliked"):
            raise ValueError("a remark is liked or disliked")
        self._signal("remark_liked" if response == "liked" else "remark_disliked", item.thought_id, drive, strategy,
                     item.kind, won=response == "liked")
        return self.queue.update(item_id, status=response)

    def rate(self, thought_id: int, rating: str | None) -> bool:
        """The user's rating of a thought (the phase 1 exit test): also a checkable reward."""
        found = self.journal.rate(thought_id, rating)
        if found and rating:
            t = self._thought(thought_id)
            goal = self.goals.get(t.focus.split(":", 1)[1]) if t and t.focus.startswith("goal:") else None
            self._signal(f"rated_{rating}", thought_id, goal.drive if goal else None, t.strategy if t else None,
                         t.intent if t else None, won=rating in ("useful", "interesting"))
        return found

    def _thought(self, thought_id):
        return self.journal.thought(thought_id) if thought_id else None

    def _signal(self, signal: str, thought_id, drive, strategy, kind, won: bool | None = None) -> None:
        if self.env.ledger is not None:
            self.env.ledger.add(signal, thought_id=thought_id, drive=drive or None, strategy=strategy, kind=kind)
        if won is not None and strategy:
            strategies.reward(self.strategies, strategy, 1.0 if won else 0.0)

    def still_fits(self, item: QueueItem) -> bool:
        """False if the user has spoken since the remark was written and their words made it pointless (the model
        reads both, STILL_FITS_PROMPT). True when it cannot tell (no words, no model, an error): saying a remark is
        the old behaviour."""
        heard = getattr(self, "_heard", "")
        last = getattr(self, "_last_user", 0.0)
        think = getattr(self, "_think", None)
        if not heard or not last or item.created >= last or think is None:
            return True
        try:
            said = think([{"role": "user", "content": STILL_FITS_PROMPT.format(remark=item.text[:400],
                                                                             heard=heard[:400])}],
                         STILL_FITS_TOKENS, lambda: False).result(timeout=THINK_TIMEOUT_S)
        except Exception:
            log.exception("could not check a waiting remark against the user's words")
            return True
        if "drop" in (said or "").lower():
            log.info("mind: dropped a waiting remark, the user's words answered it: %r", item.text[:120])
            return False
        return True
