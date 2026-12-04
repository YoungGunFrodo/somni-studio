"""The affect center (docs/sentient-design.md, phase W2): appraises every broadcast, keeps the dials, and brings strong
reactions to the stage ("the user did not want that remark while gaming")."""
from __future__ import annotations

from collections.abc import Callable

from .affect import Affect, dials
from .core import Broadcast, Center, Proposal
from .reactions import Reactions

FAILURES = ("tool-failed", "answer-failed")


class AffectCenter(Center):
    name = "affect"

    def __init__(self, affect: Affect, reactions: Reactions, social_need: Callable[[], float] = lambda: 0.0,
                 user_present: Callable[[], bool] = lambda: False) -> None:
        self.affect, self.reactions = affect, reactions
        self.social_need, self.user_present = social_need, user_present
        self.dials = dials(affect.levels)
        self._saved_at = 0.0

    def update(self, now: float) -> None:
        self.affect.relax(now)
        try:
            social, present = float(self.social_need()), bool(self.user_present())
        except Exception:
            social, present = 0.0, False
        self.dials = dials(self.affect.levels, social, present)
        if now - self._saved_at > 60:
            self.affect.save()
            self._saved_at = now

    def receive(self, b: Broadcast) -> None:
        item, ek = b.item, b.item.data.get("event_kind", "")
        if item.kind == "request":
            self.affect.appraise("user_here", 0.5, "the user is talking to me")
        elif ek in FAILURES or (ek == "connection" and item.content.split(": ", 1)[-1].startswith("error")):
            self.affect.appraise("blocked", 0.6 * b.score, item.content[:100])
        elif ek in ("tool",) or (ek == "sleep" and "finished" in item.content):
            self.affect.appraise("progress", 0.2, item.content[:100])
        elif item.kind == "drive":
            self.affect.appraise("unmet", 0.5 * b.score, item.content[:100])
        elif item.kind == "struggling":
            self.affect.appraise("blocked", 0.4, item.content[:100])
        surprise = float(item.data.get("surprise", 0.0) or 0.0)
        if surprise >= 0.6 and item.kind != "request":
            self.affect.appraise("surprise", surprise * b.score, item.content[:100])

    def propose(self, now: float) -> list[Proposal]:
        out = []
        while self.reactions.pending_notes:
            note = self.reactions.pending_notes.popleft()
            out.append(Proposal(self.name, "reaction", note, 0.6, key=f"reaction:{note[:60]}"))
        return out

    def state(self) -> dict:
        return {**self.affect.snapshot(), "dials": dict(self.dials), "reactions": self.reactions.snapshot(),
                "in_words": self.affect.describe()}
