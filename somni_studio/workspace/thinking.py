"""Thinking to itself (docs/sentient-design.md, 5; phase W4).

  * The stage decides what the mind considers (MindEnv.stage): the strongest journal events on the stage first.
  * Working memory is the background of every thought (MindEnv.aware): a few lines, never citable.
  * Train of thought: a kept note or conclusion is put back on the stage as a follow-up happening (provenance "self",
    salience 0.8 of what it followed), so thinking continues a line; a chain ends after MAX_LINKS or when the critic
    finds nothing new (its repeat check).
  * Go / no-go before speaking (MindEnv.gate): critic and governor stay the hard limits; on top, the chance this
    moment welcomes a remark (timing) is moved by how similar moments went (reactions marks) and must beat patience.
  * The stream: every broadcast, thought, held remark and daydream, for the UI's stream-of-thought panel.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from ..mind.journal import Event
from .core import Broadcast

MAX_LINKS = 4
FOLLOW_UP = 0.8
FOLLOW_INTENTS = ("note", "conclude", "investigate", "goal")
DAYDREAMS = ("look-back", "form")       # thoughts the mind has with nothing outside asking: musing
SIMILAR_WEIGHT = 0.5                    # how far the mean outcome of similar moments moves the chance


class Thinking:
    def __init__(self, workspace, journal, reactions, dials, chance=lambda key, kind: 0.5, clock=time.time) -> None:
        self.ws, self.journal, self.reactions, self.dials, self.chance, self.clock = (
            workspace, journal, reactions, dials, chance, clock)
        self.stream: deque = deque(maxlen=200)
        self.links: dict[int, int] = {}      # follow-up event id -> its link number in a train of thought
        self._lock = threading.Lock()

    def _add(self, kind: str, text: str, **extra) -> None:
        with self._lock:
            self.stream.append({"ts": self.clock(), "kind": kind, "text": text[:300], **extra})

    # ------------------------------------------------------------ the workspace's side
    def on_broadcast(self, b: Broadcast) -> None:
        self._add("noticed", b.item.content, center=b.item.center, salience=round(b.score, 3))

    def stage(self) -> list[int]:
        """Journal event ids on the stage: the focus first, then working memory."""
        items = ([self.ws.focus] if self.ws.focus is not None else []) + [w[0] for w in reversed(self.ws.working)]
        out = []
        for p in items:
            for c in p.cites:
                if isinstance(c, int) and c not in out:
                    out.append(c)
        return out

    def aware(self) -> list[str]:
        focus = self.ws.focus.content if self.ws.focus is not None else ""
        return [w["content"] for w in self.ws.working_memory() if w["content"] != focus
                and not w["content"].startswith("request:")][:3]

    # ------------------------------------------------------------ the mind's side
    def on_thought(self, thought, focus: str) -> None:
        status, text = getattr(thought, "status", ""), getattr(thought, "text", "") or ""
        reason = getattr(thought, "reason", "") or ""
        if status != "kept":
            self._add("held-thought", text or reason, reason=reason[:200], crossed=True, focus=focus)
            return
        self._add("daydream" if focus in DAYDREAMS else "thought", text, faint=focus in DAYDREAMS, focus=focus,
                  intent=getattr(thought, "intent", ""))
        if getattr(thought, "intent", "") not in FOLLOW_INTENTS or not text:
            return
        parent = 0
        tf = getattr(thought, "focus", "") or ""
        if tf.startswith("event:") and tf[6:].isdigit():
            parent = self.links.get(int(tf[6:]), 0)
        if parent + 1 >= MAX_LINKS:
            self._add("chain-end", f"stopped after {parent + 1} linked thoughts", faint=True)
            return
        att = self.ws.focus_score if self.ws.focus is not None else 0.5
        e = self.journal.add_event(Event("thought", "train", text, "self", attention=round(FOLLOW_UP * att, 3)))
        self.links[e.id] = parent + 1

    def gate(self, moment_key: str, item) -> str:
        kind = getattr(item, "kind", "") or "tell"
        value = float(getattr(item, "value", 0.5) or 0.5)
        p = float(self.chance(moment_key, kind))
        seen = self.reactions.similar_moments(moment_key, f"remark:{kind}")
        if seen["n"]:
            p *= max(0.0, 1.0 + SIMILAR_WEIGHT * seen["mean"])
        score = p * (0.5 + value)
        patience = float(self.dials().get("patience", 0.5))
        if score >= patience:
            return ""
        why = f"held: welcome {p:.2f} x value {0.5 + value:.2f} = {score:.2f} < patience {patience:.2f}"
        if seen["n"] and seen["worst"]:
            why += f"; {seen['n']} similar moments went {seen['mean']:+.2f} on average"
            if seen["worst"].get("text"):
                why += f" (e.g. \"{seen['worst']['text'][:60]}\")"
        self._add("held", getattr(item, "text", "")[:200], reason=why, crossed=True)
        return why

    def snapshot(self, limit: int = 60) -> list[dict]:
        with self._lock:
            return list(self.stream)[-limit:][::-1]
